# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from threading import Lock

import pytest
import torch

import vllm.lora.ops.torch_ops as torch_ops
import vllm.lora.ops.triton_ops as triton_ops
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.lora.ops.triton_ops import LoRAKernelMeta
from vllm.lora.ops.triton_ops.lora_linear_op import (
    MAX_RANK,
    _lora_linear_one_shot,
    _supports_one_shot,
)
from vllm.lora.ops.triton_ops.utils import _LORA_A_PTR_DICT, _LORA_B_PTR_DICT
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from .utils import PunicaTensors, assert_close, generate_data_for_nslices

DEVICE_TYPE = current_platform.device_type

# On XPU, oneDNN/oneMKL can return wrong results for these reference matmuls
# after many Triton kernel launches, so the reference stays on CPU there.
_REF_ON_CPU = current_platform.is_xpu()


def _to_ref_device(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.cpu() if _REF_ON_CPU else tensor


@pytest.fixture(autouse=True)
def reset_device(reset_default_device):
    pass


@pytest.fixture(autouse=True)
def cleanup_fixture():
    """Override conftest's cleanup_fixture— not needed for punica tests."""
    yield


@pytest.fixture(autouse=True, scope="module")
def cleanup_after_module():
    """Release this module's cached GPU memory before later engine tests."""
    yield
    cleanup_dist_env_and_memory()


@pytest.fixture(autouse=True)
def dynamo_reset():
    """Override conftest's dynamo_reset — not needed for punica tests."""
    yield


def _bgmv_shrink(
    inputs, lora_weight, output, seq_len_tensor, lora_indices, scaling=1.0
):
    """Memory-efficient shrink reference: per-LoRA matmul loop.
    output[mask] = scaling * inputs[mask] @ weight.T"""
    exploded = torch.repeat_interleave(lora_indices, seq_len_tensor)
    for lid in exploded.unique():
        if lid < 0:
            continue
        mask = exploded == lid
        inp = inputs[mask].to(output.dtype)
        w = lora_weight[lid].to(output.dtype)
        output[mask] = scaling * (inp @ w.T)


def _bgmv_expand(
    inputs,
    lora_weight,
    output,
    seq_len_tensor,
    lora_indices,
    offset=0,
    add_inputs=False,
):
    """Memory-efficient expand reference: per-LoRA matmul loop.
    output[mask, offset:offset+n] (+)= inputs[mask] @ weight.T"""
    exploded = torch.repeat_interleave(lora_indices, seq_len_tensor)
    for lid in exploded.unique():
        if lid < 0:
            continue
        mask = exploded == lid
        inp = inputs[mask].to(output.dtype)
        w = lora_weight[lid].to(output.dtype)
        n = w.shape[0]
        result = inp @ w.T
        if add_inputs:
            output[mask, offset : offset + n] += result
        else:
            output[mask, offset : offset + n] = result


# Utility shrink and expand operations used as reference implementations.
def sgmv_shrink_for_nslices(
    nslices: int,
    inputs_tensor: torch.Tensor,
    lora_weights_lst: list[torch.Tensor],
    out_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    prompt_lora_mapping: torch.Tensor,
    batches: int,
    max_seq_length: int,
    num_tokens: int,
    scaling: float,
):
    """Reference for sgmv_shrink using per-LoRA matmul loop."""
    inputs = _to_ref_device(inputs_tensor)
    seq_len = _to_ref_device(seq_len_tensor)
    mapping = _to_ref_device(prompt_lora_mapping)
    out = _to_ref_device(out_tensor)
    for index in range(nslices):
        _bgmv_shrink(
            inputs,
            _to_ref_device(lora_weights_lst[index]),
            out[index],
            seq_len,
            mapping,
            scaling=scaling,
        )
    if _REF_ON_CPU:
        out_tensor.copy_(out)


def sgmv_expand_for_nslices(
    nslices: int,
    hidden_size: int,
    inputs_tensor: torch.Tensor,
    lora_weights_lst: list[torch.Tensor],
    out_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    prompt_lora_mapping: torch.Tensor,
    batches: int,
    max_seq_length: int,
    num_tokens: int,
    add_inputs: bool,
) -> None:
    """Reference for sgmv_expand using per-LoRA matmul loop."""
    seq_len = _to_ref_device(seq_len_tensor)
    mapping = _to_ref_device(prompt_lora_mapping)
    out = _to_ref_device(out_tensor)
    for index in range(nslices):
        _bgmv_expand(
            _to_ref_device(inputs_tensor[index]),
            _to_ref_device(lora_weights_lst[index]),
            out,
            seq_len,
            mapping,
            offset=hidden_size * index,
            add_inputs=add_inputs,
        )
    if _REF_ON_CPU:
        out_tensor.copy_(out)


_dict_lock = Lock()


def check_lora_shrink_kernel(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    seq_length: int,
    scaling: float,
):
    """Compare outputs of torch_ops.sgmv_shrink and triton_ops.lora_shrink
    kernels.
    """
    data: PunicaTensors = generate_data_for_nslices(
        batches,
        hidden_size,
        num_loras,
        rank,
        seq_length,
        nslices,
        dtype,
        "shrink",
        device,
    )
    max_seq_length, token_nums = data.meta()

    # Setup metadata information for SGMV and reference kernels
    sgmv_meta_args = (
        data.b_seq_start_loc,
        data.seq_len_tensor,
        data.prompt_lora_mapping,
        batches,
        max_seq_length,
        token_nums,
    )

    # Setup metadata information for the LoRA kernel.
    lora_meta = LoRAKernelMeta.make(
        max_loras=num_loras,
        max_num_tokens=token_nums,
        device=DEVICE_TYPE,
    )
    lora_meta.prepare_tensors(data.token_lora_mapping)

    ref_out_tensor = data.ref_out_tensor
    out_tensor = data.our_out_tensor.clone()

    # Preventing cache error pointer.
    with _dict_lock:
        # lora_shrink kernel
        _LORA_A_PTR_DICT.clear()
        triton_ops.lora_shrink(
            data.inputs_tensor,
            data.lora_weights,
            out_tensor,
            *lora_meta.meta_args(token_nums=token_nums, specialize_active_lora=False),
            scaling,
        )

    # Reference
    sgmv_shrink_for_nslices(
        nslices,
        data.inputs_tensor,
        data.lora_weights,
        ref_out_tensor,
        *sgmv_meta_args,
        scaling,
    )

    assert_close(out_tensor, ref_out_tensor)


def check_lora_expand_kernel(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    seq_length: int,
    add_inputs: bool,
):
    """Compare outputs of torch_ops.sgmv_expand and triton_ops.lora_expand
    kernels.
    """
    data: PunicaTensors = generate_data_for_nslices(
        batches,
        hidden_size,
        num_loras,
        rank,
        seq_length,
        nslices,
        dtype,
        "expand",
        device,
    )

    max_seq_length, token_nums = data.meta()

    # Setup metadata information for SGMV and reference kernels
    sgmv_meta_args = (
        data.b_seq_start_loc,
        data.seq_len_tensor,
        data.prompt_lora_mapping,
        batches,
        max_seq_length,
        token_nums,
    )

    # Setup metadata information for the LoRA kernel.
    lora_meta = LoRAKernelMeta.make(
        max_loras=num_loras,
        max_num_tokens=token_nums,
        device=DEVICE_TYPE,
    )
    lora_meta.prepare_tensors(data.token_lora_mapping)

    # Setup output tensors
    ref_out_tensor = data.ref_out_tensor
    out_tensor = data.our_out_tensor.clone()

    with _dict_lock:
        # lora_expand kernel
        _LORA_B_PTR_DICT.clear()
        triton_ops.lora_expand(
            data.inputs_tensor,
            data.lora_weights,
            out_tensor,
            *lora_meta.meta_args(token_nums=token_nums, specialize_active_lora=False),
            offset_start=0,
            add_inputs=add_inputs,
        )

    # Reference
    sgmv_expand_for_nslices(
        nslices,
        hidden_size,
        data.inputs_tensor,
        data.lora_weights,
        ref_out_tensor,
        *sgmv_meta_args,
        add_inputs=add_inputs,
    )

    assert_close(out_tensor, ref_out_tensor)


# Tests
# We test the punica kernels along 2 verticals mainly.
# 1. Variations in hidden_dim size
# 2. Variations in all other parameters like (batch_size, max_rank, num_loras
#  etc.)

# We have collected the hidden_sizes included in the LoRA models
# currently supported by vLLM. It tests whether the corresponding Triton
# kernel can run normally when tensor parallelism is set to
# [1, 2, 4, 8, 16, 32, 64].
HIDDEN_SIZES = [
    128,
    256,
    512,
    896,
    1024,
    1152,
    1216,
    1280,
    1536,
    1664,
    2048,
    2240,
    2304,
    2368,
    2432,
    2560,
    2752,
    3072,
    3328,
    3456,
    3584,
    3712,
    4096,
    4480,
    4608,
    4736,
    4864,
    5120,
    5504,
    5632,
    5888,
    6144,
    6400,
    6848,
    6912,
    7168,
    7424,
    8192,
    8960,
    9216,
    9472,
    10240,
    11008,
    11264,
    13824,
    14336,
    14784,
    14848,
    15360,
    18944,
    22016,
    22528,
    24576,
    27392,
    27648,
    29568,
    29696,
    32000,
    32256,
    32512,
    32768,
    33024,
    36864,
    43264,
    49152,
    49408,
    60544,
    60672,
    64000,
    64256,
    102400,
    102656,
    128000,
    128256,
]
# The size of TP
divisibility = [1, 2, 8, 16, 64]

all_hidden_size = []
for div in divisibility:
    for hidden_size in HIDDEN_SIZES:
        all_hidden_size.append(hidden_size // div)

HIDDEN_SIZES = list(set(all_hidden_size))

# Test params that focuses on hidden_size variation.
hs_test_params = {
    "hidden_sizes": HIDDEN_SIZES,
    "batches": [4],
    "num_loras": [4],
    "max_ranks": [32],
}

# General tests params that tests for variations in all dimensions
# except hidden_size.
test_params = {
    "hidden_sizes": [2049],
    "batches": [1, 4, 16, 32],
    "num_loras": [1, 8, 32, 128],
    "max_ranks": [1, 4, 8, 16, 32, 64, 128, 256],
}

DTYPES = [torch.float16, torch.bfloat16]
DEVICES = [f"{DEVICE_TYPE}:{0}"]
SEED = [0]


@pytest.mark.parametrize("batches", test_params["batches"])
@pytest.mark.parametrize("num_loras", test_params["num_loras"])
@pytest.mark.parametrize("rank", test_params["max_ranks"])
@pytest.mark.parametrize("hidden_size", test_params["hidden_sizes"])
@pytest.mark.parametrize("nslices", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", SEED)
@pytest.mark.parametrize("op_type", ["shrink", "expand"])
def test_kernels(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    seed: int,
    op_type: str,
):
    """Tests LoRA kernels."""
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)
    set_random_seed(seed)

    if op_type == "shrink":
        check_lora_shrink_kernel(
            batches=batches,
            num_loras=num_loras,
            rank=rank,
            hidden_size=hidden_size,
            nslices=nslices,
            dtype=dtype,
            device=device,
            seq_length=128,
            scaling=0.5,
        )
    else:
        check_lora_expand_kernel(
            batches=batches,
            num_loras=num_loras,
            rank=rank,
            hidden_size=hidden_size,
            nslices=nslices,
            dtype=dtype,
            device=device,
            seq_length=128,
            add_inputs=True,
        )


@pytest.mark.parametrize("batches", hs_test_params["batches"])
@pytest.mark.parametrize("num_loras", hs_test_params["num_loras"])
@pytest.mark.parametrize("rank", hs_test_params["max_ranks"])
@pytest.mark.parametrize("hidden_size", hs_test_params["hidden_sizes"])
@pytest.mark.parametrize("nslices", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", SEED)
@pytest.mark.parametrize("op_type", ["shrink", "expand"])
def test_kernels_hidden_size(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    seed: int,
    op_type: str,
):
    """Tests SGMV and LoRA kernels."""
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)
    set_random_seed(seed)

    if op_type == "shrink":
        check_lora_shrink_kernel(
            batches=batches,
            num_loras=num_loras,
            rank=rank,
            hidden_size=hidden_size,
            nslices=nslices,
            dtype=dtype,
            device=device,
            seq_length=128,
            scaling=0.5,
        )
    else:
        check_lora_expand_kernel(
            batches=batches,
            num_loras=num_loras,
            rank=rank,
            hidden_size=hidden_size,
            nslices=nslices,
            dtype=dtype,
            device=device,
            seq_length=128,
            add_inputs=True,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_add_lora_fused_moe_early_exit(device):
    """Ensures add_lora_fused_moe does not invoke the LoRA kernel or
    modify the output tensor when no_lora_flag_cpu is True
    """
    from types import SimpleNamespace

    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)

    max_loras, num_tokens = 4, 16
    num_experts, top_k, max_lora_rank = 8, 2, 16
    K, N = 256, 128

    # build PunicaWrapperGPU with minimal lora_config mock
    lora_config = SimpleNamespace(
        max_loras=max_loras,
        specialize_active_lora=False,
    )
    wrapper = PunicaWrapperGPU(
        max_num_batched_tokens=num_tokens,
        max_batches=num_tokens,
        device=device,
        lora_config=lora_config,
    )

    # simulate a prior LoRA batch so the internal mapping is
    # populated with stale LoRA IDs
    lora_mapping = torch.zeros(
        num_tokens,
        dtype=torch.int32,
        device=device,
    )
    lora_mapping[:8] = 1
    lora_mapping[8:] = 2
    wrapper.token_mapping_meta.prepare_tensors(lora_mapping)

    # simulate a base-model batch (all -1)
    base_mapping = torch.full(
        (num_tokens,),
        -1,
        dtype=torch.int32,
        device=device,
    )
    wrapper.token_mapping_meta.prepare_tensors(base_mapping)

    assert wrapper.token_mapping_meta.no_lora_flag_cpu[0].item() is True

    # dummy tensors for add_lora_fused_moe
    y = torch.rand(num_tokens, top_k, N, dtype=torch.bfloat16, device=device)
    y_snapshot = y.clone()
    x = torch.rand(num_tokens, K, dtype=torch.bfloat16, device=device)

    lora_a_stacked = (
        torch.rand(
            max_loras,
            num_experts,
            max_lora_rank,
            K,
            dtype=torch.bfloat16,
            device=device,
        ),
    )
    lora_b_stacked = (
        torch.rand(
            max_loras,
            num_experts,
            N,
            max_lora_rank,
            dtype=torch.bfloat16,
            device=device,
        ),
    )
    topk_weights = torch.ones(
        num_tokens,
        top_k,
        dtype=torch.float32,
        device=device,
    )
    adapter_enabled = torch.ones(
        max_loras + 1,
        dtype=torch.int32,
        device=device,
    )
    shrink_config = expand_config = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "NUM_WARPS": 4,
        "NUM_STAGES": 3,
        "SPLIT_K": 1,
    }

    # call add_lora_fused_moe - the early exit should prevent any
    # modification to the output
    kwargs = dict(
        y=y,
        x=x,
        lora_a_stacked=lora_a_stacked,
        lora_b_stacked=lora_b_stacked,
        topk_weights=topk_weights,
        sorted_token_ids=None,
        expert_ids=torch.zeros(
            num_tokens * top_k,
            dtype=torch.int32,
            device=device,
        ),
        num_tokens_post_padded=None,
        max_lora_rank=max_lora_rank,
        top_k_num=top_k,
        shrink_config=shrink_config,
        expand_config=expand_config,
        adapter_enabled=adapter_enabled,
    )
    wrapper.add_lora_fused_moe(**kwargs)

    assert torch.equal(y, y_snapshot), (
        "add_lora_fused_moe modified output tensor despite no_lora_flag_cpu=True"
    )

    # Other DP ranks get this rank's mapping, and send theirs which can use LoRA.
    assert (wrapper.token_mapping_meta.token_lora_mapping == -1).all()
    wrapper.add_lora_fused_moe(**kwargs, token_lora_mapping=lora_mapping)
    assert not torch.equal(y, y_snapshot)


def test_torch_ops_bgmv_skips_no_lora_tokens():
    """The CPU torch bgmv ops must apply no delta to tokens with index -1.

    `token_lora_indices` uses -1 to mark "no LoRA" (PunicaWrapperBase); the
    triton kernels early-exit on `lora_id == -1`. The torch reference indexed
    `lora_weights[-1]` instead, applying the last stacked adapter to
    base-model tokens in a mixed batch. Fixing bgmv also fixes sgmv, which
    delegates to it.
    """
    torch.manual_seed(0)
    num_loras, in_dim, rank, out_dim = 2, 8, 4, 6
    # token 0 uses LoRA 0; token 1 is a base-model token (no LoRA).
    lora_indices = torch.tensor([0, -1], dtype=torch.long)

    # shrink: [T, in] x [L, rank, in] -> [T, rank]
    x = torch.randn(2, in_dim)
    a = torch.randn(num_loras, rank, in_dim)
    y = torch.zeros(2, rank)
    torch_ops.bgmv_shrink(x, a, y, lora_indices, scaling=1.0)
    assert torch.count_nonzero(y[1]) == 0
    torch.testing.assert_close(y[0], x[0] @ a[0].T)

    # expand (add): [T, rank] x [L, out, rank] -> [T, out]
    xe = torch.randn(2, rank)
    b = torch.randn(num_loras, out_dim, rank)
    ye = torch.zeros(2, out_dim)
    torch_ops.bgmv_expand(xe, b, ye, lora_indices, add_inputs=True)
    assert torch.count_nonzero(ye[1]) == 0
    torch.testing.assert_close(ye[0], xe[0] @ b[0].T)

    # expand (overwrite): the no-LoRA row keeps its prior value, as the
    # triton kernel leaves it untouched rather than writing zeros.
    ye = torch.full((2, out_dim), 5.0)
    torch_ops.bgmv_expand(xe, b, ye, lora_indices, add_inputs=False)
    assert torch.equal(ye[1], torch.full((out_dim,), 5.0))
    torch.testing.assert_close(ye[0], xe[0] @ b[0].T)

    # expand_slice (add into a column slice): [T, rank] x [L, slice, rank]
    offset = 3
    ys = torch.zeros(2, out_dim + offset)
    torch_ops.bgmv_expand_slice(
        xe, b, ys, lora_indices, offset, out_dim, add_inputs=True
    )
    assert torch.count_nonzero(ys[1]) == 0
    torch.testing.assert_close(ys[0, offset : offset + out_dim], xe[0] @ b[0].T)

    ys = torch.full((2, out_dim + offset), 5.0)
    torch_ops.bgmv_expand_slice(
        xe, b, ys, lora_indices, offset, out_dim, add_inputs=False
    )
    assert torch.equal(ys[1], torch.full((out_dim + offset,), 5.0))
    torch.testing.assert_close(ys[0, offset : offset + out_dim], xe[0] @ b[0].T)


def _one_shot_vs_pair(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
    add_inputs: bool,
    scaling: float = 0.5,
    seq_length: int = 128,
):
    """Run both dense paths on identical inputs and return (pair, one_shot, x).

    The pair is what the engine ships (zeroed fp32 buffer -> shrink -> expand);
    the one-shot keeps that buffer in registers. Both are given the same
    metadata, so the only difference under test is the arithmetic order.
    """
    data = generate_data_for_nslices(
        batches,
        hidden_size,
        num_loras,
        rank,
        seq_length,
        nslices,
        dtype,
        "shrink",
        device,
    )
    _, token_nums = data.meta()
    lora_meta = LoRAKernelMeta.make(
        max_loras=num_loras,
        max_num_tokens=token_nums,
        device=DEVICE_TYPE,
    )
    lora_meta.prepare_tensors(data.token_lora_mapping)
    meta = lora_meta.meta_args(token_nums=token_nums, specialize_active_lora=False)

    a_weights = data.lora_weights
    b_weights = [
        torch.rand((num_loras, hidden_size, rank), dtype=dtype, device=device)
        for _ in range(nslices)
    ]
    base = torch.rand((token_nums, hidden_size * nslices), dtype=dtype, device=device)

    with _dict_lock:
        _LORA_A_PTR_DICT.clear()
        _LORA_B_PTR_DICT.clear()
        pair = base.clone()
        buffer = torch.zeros(
            (nslices, token_nums, rank), dtype=torch.float32, device=device
        )
        triton_ops.lora_shrink(data.inputs_tensor, a_weights, buffer, *meta, scaling)
        triton_ops.lora_expand(
            buffer, b_weights, pair, *meta, offset_start=0, add_inputs=add_inputs
        )

        one_shot = base.clone()
        _lora_linear_one_shot(
            data.inputs_tensor,
            list(a_weights),
            b_weights,
            one_shot,
            *meta[:7],
            scaling,
            [hidden_size] * nslices,
            add_inputs=add_inputs,
        )
    return (
        pair,
        one_shot,
        data.inputs_tensor,
        a_weights,
        b_weights,
        base,
        scaling,
        data.token_lora_mapping,
    )


@pytest.mark.parametrize("batches", [1, 8])
@pytest.mark.parametrize("num_loras", [1, 4])
@pytest.mark.parametrize("rank", [1, 2, 8, 16])
@pytest.mark.parametrize("hidden_size", [256, 2048])
@pytest.mark.parametrize("nslices", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_lora_linear_one_shot_matches_the_two_kernel_path(
    batches: int,
    num_loras: int,
    rank: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    add_inputs: bool,
    device: str,
):
    """The one-shot kernel must land where shrink+expand lands.

    Same inputs, same metadata, same fp32 accumulation depth; they differ only
    in that the pair writes the rank-dim intermediate to memory and the
    one-shot keeps it in registers. A bf16/fp16 ulp on that intermediate is the
    most the two can disagree by, so the tolerance is a fraction of a percent --
    the reference `assert_close` in this file is 6e-2 wide for a different job.
    """
    pair, one_shot, *_ = _one_shot_vs_pair(
        batches, num_loras, rank, hidden_size, nslices, dtype, device, add_inputs
    )
    torch.testing.assert_close(one_shot, pair, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("num_loras", [1, 4])
@pytest.mark.parametrize("hidden_size", [256, 2048])
@pytest.mark.parametrize("nslices", [1, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_lora_linear_one_shot_is_no_worse_than_the_pair_against_fp32(
    num_loras: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
):
    """Both paths are approximations; the one-shot must not be the worse one.

    The exact answer is computed in fp32 from the same factors, and each path's
    distance to it is measured. The one-shot sums K in one order while the pair
    splits it across atomics, so they are not expected to agree bit for bit --
    but a fusion that lost accuracy would show up here as a larger error.
    """
    pair, one_shot, x, a_weights, b_weights, base, scaling, mapping = _one_shot_vs_pair(
        8, num_loras, 8, hidden_size, nslices, dtype, device, True
    )
    exact = base.float()
    for slice_id in range(nslices):
        offset = slice_id * hidden_size
        for lora_id in range(num_loras):
            rows = mapping == lora_id
            if not rows.any():
                continue
            a = a_weights[slice_id][lora_id].float()  # [rank, hidden]
            b = b_weights[slice_id][lora_id].float()  # [hidden, rank]
            delta = scaling * (x[rows].float() @ a.T @ b.T)
            exact[rows, offset : offset + hidden_size] += delta

    def err(t):
        return (t.float() - exact).abs().max().item()

    pair_err, shot_err = err(pair), err(one_shot)
    assert shot_err <= pair_err * 1.1 + 1e-6, (shot_err, pair_err)


@pytest.mark.parametrize("num_loras", [1, 4])
@pytest.mark.parametrize("hidden_size", [256, 2048])
@pytest.mark.parametrize("nslices", [1, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_lora_linear_one_shot_zero_factors_are_bit_identical(
    num_loras: int,
    hidden_size: int,
    nslices: int,
    dtype: torch.dtype,
    device: str,
):
    """A site with no adapter weights must leave the output untouched.

    Most LoRA-wrapped modules carry no adapter for a narrow one: their stacked
    factors are the zeros `reset_lora` writes. The one-shot kernel then has to
    reproduce the base output exactly, bit for bit -- a delta of any size there
    would silently corrupt every step that uses the base model.
    """
    torch.set_default_device(device)
    token_nums, rank, scale = 16, 8, 0.5
    x = torch.rand((token_nums, hidden_size), dtype=dtype, device=device)
    a_weights = [
        torch.zeros((num_loras, rank, hidden_size), dtype=dtype, device=device)
        for _ in range(nslices)
    ]
    b_weights = [
        torch.rand((num_loras, hidden_size, rank), dtype=dtype, device=device)
        for _ in range(nslices)
    ]
    mapping = torch.zeros(token_nums, dtype=torch.int32, device=device)
    sorted_ids = torch.arange(token_nums, dtype=torch.int32, device=device)
    per_lora = torch.zeros(num_loras + 1, dtype=torch.int32, device=device)
    per_lora[0] = token_nums
    start = torch.zeros(num_loras + 2, dtype=torch.int32, device=device)
    start[1:] = token_nums
    lora_ids = torch.zeros(num_loras + 1, dtype=torch.int32, device=device)
    lora_ids[1:] = -1

    base = torch.rand((token_nums, hidden_size * nslices), dtype=dtype, device=device)
    out = base.clone()
    used = torch.tensor([1, 0, 0], dtype=torch.int32, device=device)
    with _dict_lock:
        _LORA_A_PTR_DICT.clear()
        _LORA_B_PTR_DICT.clear()
        _lora_linear_one_shot(
            x,
            a_weights,
            b_weights,
            out,
            mapping,
            sorted_ids,
            per_lora,
            start,
            lora_ids,
            torch.tensor([0]),
            torch.tensor([1], dtype=torch.int32),
            scale,
            [hidden_size] * nslices,
            add_inputs=True,
            slot_used=used,
        )
    assert torch.equal(out, base)


@pytest.mark.parametrize("nslices", [1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_lora_linear_one_shot_skips_a_cold_module(
    nslices: int, dtype: torch.dtype, device: str
):
    """A slot the module carries no weights for must contribute nothing.

    This is what keeps a narrow adapter from paying for every LoRA-wrapped
    module in the model: the flag decides on the device, so a graph captured
    earlier reads the flag of the adapter that is active when it replays.
    """
    token_nums, hidden_size, rank, scale = 8, 512, 8, 0.5
    x = torch.rand((token_nums, hidden_size), dtype=dtype, device=device)
    a_weights = [
        torch.rand((2, rank, hidden_size), dtype=dtype, device=device)
        for _ in range(nslices)
    ]
    b_weights = [
        torch.rand((2, hidden_size, rank), dtype=dtype, device=device)
        for _ in range(nslices)
    ]
    base = torch.rand((token_nums, hidden_size * nslices), dtype=dtype, device=device)
    mapping = torch.zeros(token_nums, dtype=torch.int32, device=device)
    sorted_ids = torch.arange(token_nums, dtype=torch.int32, device=device)
    per_lora = torch.zeros(3, dtype=torch.int32, device=device)
    per_lora[0] = token_nums
    start = torch.zeros(4, dtype=torch.int32, device=device)
    start[1:] = token_nums
    lora_ids = torch.tensor([0, -1, -1], dtype=torch.int32, device=device)

    outs = {}
    with _dict_lock:
        _LORA_A_PTR_DICT.clear()
        _LORA_B_PTR_DICT.clear()
        for used in (1, 0):
            out = base.clone()
            _lora_linear_one_shot(
                x,
                a_weights,
                b_weights,
                out,
                mapping,
                sorted_ids,
                per_lora,
                start,
                lora_ids,
                torch.tensor([0]),
                torch.tensor([1], dtype=torch.int32),
                scale,
                [hidden_size] * nslices,
                add_inputs=True,
                slot_used=torch.tensor([used, 0, 0], dtype=torch.int32, device=device),
            )
            outs[used] = out

    assert not torch.equal(outs[1], base)
    assert torch.equal(outs[0], base)


@pytest.mark.parametrize("device", DEVICES)
def test_lora_linear_one_shot_offers_every_batch_size(device):
    """The offer must not depend on the batch size.

    A compiled piece is traced at the top of its token range and captured at a
    much smaller one; with backed dynamic shapes and `evaluate_guards` off, a
    batch-size test taken while tracing is baked into the piece, and every
    decode step would silently take the two-kernel path instead. Rank and dtype
    are static, so those are what the offer may look at.
    """
    torch.set_default_device(device)
    hidden, rank = 2048, 8
    weights = (
        [torch.zeros((2, rank, hidden), dtype=torch.bfloat16, device=device)],
        [torch.zeros((2, hidden, rank), dtype=torch.bfloat16, device=device)],
    )
    for tokens in (1, 64, 8192):
        assert _supports_one_shot(
            torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
            *weights,
        )
    wide = (
        [torch.zeros((2, MAX_RANK * 2, hidden), dtype=torch.bfloat16, device=device)],
        [torch.zeros((2, hidden, MAX_RANK * 2), dtype=torch.bfloat16, device=device)],
    )
    assert not _supports_one_shot(
        torch.zeros((1, hidden), dtype=torch.bfloat16, device=device), *wide
    )
    assert not _supports_one_shot(
        torch.zeros((1, hidden), dtype=torch.float32, device=device), *weights
    )
