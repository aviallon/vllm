# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""gfx90a/MI210 W4A8-Int8 MoE experts: the hardware-verified vendored HIP
kernel serves ALL batch sizes (operator decision B, 2026-12-08).

The CT W4A8-Int8 checkpoint (int4 group-128 symmetric weights + dynamic
per-token int8 activations) resolves to this class on gfx90a through
`select_w4a8_int8_moe_backend`. One packed weight buffer (the kernel's OWN
nibble convention + internal w13 row interleave, applied at load time) feeds
the single routed-expert path:

* every M -> the vendored campaign kernel (`csrc/rocm/moe_w4a8_gfx90a.cu`
  wrapping w4a8-moe-gfx90a @ 6ba26cea16 `kernel/moe_w4a8.hip`, wave 15). The
  kernel's INTERNAL M-aware rule (fused/separate pipeline, MODE, BM — the
  wrapper drives it through the vendored pick_*/dispatch_gemm) is the scaling
  mechanism; M <= 512 lands in the fused band where the kernel wins (2.62x at
  M=1, 1.47x at M=8 vs tuned W8A8, PERF-P2B-REPORT.md §8.1), and since wave 14
  the M=1 row inside the fused band runs the dedicated streaming GEMV instead
  of the two GEMMs (TARGETS-PROGRESS.md §14). Activations are quantized to int8
  inside the kernel (per-token, scale = max|x|/127).

Decision B REMOVED the earlier M <= 8 batch gate and the Triton W4A16 fallback
branch (locked item 1 is superseded — INTEGRATION-REPORT.md §6e). With no
second path, the cross-path int8-vs-bf16 consistency test at the M=8 boundary
no longer applies; the three-way validation (harness / op / fork reference)
replaces it.

This class still derives from `TritonWNA16Experts` purely for the modular
experts PLUMBING the framework requires (config init, workspace shapes, the
NoOP weight-and-reduce finalize, the support predicates); it does NOT use any
W4A16 compute path. The supported configuration is enforced at oracle
selection (_supports_*) and re-checked in apply() so an unsupported config
fails LOUDLY rather than silently computing the wrong thing.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import w4a8_act_rot
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    convert_to_w4a8_int8_moe_format_gfx90a,
    w4a8_weight_layout,
)
from vllm.model_executor.layers.fused_moe.weight_contract import (
    MoEExpertsWeightContract,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    ScaleDesc,
)

logger = init_logger(__name__)

# Kernel geometry constants (vendored kernel: BLOCK_N=64, GROUP_K=128).
_W4A8_GFX90A_BLOCK_N = 64
_W4A8_GFX90A_GROUP_K = 128


class Gfx90aW4A8Int8Experts(TritonWNA16Experts):
    """W4A8-Int8 MoE experts for gfx90a: the vendored HIP kernel for all M."""

    weight_contract = MoEExpertsWeightContract(
        weight_dtype=torch.int8,
        group_size=_W4A8_GFX90A_GROUP_K,
        scale_dtype=torch.float32,
        supports_bias=False,
        separate_weight_scales=True,
    )

    @staticmethod
    def pack_w4a8_weights(
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        group_size: int,
        w13_bias: torch.Tensor | None = None,
        w2_bias: torch.Tensor | None = None,
    ):
        """Pack the W4A8-Int8 checkpoint's weights into the kernel's layout.

        The byte order (kernel nibble convention, the w13 row interleave, the
        packed-buffer layout) is this kernel's, not the checkpoint's; see
        `convert_to_w4a8_int8_moe_format_gfx90a`. This kernel has no bias.
        """
        w13, w2, w13_scale, w2_scale = convert_to_w4a8_int8_moe_format_gfx90a(
            w13_weight, w2_weight, w13_weight_scale, w2_weight_scale, group_size
        )
        return w13, w2, w13_scale, w2_scale, None, None

    def set_lora_context(self, ctx) -> None:
        super().set_lora_context(ctx)
        # The kernel carries the down_proj (w2) delta only: gemm1's output is
        # consumed inside it, so a gate_up factor has nowhere to land. Refuse
        # at the first forward that sees this context rather than dropping a
        # non-zero factor silently (setup runs before the adapters are read, so
        # the check cannot live in set_mapping).
        self._lora_factors_checked = None
        # name -> every buffer ever handed to the LoRA path, oldest first (see
        # `_lora_buf`: a captured graph replays into the one it captured, so
        # they are never freed and never dropped on a re-mapping).
        if not hasattr(self, "_lora_buffers"):
            self._lora_buffers: dict[str, list[torch.Tensor]] = {}

    def _check_lora_factors(self, lora_context) -> None:
        """Fail loudly on a gate_up factor (only down_proj LoRA is served).

        The scan is host-side and syncs, so it runs once per set of adapter
        buffers (identity-keyed) and never during graph capture, where a host
        read would break the capture.
        """
        key = tuple(
            t.data_ptr()
            for t in (
                *lora_context.w13_lora_a_stacked,
                *lora_context.w13_lora_b_stacked,
            )
        )
        if key == self._lora_factors_checked:
            return
        if torch.cuda.is_current_stream_capturing():
            return  # a later eager forward (or the next non-graph pass) checks
        self._lora_factors_checked = key
        has_w13 = any(
            bool(t.any())
            for t in (
                *lora_context.w13_lora_a_stacked,
                *lora_context.w13_lora_b_stacked,
            )
        )
        if has_w13:
            raise RuntimeError(
                "Gfx90aW4A8Int8Experts serves the LoRA delta of the routed "
                "experts' down_proj only: its gate_up (w13) factor has no "
                "place to land inside the fused W4A8 kernel, so a non-zero "
                "one would be dropped without any error. Load an adapter "
                "whose experts gate_up factors are zero (e.g. the format "
                "written by dev/qwen4/add_zero_gate_up.py), or serve this "
                "adapter on the bf16 checkpoint."
            )

    def _refuse_capture_for_lora(self, hidden_states: torch.Tensor) -> None:
        """Refuse to capture ANY LoRA forward of this kernel.

        No captured LoRA forward of this kernel has ever been replayed
        successfully on gfx90a, so the engine refuses at capture time instead of
        faulting its GPUs on live traffic. What the bisect of 2026-12-17
        establishes, in the order it was measured:

        * the fault is `moe_export_h_kernel<__hip_bfloat16>`, and it is named by
          a rocprofv3 kernel trace rather than inferred: replayed from a
          PIECEWISE graph of the size a twelve-token request uses, the 21 graph
          nodes that precede the export all complete (the last is gemm1, 114.6
          us, `end > start`), and the export -- the only launch between gemm1
          and gemm2 -- never starts. In the same engine run the export is
          dispatched 1280 times, always eagerly (`graph_exec_id == 0`): it is
          correct out of a graph and fatal inside one.
        * the export alone is enough. With a LoRA context loaded, an engine that
          exports `h` and computes nothing else dies on that one request; the
          same engine without `h_out` serves. The batch size is not the
          variable either -- decoding 1, 2, 4, 8, 16 and 32 sequences against a
          capture list of [1..32] serves -- and the eager engine serves, which
          is the only configuration proven good.
        * the SAME op captured and replayed outside the engine does not fault
          (seven variants: no `h_out`, a persistent buffer, one sized like the
          framework's workspace, a fresh one per call, a strided one, twelve
          graphs in a shared pool, and behind `torch.compile`). So the defect
          needs the engine's context, not this op.
        * five answers are measured dead ends, and the list matters more than
          the conclusion, because two of them were believed:

          - a layer-owned buffer (8 MiB, contiguous, allocated once at
            profiling time) faults;
          - the same buffer with a strided row layout faults identically;
          - `torch.empty` per forward faults identically;
          - **a buffer allocated inside the capture itself, keyed per captured
            graph so each graph owns its block, faults identically** -- so
            ownership of the memory is not the variable;
          - writing into the framework's `workspace2` does not even finish
            start-up: `workspace2`, `workspace13` and the fused output are views
            of ONE `common_workspace` (the modular kernel's
            `_allocate_or_get_fused_out`), so exporting `h` there overwrites the
            output of the same
            forward. That arm is not a place, it is corruption -- the previous
            report read its silence as "the workspace serves" because the arm
            never exported anything.

        What remains to find is why a captured replay of this one launch faults
        when nothing it writes is wrong. A `--enforce-eager` or
        `-cc.cudagraph_mode=none` engine serves, so the kernel itself is usable;
        failing here rather than at the first request is the difference between
        a server that refuses to start and a server that faults its GPUs on live
        traffic.
        """
        if not torch.cuda.is_current_stream_capturing():
            return
        raise RuntimeError(
            "Gfx90aW4A8Int8Experts cannot capture a CUDA graph with a LoRA "
            f"context (batch of {hidden_states.size(0)} tokens): replaying one "
            "faults the GPU (HSA_STATUS_ERROR_MEMORY_FAULT / "
            "MEMORY_APERTURE_VIOLATION) or stalls a TP rank, whatever buffer "
            "the export writes into. Serve this adapter with --enforce-eager "
            "or -cc.cudagraph_mode=none until the captured path is fixed."
        )

    def _lora_buf(
        self,
        name: str,
        shape: tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """A buffer the LoRA path writes, reused across forwards.

        An allocation made while a CUDA graph is being captured is reserved for
        that graph, because every captured graph has to replay into its own
        memory. A per-forward buffer therefore costs its size ONCE PER CAPTURED
        GRAPH: this kernel run at 4096 tokens allocates ~64 MiB across its 40
        MoE layers (h plus the fp32 reduction), and the 102 piecewise graphs
        turned that into tens of GiB -- the capture pool ran out, the first
        replayed request faulted with HSA_STATUS_ERROR_MEMORY_FAULT, and at 8k
        of context the capture never finished at all. One buffer per layer,
        grown only when a batch outgrows it, allocates nothing inside a
        capture.

        Retired buffers stay alive: a captured graph replays into the buffer
        that existed when it was captured, so freeing one would hand its
        memory to somebody else.
        """
        kept = self._lora_buffers.setdefault(name, [])
        for buf in kept:
            if (
                buf.size(0) >= shape[0]
                and buf.size(1) == shape[1]
                and buf.dtype == dtype
            ):
                return buf[: shape[0]]
        if torch.cuda.is_current_stream_capturing():
            # The profiling run sizes these before any capture, so this branch
            # is a bug report, not a fallback: allocate anyway so a mismeasured
            # engine still serves, but say that the saving did not happen.
            logger.warning_once(
                "Gfx90aW4A8Int8Experts allocated its %s buffer %s INSIDE a "
                "graph capture: the size is charged to every captured graph. "
                "The profiling run was expected to size it first.",
                name,
                tuple(shape),
            )
        logger.debug(
            "Gfx90aW4A8Int8Experts: allocating the %s buffer %s %s",
            name,
            tuple(shape),
            dtype,
        )
        kept.append(torch.empty(shape, dtype=dtype, device=device))
        return kept[-1]

    def _add_w2_lora_delta(
        self,
        lora_context,
        *,
        output: torch.Tensor,
        h: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        workspace2: torch.Tensor,
    ) -> None:
        """Add the routed experts' down_proj delta, weight & reduce.

        `h` is the activation the base down GEMM consumed; the per-(token,
        expert) delta `(h . A_e^T) . B_e^T` is Punica's w2 kernel, so all the
        adapter machinery (slots, scaling, sharding, router weights) is the
        framework's, not a private kernel's. The delta lands in workspace2 (this
        kernel uses no workspace) in the (token, topk) layout the reduce needs.
        """
        num_tokens, topk_num = h.size(0) // topk_ids.size(1), topk_ids.size(1)
        hidden = output.size(1)
        # [M, topk, hidden]: the kernel's own output contract, asserted there
        # (stride(0) == topk * stride(1), and as many rows as tokens).
        delta = workspace2.view(num_tokens, topk_num, -1)[:, :, :hidden]
        delta.zero_()
        self.apply_w2_lora(
            lora_context,
            y=delta,
            x=h,
            topk_weights=topk_weights,
            # Naive per-pair expert table: with no sorted ids the kernel reads
            # expert_ids[pair], which is exactly the flattened routing. Any
            # other alignment would have to match the shrink kernel's own
            # BLOCK_SIZE_M, and this one needs no such coupling.
            sorted_token_ids_lora=None,
            expert_ids_lora=topk_ids.view(-1),
            num_tokens_post_padded_lora=None,
            token_lora_mapping=lora_context.local_token_lora_mapping,
            num_tokens=num_tokens,
            w1=w1,
            w2=w2,
            top_k_num=topk_num,
            add_inputs=True,
        )
        # fp32 accumulation over topk (what moe_sum does on the Triton path);
        # the bf16 rounding happens once, here. Both buffers are pre-allocated
        # (see `_lora_buf`): allocating inside a captured graph would charge
        # them to every captured graph.
        reduced = self._lora_buf(
            "reduce", (num_tokens, hidden), torch.float32, output.device
        )
        torch.sum(delta, dim=1, dtype=torch.float32, out=reduced)
        rounded = self._lora_buf(
            "reduce_rounded", (num_tokens, hidden), output.dtype, output.device
        )
        rounded.copy_(reduced)
        output.add_(rounded)

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms import current_platform

        return current_platform.is_rocm()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        # The kernel fuses silu-mul into gemm1's epilogue; it cannot serve a
        # no-act-and-mul MLP.
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # The kernel's fused epilogue computes silu(gate)*up specifically.
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_quant_scheme(
        weight_key,
        activation_key,
    ) -> bool:
        # The seam's weight key: int4 values carried as int8 [-8,7] at load,
        # fp32 group-128 scales, symmetric. Accept exactly that (the CT method
        # builds it in CompressedTensorsW4A8Int8MoEMethod.__init__).
        expected = QuantKey(
            torch.int8,
            ScaleDesc(torch.float32, True, GroupShape(1, _W4A8_GFX90A_GROUP_K)),
            symmetric=True,
        )
        return weight_key == expected

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        # The vendored kernel routes over local experts only (no expert_map).
        return moe_parallel_config.ep_size == 1

    @staticmethod
    def _supports_shape(hidden_size: int) -> bool:
        return (
            hidden_size % _W4A8_GFX90A_GROUP_K == 0
            and hidden_size % _W4A8_GFX90A_BLOCK_N == 0
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta,
        apply_router_weight_on_input: bool,
    ):
        """Route every token through the vendored HIP kernel (decision B).

        The kernel assumes: local experts only (no expert_map), silu, router
        weights applied INSIDE the kernel (so not pre-applied to the input),
        and the Standard activation format. Those are enforced at oracle
        selection (_supports_*); re-checked here so a configuration that
        slipped through fails LOUDLY instead of computing the wrong result.
        """
        assert expert_map is None, (
            "Gfx90aW4A8Int8Experts: expert parallelism (expert_map) is not supported"
        )
        assert not apply_router_weight_on_input, (
            "Gfx90aW4A8Int8Experts: apply_router_weight_on_input is not "
            "supported (the kernel applies router weights internally)"
        )
        assert activation == MoEActivation.SILU, (
            f"Gfx90aW4A8Int8Experts: only silu is supported, got {activation}"
        )
        assert expert_tokens_meta is None, (
            "Gfx90aW4A8Int8Experts: batched-experts format is not supported"
        )
        assert a1q_scale is None and a2_scale is None, (
            "Gfx90aW4A8Int8Experts: expects unquantized inputs (the kernel "
            "quantizes activations internally)"
        )
        # The packed-buffer layout the loader materialised, read from the SAME
        # source (w4a8_weight_layout) the loader used: the op validates the
        # buffer against it, so a mismatch is a loud throw.
        _, weight_layout, wpad = w4a8_weight_layout()
        lora_context = self._lora_context
        # The LoRA path needs h, the activation the down GEMM consumes; this
        # kernel keeps it as int8 yq, so the op exports it (dequantized, in
        # (token, topk) order). The buffer is its own: h is read while the
        # delta is written, and the delta takes the whole of workspace2's
        # [M, topk, max(N, K)] rows, so they cannot share it. It comes from
        # `_lora_buf` and not from `torch.empty`: see there for why a captured
        # graph must not see a fresh allocation. Without a LoRA context no
        # export is asked for and this call is byte-identical.
        h = None
        if lora_context is not None:
            self._check_lora_factors(lora_context)
            self._refuse_capture_for_lora(hidden_states)
            intermediate = self.w2_scale.size(2) * _W4A8_GFX90A_GROUP_K
            h = self._lora_buf(
                "h",
                (hidden_states.size(0) * topk_ids.size(1), intermediate),
                hidden_states.dtype,
                hidden_states.device,
            )
        ops.moe_w4a8_moe_gfx90a(
            output,
            hidden_states,
            topk_ids,
            topk_weights,
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
            topk_ids.size(1),
            weight_layout,
            wpad,
            # A ConvRot-like checkpoint's weights carry a block rotation; the
            # kernel applies the matching one to the activation in-register.
            # None (unrotated checkpoint) keeps the shipped path untouched.
            w4a8_act_rot.signs_tensor(hidden_states.device),
            h_out=h,
        )
        if h is not None:
            self._add_w2_lora_delta(
                lora_context,
                output=output,
                h=h,
                w1=w1,
                w2=w2,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                workspace2=workspace2,
            )
