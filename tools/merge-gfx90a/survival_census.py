"""Campaign survival census on the merged tree.

Checks that the gfx90a campaign's own features (from our branch's 98-file
delta) are reachable in the merged working tree, after resolving 33 conflicts
in favour of the prep branch.
"""

import subprocess
import sys
from pathlib import Path

FE = "vllm/model_executor/layers/fused_moe"
FUSION = "vllm/compilation/passes/fusion"
CFG = f"{FE}/configs"

# (marker description, path, regex)
CHECKS: list[tuple[str, str, str]] = [
    # --- MoE megakernel r14 (byte-identical to our HEAD; verify anyway) ---
    ("megakernel dispatch", f"{FE}/moe_megakernel.py", "def "),
    ("megakernel tree arm", f"{FE}/moe_megakernel.py", "STRATEGY|strategy"),
    ("megakernel M-table", f"{FE}/moe_megakernel.py", "M_INDEXED|_TILE_TABLE|table"),
    ("megakernel dense", f"{FE}/moe_megakernel_dense.py", "def "),
    ("megakernel gdn", f"{FE}/moe_megakernel_gdn.py", "def "),
    ("megakernel persistent", f"{FE}/moe_megakernel_persistent.py", "def "),
    ("megakernel sampling", f"{FE}/moe_megakernel_sampling.py", "def "),
    ("megakernel tests", "tests/kernels/moe/test_moe_megakernel.py", "def test_"),
    (
        "megakernel table-M config",
        (
            f"{CFG}/E=256,N=256,device_name=AMD_Instinct_MI210,"
            "dtype=int8_w8a8,megakernel-tree.json"
        ),
        r'"|\{',
    ),
    # --- W4A8 / Qwen4 seam (what this merge brings) ---
    ("W4A8 csrc kernel", "csrc/rocm/moe_w4a8_gfx90a.cu", "moe_w4a8_moe_gfx90a"),
    ("W4A8 tvm binding", "csrc/rocm/torch_bindings.cpp", "moe_w4a8_moe_gfx90a"),
    (
        "W4A8 seam CPU suite",
        "tests/quantization/test_w4a8_int8_gfx90a_seam.py",
        "def test_",
    ),
    # --- gate0 async-AR harness ---
    ("gate0 decl", "csrc/ops.h", "gate0_ring_len|gate0_ar_stats"),
    ("gate0 binding", "csrc/torch_bindings.cpp", "gate0_ring_len"),
    ("gate0 impl", "csrc/custom_all_reduce.cu", "gate0_ring_len"),
    # --- AR + norm + quant 3-way v2 ---
    ("3-way kernel", "vllm/kernels/triton/ar_norm_quant.py", "PEER|PEERS_MAX"),
    ("3-way fusion pass", f"{FUSION}/ar_norm_quant_fusion.py", "def "),
    ("3-way kernel test", "tests/kernels/triton/test_ar_norm_quant.py", "def test_"),
    # --- int8 fusion / quant area ---
    ("act_quant_fusion", f"{FUSION}/act_quant_fusion.py", "def "),
    ("allreduce_rms_fusion", f"{FUSION}/allreduce_rms_fusion.py", "def "),
    (
        "matcher_utils schema idx",
        f"{FUSION}/matcher_utils.py",
        "functionalized_mutable_args",
    ),
    ("rms_quant_fusion", f"{FUSION}/rms_quant_fusion.py", "def "),
    (
        "int8 scaled_mm fused quant",
        "vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py",
        "_choose_tile_shape|fused_quant|QuantizedActivation",
    ),
    ("int8 oracle", f"{FE}/oracle/int8.py", "AiterInt8Experts"),
    # --- gfx90a ROCm plumbing ---
    ("gfx90a aiter support gate", "vllm/_aiter_ops.py", r"return on_gfx9\(\)"),
    ("gfx90a gdn exclusion", "vllm/_aiter_ops.py", r"and not on_gfx90a\(\)"),
    (
        "gfx90a topk exclusion (re-expressed)",
        f"{FE}/router/fused_topk_router.py",
        r"if on_gfx90a\(\):\n            return vllm_topk_softmax",
    ),
    (
        "gfx90a router exclusion",
        f"{FE}/router/aiter_shared_routed_fused_moe_router.py",
        "not on_gfx90a",
    ),
    (
        "gfx90a utils n=5 exclusion",
        "vllm/model_executor/layers/utils.py",
        r"not \(on_gfx90a\(\) and n == 5\)",
    ),
    ("gfx90a triton_attn", "vllm/v1/attention/backends/triton_attn.py", "gfx90a"),
    ("gfx90a platforms/rocm", "vllm/platforms/rocm.py", "gfx90a"),
    ("triton E2E MoE fallback", "vllm/_aiter_ops.py", "_gfx90a_aiter_e2e_moe_config"),
    # --- streaming / scheduling features ---
    ("return_progress", "vllm/v1/core/sched/scheduler.py", "return_progress"),
    (
        "retry-after on overload",
        "vllm/v1/engine/async_llm.py",
        "retry_after|Retry-After",
    ),
    ("admission control", "vllm/v1/engine/admission_control.py", "class "),
    # --- quant / attention areas touched by ours ---
    (
        "int8 utils",
        "vllm/model_executor/layers/quantization/utils/int8_utils.py",
        "def ",
    ),
    (
        "fused_recurrent",
        "vllm/third_party/flash_linear_attention/ops/fused_recurrent.py",
        "def ",
    ),
]


def main() -> int:
    bad = 0
    for desc, path, pattern in CHECKS:
        p = Path(path)
        if not p.exists():
            print(f"MISSING FILE   {desc:38s} {path}")
            bad += 1
            continue
        r = subprocess.run(
            ["rg", "-q", "--multiline", "--", pattern, str(p)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            print(f"MISSING SYMBOL {desc:38s} {path}  /{pattern}/")
            bad += 1
    print(f"\n{len(CHECKS) - bad}/{len(CHECKS)} campaign markers present")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
