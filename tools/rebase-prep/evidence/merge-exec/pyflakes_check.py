import pathlib, subprocess, sys
from pyflakes.api import checkPath
from pyflakes.reporter import Reporter
import io
root = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep")
files = [l.strip() for l in (root/"tools/rebase-prep/evidence/merge-exec/staged-py.txt").read_text().splitlines() if l.strip()]
# Focus on the files I manually resolved/ported (the merge-risk surface)
resolved = """
vllm/envs.py vllm/config/kernel.py vllm/config/quantization.py vllm/transformers_utils/config.py
vllm/model_executor/models/config.py vllm/models/deepseek_v41/amd/model.py vllm/models/deepseek_v41/common/engram.py
vllm/models/deepseek_v41/quant_config.py vllm/models/deepseek_v4/cpu/cpu_mla.py vllm/models/glm5next/amd/sparse_indexer.py
vllm/model_executor/layers/mhc.py vllm/model_executor/kernels/mhc/__init__.py vllm/model_executor/kernels/mhc/branch_stats.py
vllm/compilation/passes/fusion/act_quant_fusion.py vllm/compilation/passes/fusion/allreduce_rms_fusion.py vllm/compilation/passes/fusion/matcher_utils.py
vllm/model_executor/kernels/linear/int8/cutlass.py vllm/model_executor/kernels/linear/int8/triton.py vllm/model_executor/kernels/linear/int8/aiter.py
vllm/model_executor/layers/fused_moe/experts/triton_moe.py vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py
vllm/model_executor/layers/fused_moe/oracle/int_wna16.py vllm/model_executor/layers/fused_moe/oracle/int8.py vllm/model_executor/layers/fused_moe/__init__.py
vllm/model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py vllm/model_executor/layers/fused_moe/router/gate_linear.py
vllm/model_executor/layers/fused_moe/router/rocm_fp32_router_gemm.py vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py
vllm/model_executor/layers/quantization/mxfp4.py vllm/model_executor/layers/quantization/online/base.py vllm/model_executor/layers/quantization/online/int8.py
vllm/model_executor/layers/sparse_attn_indexer.py vllm/model_executor/layers/utils.py vllm/_aiter_ops.py vllm/utils/numa_utils.py
vllm/third_party/flash_linear_attention/ops/fused_recurrent.py vllm/v1/attention/backends/mla/indexer.py
vllm/v1/attention/backends/mla/rocm_paged_mxfp4_indexer.py vllm/v1/attention/backends/triton_attn.py
vllm/v1/attention/ops/rocm_aiter_mla_sparse.py vllm/v1/attention/ops/triton_unified_attention.py
vllm/v1/core/sched/scheduler.py vllm/v1/engine/async_llm.py vllm/v1/engine/output_processor.py vllm/v1/worker/gpu/async_utils.py
""".split()
undef=[]; other=[]
for f in resolved:
    p=root/f
    if not p.exists(): continue
    out=io.StringIO(); err=io.StringIO()
    rep=Reporter(out,err)
    checkPath(str(p), rep)
    for line in (out.getvalue()+err.getvalue()).splitlines():
        if "undefined name" in line:
            undef.append(f"{f}: {line}")
        elif "imported but unused" in line or "redefinition" in line or "unable to detect undefined" in line:
            other.append(f"{f}: {line}")
print("=== UNDEFINED NAMES (build blockers) ===", len(undef))
for u in undef: print(u)
print("=== unused-import / redefinition (lint, non-blocking) ===", len(other))
for o in other[:40]: print(o)