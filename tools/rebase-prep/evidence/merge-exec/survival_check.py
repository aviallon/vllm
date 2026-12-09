import pathlib, re
root = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep")
# (file, regex, label)
checks = [
 ("vllm/model_executor/kernels/mhc/fused_seam.py", r"def mhc_fused_seam_triton", "mhc fused seam triton op"),
 ("vllm/model_executor/kernels/mhc/fused_seam.py", r"def mhc_fused_seam_supports", "mhc seam shape gate"),
 ("vllm/model_executor/layers/mhc.py", r"HAS_MHC_FUSED_SEAM_NORM = _has_mhc_fused_seam_norm", "campaign seam flag"),
 ("vllm/model_executor/layers/mhc.py", r"torch.ops.vllm.mhc_fused_seam_triton", "campaign seam dispatch"),
 ("vllm/model_executor/layers/mhc.py", r"HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM", "upstream aiter seam flag"),
 ("vllm/model_executor/kernels/mhc/branch_stats.py", r'"aiter_fused_seam"', "new seam branch registered"),
 ("vllm/models/deepseek_v41/amd/model.py", r"HAS_MHC_FUSED_SEAM_NORM or HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM", "fuse_seam_norm OR"),
 ("csrc/custom_all_reduce.cu", r"int64_t gate0_ring_len", "gate0 ring impl"),
 ("csrc/custom_all_reduce.cu", r"void gate0_ar_stats", "gate0 stats impl"),
 ("csrc/ops.h", r"int64_t gate0_ring_len", "gate0 decl ported"),
 ("csrc/torch_bindings.cpp", r'gate0_ring_len\(int fa\) -> int', "gate0 binding ported"),
 ("vllm/_custom_ops.py", r"def gate0_ring_len", "gate0 python op"),
 ("vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py", r"def triton_scaled_mm_fused_quant", "fused quant gemm"),
 ("vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py", r"def _choose_tile_shape", "campaign tile select"),
 ("vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py", r"VLLM_ROCM_INT8_SKINNY_N_TILES", "skinny-N tiles"),
 ("vllm/model_executor/kernels/linear/int8/triton.py", r"def fused_quant_eligible", "int8 fused-quant gate ported"),
 ("vllm/model_executor/kernels/linear/int8/cutlass.py", r"def input_quant_key", "int8 cutlass QA ported"),
 ("vllm/model_executor/kernels/linear/int8/aiter.py", r"as_quantized_activation", "int8 aiter QA ported"),
 ("vllm/compilation/passes/fusion/act_quant_fusion.py", r"silu_and_mul_per_token_quant_int8_op", "int8 act-quant fusion"),
 ("vllm/model_executor/layers/quantization/mxfp4.py", r"def _setup_kernel_k3_situ_gfx942", "k3 situ gfx942 requant restored"),
 ("vllm/model_executor/layers/quantization/mxfp4.py", r"def _use_k3_situ_int4_gfx942", "k3 situ int4 gate restored"),
 ("vllm/model_executor/layers/quantization/online/int8.py", r"class Int8PtpcOnlineLinearMethod", "online int8 ptpc"),
 ("vllm/model_executor/layers/quantization/utils/quant_utils.py", r"kInt4Static64 =", "int4 group64 key"),
 ("vllm/model_executor/layers/quantization/utils/quant_utils.py", r"kInt4Static128 =", "int4 group128 key"),
 ("vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py", r"class AiterInt8Experts", "aiter int8 experts subclass"),
 ("vllm/model_executor/layers/fused_moe/router/rocm_fp32_router_gemm.py", r"ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES", "gfx90a router shapes"),
 ("vllm/model_executor/layers/fused_moe/router/rocm_fp32_router_gemm.py", r"def _pick_launch_config", "gfx90a router launch cfg"),
 ("vllm/model_executor/layers/fused_moe/router/gate_linear.py", r"rocm_fp32_gemv_router_dispatch", "tier4b gemv dispatch"),
 ("vllm/model_executor/layers/utils.py", r"VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION", "unit-output reduction"),
 ("vllm/v1/attention/backends/triton_attn.py", r"self.segments_32_tuned = True", "gfx90a 32-seg tuning"),
 ("vllm/v1/attention/ops/triton_unified_attention.py", r'tile_config_branch = "c3_int8"', "C3 int8 reader tuning"),
 ("vllm/v1/attention/ops/rocm_aiter_mla_sparse.py", r"_ON_GFX90A", "gfx90a indexer flag"),
 ("vllm/v1/attention/ops/rocm_aiter_mla_sparse.py", r"def rocm_indexer_prefill_topk_streaming", "streaming topk"),
 ("vllm/v1/core/sched/scheduler.py", r"report_progress", "prompt progress scheduler"),
 ("vllm/v1/engine/output_processor.py", r"prefill_tokens_processed", "progress output processor"),
 ("vllm/v1/engine/async_llm.py", r"def _estimate_retry_after", "retry-after admission"),
 ("vllm/sampling_params.py", r"return_progress: bool = False", "return_progress param"),
 ("vllm/utils/numa_utils.py", r"def _validate_requested_numa_nodes", "numa validate"),
 ("vllm/models/deepseek_v41/common/engram.py", r"def _cleanup_engram_shm_leftovers", "engram shm reclaim"),
 ("vllm/model_executor/models/registry.py", r'"Qwen4MoeForConditionalGeneration"', "qwen4 registry glue"),
 ("vllm/transformers_utils/config.py", r'elif model_type == "qwen4_moe":', "qwen4 config adapter"),
]
ok=0; bad=[]
for f,pat,label in checks:
    p=root/f
    if not p.exists():
        bad.append((label,f,"FILE MISSING")); continue
    if re.search(pat, p.read_text()):
        ok+=1
    else:
        bad.append((label,f,"pattern not found: "+pat))
print(f"campaign/upstream survival: {ok}/{len(checks)} present")
for label,f,why in bad:
    print("MISSING:", label, "::", f, "::", why)
# qwen4_exp upstream tree arrived
q=root/"vllm/models/qwen4_exp"
print("qwen4_exp tree:", "present" if q.is_dir() else "MISSING", "| files:", len(list(q.rglob('*.py'))) if q.is_dir() else 0)