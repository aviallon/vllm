# Strategy-B merge — verification results (post-merge tree)

Merge: `upstream/main` (b624cae81f) INTO `rebase-prep-qwen4-20261208` (11903fab15).
Merge-base fe4df3df0e. 53 conflicts predicted (merge-tree) = 53 encountered
(49 content + 4 modify/delete). All resolved; 0 unmerged paths remain.

## 1. Conflict-marker scan
`rg -l "^<<<<<<< |^>>>>>>> |^=======$" vllm/ tests/ csrc/ rust/ benchmarks/ docs/`
→ **0 files** with markers.

## 2. Python syntax (py_compile)
- 53/53 manually-resolved/ported Python files compile.
- **5630/5630** staged Python files (whole merge surface) compile; 0 failures.
  (One indentation error in gate_linear.py try/except was found and fixed.)

## 3. Undefined-name lint (pyflakes) on the 48 resolved files
- **0 undefined names** (no NameError build blockers).
- 14 unused-import warnings: 12 are pre-existing deliberate `import aiter.ops.*`
  availability probes in _aiter_ops.py (noqa); glm5next `_custom_ops` has noqa;
  fused_recurrent `.op log` was unused in HEAD too (pre-existing). The one
  introduced by the merge (async_utils `Iterator`) was removed.

## 4. Qwen4-35B-A3B reachability — PASS
`tools/rebase-prep/qwen4_moe_reachability.py` re-run against the post-merge tree
with transformers 5.16.1 and the real `Qwen/Qwen4-35B-A3B` config.json
(saved: qwen4-35b-config.json, model_type=qwen4_moe):
- [1] registry.py: Qwen4MoeForConditionalGeneration → vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration  OK
- [2] models/config.py MODELS_CONFIG_MAP entry  OK
- [3] shipped adapter: real config.json → Qwen4ExpConfig
      (model_type=qwen4_exp, text=qwen4_exp_text, vision=qwen4_exp_vision,
       hidden_size=2048, num_hidden_layers=40, hc_count=4)  OK
- REACHABILITY: PASS (rc=0). The Strategy-A glue survived (subset of upstream #71659).

## 5. Campaign-survival spot-checks — 41/41 present
Campaign-only files present: moe_megakernel_{dense,persistent,sampling}.py,
kernels/mhc/fused_seam.py, kernels/mhc/branch_stats.py,
compilation/passes/fusion/ar_norm_quant_fusion.py,
quantization/mxfp4_int4_requant.py, v1/attention/ops/dsv41_int8_wo_a_bmm.py,
v1/attention/ops/indexer_prefill_topk.py.
Symbols verified (see survival_check.py): mhc fused seam op+gate+dispatch,
gate0_ring_len/gate0_ar_stats (csrc impl + ops.h + torch_bindings + _custom_ops),
triton_scaled_mm_fused_quant + _choose_tile_shape + skinny-N tiles,
int8/{cutlass,triton,aiter} QA + fused_quant_eligible ports, int8 act-quant fusion,
mxfp4 _setup_kernel_k3_situ_gfx942 + _use_k3_situ_int4_gfx942 (restored),
Int8PtpcOnlineLinearMethod, kInt4Static64/128, AiterInt8Experts,
gfx90a router shapes + _pick_launch_config + tier4b gemv dispatch,
unit-output reduction, triton_attn 32-seg + C3 int8 tuning, gfx90a indexer flag +
streaming topk, return_progress (scheduler/output_processor/sampling_params),
retry-after admission, numa validate, engram shm reclaim, qwen4 registry+adapter.
qwen4_exp upstream tree arrived: 80 .py files.
28 campaign envs flags present in both annotation + lambda sections.

## 6. Build-risk flags (a full build/test must confirm)
- No full compile/GPU run here (no CUDA/ROCm toolchain, no torch in the lint env).
  Syntax + undefined-name + reachability are the proven gates; kernel numerics and
  end-to-end serving are UNVERIFIED and need the GPU gates in report §1.4 step 4.
- Semantic merges needing operator review (documented in report MERGE-EXECUTED):
  online int8 kInt8StaticChannelSym layer-aware dispatch; rocm_fp32_router_gemm
  arch split; layers/utils n=5 gfx90a exclusion; mhc seam dispatch order;
  indexer chunk-plan reconstruction; rocm_aiter_mla_sparse insert gate;
  triton_unified_attention tile-tuning merge; numa/mhc test-suite unions.
- numa & mhc test files merged as upstream-base + campaign-unique tests; the
  appended campaign tests (fork-refusal, fused-seam contract) need a test-run to
  confirm they still assert valid behavior against upstream's rewritten machinery.