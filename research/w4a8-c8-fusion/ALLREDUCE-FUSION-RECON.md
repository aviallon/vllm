# All-reduce fusion on the Qwen4-35B-A3B decode path (gfx90a) — reconnaissance

Read-only reconnaissance. Nothing was edited, built, or run; no GPU was touched.

- Tree: `/home/aviallon/Programing/Pro/vllm-meta/vllm-c8-fusion`
- Branch `c8-fusion-v1`, HEAD `c37f716c68194390597ba432ea61e0b0eaa4ec16` = `origin/gfx90a`
  (`git diff --stat origin/gfx90a...HEAD` is empty: everything below is in the
  base, nothing is fork-local work-in-progress on top of it).
- Model facts used: `Qwen4-35B-A3B`, `hidden_size = 2048`, `num_hidden_layers = 40`,
  `hc_count = 4` (`tools/rebase-prep/evidence/merge-exec/qwen4-35b-config.json:15,20`;
  `tools/rebase-prep/evidence/merge-exec/VERIFICATION.md:31`).
- Measured context (previous campaign, quoted, not re-measured here):
  `research/w4a8-c8-band/evidence-c8-prof-1/step-c8.txt:15,18,29,60`.

Headline: **the fused transport + fused norm machinery already exists in this tree,
is gfx90a-proven, and is NOT wired to the Qwen4 motif.** No new kernel has to be
invented from scratch — but no existing kernel has Qwen4's epilogue either.

---

## 1. Inventory of all-reduce implementations in this tree

| # | implementation | entry symbol | fused residual / RMSNorm epilogue? | dtype / arch | Python wiring | used by Qwen4 decode? |
|---|---|---|---|---|---|---|
| A | vLLM custom all-reduce (one-shot/two-shot) | `cross_device_reduce_1stage<T,ngpus>` `csrc/custom_all_reduce.cuh:37`, `cross_device_reduce_2stage<T,ngpus>` `:126`, launcher `CustomAllreduce::allreduce` `:398` | **NO** (`result` is the only output; no residual/weight/eps parameter) | fp32/fp16/bf16 (`csrc/custom_all_reduce.cu:105`); CUDA + HIP | `vllm/distributed/device_communicators/custom_all_reduce.py` (`CustomAllreduce`); selected by `CudaCommunicator.all_reduce` `cuda_communicator.py:444-453` | **YES** — `cross_device_reduce_1stage<bf16,2>`, 85.4 launches/step, 1.183 ms/step, 13.9 µs/call |
| B | vLLM custom all-gather / reduce-scatter | `csrc/custom_all_gather_reduce_scatter.cuh` / `.cu` | no | fp16/bf16/fp32 | `custom_all_reduce.py` (`all_gather`/`reduce_scatter`) | no (not on the decode AR) |
| C | QuickReduce (ROCm, MI-series) | `qr_all_reduce` `csrc/rocm/quickreduce/custom_quickreduce.cu:58`, kernels in `quick_reduce_impl.cuh` | **NO** | fp16/bf16, quantized INT8/INT6/INT4/INT3 codecs; gfx90a/gfx94x/gfx95x (`quick_all_reduce.py:337`) | `vllm/distributed/device_communicators/quick_all_reduce.py:46` (`QuickAllReduce`); created at `cuda_communicator.py:196-202`; dispatch `cuda_communicator.py:415-424` | **NO** — two reasons, §4 |
| D | AITER custom all-reduce (external lib) incl. its fused AR+RMSNorm | `aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce.custom_fused_ar_rms` (not in this tree); wrapper `vllm/distributed/device_communicators/aiter_custom_all_reduce.py:58-120`, fused entry `vllm/_aiter_ops.py:1574-1655` | **YES, external** (aiter's `fused_allreduce_rmsnorm`, one-stage and two-stage) | bf16/fp16, `hidden_dim` rows of 16-byte packs, ≤1024 packs/row, ≤80 tokens for the one-stage (`aiter_custom_all_reduce.py:92-120`) | `AiterCustomAllreduce` (`cuda_communicator.py:151-157`); fusion pass `RocmAiterAllReduceFusionPass` `allreduce_rms_fusion.py:1626` | **NO** — aiter custom AR is off on gfx90a (§4) |
| E | Triton one-shot AR + residual add + RMSNorm (+int8 quant) — **fork-written, gfx90a-proven** | `_ar_row` `vllm/kernels/triton/ar_norm_quant.py:152`, `_norm_quant_int8_kernel` `:194`; ops `torch.ops.vllm.triton_ar_norm_quant_int8` (`:977`) and `torch.ops.vllm.triton_norm_quant_int8` (`:970`) | **YES** — 2-way residual add + plain RMSNorm (Gemma expressed by pre-folding `1+w` into a fp32 weight) + per-token int8 quant, and emits the bf16 normed value as the return | bf16 input, fp32 weight, int8 out + fp32 scale; TP 2..4 (`PEERS_MAX = 3`, `:117`); gfx90a (docstring: gfx90a probe, `research/ar-rms-quant-v2-spec-2026-10-22.md`) | `ArNormQuantFusionPass` `vllm/compilation/passes/fusion/ar_norm_quant_fusion.py:622`, registered only when `pass_config.fuse_ar_norm_quant` / `fuse_norm_quant_triton` (`:636-637`); registered in `pass_manager.py:190-195` | **NO** — off by default, and no site matches (§2, §3) |
| F | MoE finalize as one collective: combine partials + AR + residual add + plain RMSNorm — fork-written, gfx90a | `moe_finalize_ar_impl` `vllm/model_executor/layers/fused_moe/moe_finalize_ar.py:472`, `moe_all_reduce` `:554` (collective alone), kernels `store_partial`/`reduce_and_normalize` `moe_finalize_ar_kernels.py:205,271` | **YES** (plain RMSNorm, no Gemma, no grouped norm) | bf16/fp32 partials, TP≥2, peer XGMI; gfx90a (tested by `tests/model_executor/test_moe_finalize_ar.py`) | `--moe-backend finalize_ar` (`vllm/config/kernel.py:145,487`) → `WNA16MoEBackend.FINALIZE_AR` `oracle/int_wna16.py:85,120-125` → `TritonWNA16ExpertsFinalizeAR.finalize_with_ar`; taken by `moe_runner.py:511-524,552-560` | **NO** — W4A16 Triton experts only; Qwen4 runs the fork's `moe_w4a8_gfx90a` experts |
| G | MiniMax-M3 NVLink-multicast fused MoE finalize (Lamport residual RMSNorm, MXFP8) | `vllm/models/minimax_m3/nvidia/ops/finalize_allreduce_norm.py:529-782` | YES (residual + Gemma RMSNorm + MXFP8 quant) | NVFP4/MXFP8, NVLink multicast; CUDA build only | MiniMax-M3 only | no |
| H | `minimax_reduce_rms` (TRT-LLM Lamport kernel) | `minimax_reduce_rms_op` `csrc/minimax_reduce_rms_kernel.h:76`, kernel `csrc/minimax_reduce_rms_kernel.cu:236` | YES (AR + RMSNorm, q/k variant) | PTX inline asm (`ld.volatile.global.v4.f32`, `:120`); built **only** under `if(VLLM_GPU_LANG STREQUAL "CUDA")` (`CMakeLists.txt:532,574`) | `vllm/model_executor/layers/minimax_rms_norm/rms_norm_tp.py` | no |
| I | NCCL symmetric-memory AR, PyNCCL, FlashInfer (all-reduce) | `torch.ops.vllm.all_reduce_symmetric_with_copy` (`cuda_communicator.py:413`), `pynccl.py`, `flashinfer_all_reduce.py` | no (FlashInfer's fused variant is CUDA-only) | NVIDIA-only in practice (`NCCL_SYMM_MEM_ALL_REDUCE_CONFIG` `min_world_size = 4`, `all_reduce_utils.py:111-119`) | `cuda_communicator.py:405-446` | no (falls through to A) |
| J | Qwen4 "monokernel" / specialized decode (AR folded into a megakernel) | `vllm/models/qwen4_exp/amd/specialized_decode/mono/…` | would be (whole layer in one kernel) | **gfx950 only**, TP=1 only, FlyDSL required (`specialized_decode/runtime.py:96-112`) | `--monokernel` opt-in | **NO** — unavailable on gfx90a/TP=2 |

`triton_poi_fused_add_all_reduce_2` (31.2 launches/step, 0.064 ms/step, 2.05 µs/call,
`step-c8.txt:18,60`) is **not** one of the above: at 2.05 µs/call it cannot contain
the 80 KiB collective (13.9 µs), and it fires once per *linear-attention* layer
(31.2 ≈ 30 of 40 layers). Its provenance was not established from the sources in
this pass → **NON VÉRIFIÉ**. It is 0.3 % of the step either way.

---

## 2. Is there a fused `AR + residual-add + RMSNorm` already? Exact signatures

**In the C++ all-reduce kernels: no.** `cross_device_reduce_1stage` and
`cross_device_reduce_2stage` take `(RankData*, RankSignals, Signal*, T* result,
int rank, int size, Gate0Cfg)` — `result` is the only output
(`csrc/custom_all_reduce.cuh:36-40`, `:125-129`). Grepping `residual|norm|eps|weight`
across `csrc/custom_collective_common.cuh` and `csrc/custom_all_gather_reduce_scatter.cuh`
returns one unrelated comment (`custom_collective_common.cuh:265`). QuickReduce's
kernels carry no epilogue either (`csrc/rocm/quickreduce/*`: no `residual|rms|norm|eps`
match).

Fused variants that *do* exist, with their real signatures:

1. **Fork Triton 3-way (E)** — `vllm/kernels/triton/ar_norm_quant.py:194`

```python
def _norm_quant_int8_kernel(
    x_ptr, res_ptr, weight_ptr, out_ptr, scale_ptr, normed_ptr,
    slot_ptr, peer0_ptr, peer1_ptr, peer2_ptr,
    flag_ptr, pflag0_ptr, pflag1_ptr, pflag2_ptr,
    eps, stride_x, stride_res, stride_out, stride_normed,
    stride_ring, stride_flags,
    H: tl.constexpr, BLOCK_H: tl.constexpr, NP: tl.constexpr, FLAG_STRIDE: tl.constexpr,
)
```
   Contract (`_contract_ok`, `:830`): `input` bf16, `weight` fp32, `residual` bf16,
   `result` int8, `scale` fp32. Numeric chain (docstring `:12-30`):
   `x_f = bf16(fp32(x_self)+Σ fp32(peer))`; `s = fp32(x_f)+fp32(res)` (never rounded);
   `res_out = bf16(s)`; `var = mean(s*s)`; `y = s·rsqrt(var+eps)·w`; **one** rounding to
   bf16; then per-token int8. Public ops: `torch.ops.vllm.triton_ar_norm_quant_int8(
   result, input, weight, scale, epsilon, residual) -> normed_bf16`
   (`_ar_norm_quant_int8_impl` `:900`, mutates `result/scale/residual`).
   Row bounds: `MAX_ROWS = 256` (comm capacity, `:95`), `FUSE_MAX_ROWS = 32` (the
   *profitable* fused regime, measured; `:98-108`) — above it, the op itself falls back
   to `AR + triton_norm_quant_int8`.

2. **Fork MoE finalize (F)** — `moe_finalize_ar_kernels.py:271`

```python
def _reduce_and_normalize_kernel(
    own_inbox_ptr, slot_ptrs, own_total_ptr, residual_ptr, weight_ptr,
    normed_ptr, residual_out_ptr, poison_ptr, epoch_ptr,
    barrier_ptr, barrier_base_ptr, M, N, SLOT_ELEMS, eps,
    TP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    MAX_SPIN: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
    NUM_CTAS: tl.constexpr, INVL: tl.constexpr, THREADS: tl.constexpr,
)
```
   Reference arithmetic, `moe_finalize_ar.py:115-133`: `residual_rms_norm(residual,
   total, weight, eps) -> (normed, residual_out)`, both in `residual.dtype`, plain
   RMSNorm (`s·scale·w`, no `1+w`).
   Its own docstring already names the Qwen4 wall (`moe_finalize_ar.py:554-563`):
   *"The residual add and the RMSNorm half needs a plain residual stream, and the
   residual this model keeps is mHC's four-stream mix, so the caller that fuses those
   two stays the layer that owns the mix."* `moe_all_reduce` is exposed in `__all__`
   and **called by nothing** in `vllm/` (only tests).

3. **AITER (D)** — external, `custom_fused_ar_rms(input_, residual, weight, epsilon,
   use_1stage=…, gemma_norm=…)->(normed, residual_out)` via
   `vllm/_aiter_ops.py:1640`; the aiter QuickReduce variant is
   `aiter.qr_all_reduce_rmsnorm(ptr, input, residual, residual_out, out, weight, eps,
   hidden_dim, quant_level, cast_bf2half)` (`_aiter_ops.py:1614-1629`), which does not
   implement Gemma's `1+w` (`:1597-1599`).

4. **`hc_combine_norm` — the epilogue Qwen4 already has, without the AR** —
   `vllm/models/qwen4_exp/amd/ops/hc.py:267`

```python
def _hc_combine_norm_kernel(
    block_ptr, res_ptr, inj_ptr, w_ptr, out_ptr, y_ptr,
    stride_block, stride_res, stride_inj, stride_out, stride_y,
    HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr,
    EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr, launch_pdl: tl.constexpr,
)
```
   Per `(row, stream)`: `inj = 2·sigmoid(inj_logit/HC)`; `out = bf16(res + block·inj)`
   (stored); `ssq` over `HC_DIM`; `y = out·rsqrt(ssq/HC_DIM + eps)`, then Gemma
   `y += y·w` (`hc.py:316-318`). `block_ptr` is the **already all-reduced** block
   output. `hc_combine_norm(...)` wrapper at `hc.py:334`, registered as
   `torch.ops.vllm.qwen4_exp_hc_combine_norm` (`hc.py:434-438`), exposed at `:463`.

---

## 3. Where the Qwen4 decode path all-reduces, and what follows it

The amd model file is `vllm/models/qwen4_exp/amd/model.py` (`Qwen4ExpDecoderLayer`
`__init__` at `:180`, `forward` at `:262`), under `@support_torch_compile`
(`:396-405`), so both the AR and the norm op are **FX nodes in one compiled graph**.

Per decoder layer, exactly two all-reduces (`reduce_results=…` at `model.py:225,
236, 245, 253`, all `not self.use_hc_sequence_parallel` → **True** for the measured
TP=2, no-SP run):

1. **Attention output projection** — `RowParallelLinear`, e.g.
   `vllm/models/qwen4_exp/amd/qsa.py:589-595` (QSA layers, `reduce_results` plumbed at
   `:530`) and `vllm/model_executor/models/qwen3_next.py:347-353` (GDN layers, `:310`)
   → `vllm/model_executor/layers/linear.py:1887-1888`
   `output = tensor_model_parallel_all_reduce(output_parallel)`
   → `vllm/distributed/parallel_state.py:748` `torch.ops.vllm.all_reduce`
   (`use_custom_op_call` is True on ROCm: `platforms/rocm.py:1447-1448`)
   → `CudaCommunicator.all_reduce` → `CustomAllreduce.custom_all_reduce`
   → `cross_device_reduce_1stage<bf16,2>`.
2. **MoE final output** — `moe_runner.py:552-560`
   `states = tensor_model_parallel_all_reduce(states)` (same op, same kernel).

What consumes each AR output — **not** `fused_add_rms_norm`:

```
attn_out  = self_attn(block_input)                      # AR #1 inside o_proj
... mlp_hc.combine_and_mix(hidden_states, attn_out, injection)   # model.py:327
      -> GatedResidual.combine_and_mix                  # amd/hyperconnection.py:287
         -> hc_combine_norm(residual, prev_block_output, prev_injection,
                            self.hc_norm.weight, eps, hc_count)   # :322
            -> torch.ops.vllm.qwen4_exp_hc_combine_norm
               -> _hc_combine_norm_kernel[N, hc_count]  # amd/ops/hc.py:267
mlp_out   = self.mlp(block_input)                       # AR #2 inside the MoE runner
... next layer's attn_hc.combine_and_mix(hidden_states, mlp_out, injection)  # model.py:305,327
```

So the residual add + norm are **already one fused Triton kernel** (3-way combine +
per-stream grouped Gemma RMSNorm over `hc_count·hidden = 8192`), and the missing
fusion is exactly the seam between `cross_device_reduce_1stage`'s output and
`_hc_combine_norm_kernel`'s `block_ptr` input. The `mix()` path (`hyperconnection.py:262-285`,
norm-only, `grouped_gemma_rmsnorm`) is used only for the first layer / PLE materialization.

Why no existing Inductor pattern matches this pair:
`AllReduceFusedAddRMSNormPattern` / `AllReduceFusedAddGemmaRMSNormPattern`
(`allreduce_rms_fusion.py:466`, `:601`) require an `auto_functionalized`
`fused_add_rms_norm` node with a **single** full-width `residual` — Qwen4's epilogue is
a 3-way combine with an injection gate over `hc_count` streams, a different op.
`ArNormQuantFusionPass` (E) additionally requires a trailing per-token int8 quant
(`_composite_check` `:617-627`), and Qwen4's dense GEMMs are bf16
(`dense_gemm_n_kernel(unsigned short const*, …)`, `step-c8.txt:29`), not int8.

---

## 4. What gates the custom all-reduce on/off here

Dispatch order (`cuda_communicator.py:329-337`, log at
`cuda_communicator.py:386`): `FLASHINFER_PCIE_IPC, FLASHINFER, NCCL_SYMM_MEM,
QUICK_REDUCE, AITER_CUSTOM, CUSTOM, SYMM_MEM, PYNCCL`.

- **Global switch**: `_ENABLE_CUSTOM_ALL_REDUCE` (`parallel_state.py:1779`, set by
  `--disable-custom-all-reduce`); only the *exact* group named `tp:*` may use it
  (`cuda_communicator.py:57-60`).
- **CustomAllreduce is disabled** if: extension missing; world size ∉ {2,4,6,8}
  (`custom_all_reduce.py:233-252`, `_SUPPORTED_WORLD_SIZES`); topology unsupported
  (multi-node without NVLink, `:240-244`); IPC/allocation failure. Per call,
  `should_custom_ar` (`:569-590`) requires dtype ∈ {fp32,fp16,bf16}, `nbytes % 16 == 0`,
  weak-contiguity, and `inp_size < max_size` (2 GiB … `2048 MB`) at world size 2.
- **Env knobs**: `VLLM_CUSTOM_ALLREDUCE_ALGO` (`1stage`/`2stage`,
  `custom_all_reduce.cuh:432-450`; with `world_size == 2` the one-stage kernel is taken
  unless forced, `:455-465`); `VLLM_BATCH_INVARIANT` (disables custom AR, quick AR,
  AITER AR, every AR fusion — `custom_all_reduce.py:206,588`;
  `enable_allreduce_rms_fusion` `config/vllm.py:237-239`); `VLLM_ALLREDUCE_USE_SYMM_MEM`
  (default 1, `envs.py:2349`, needs world ≥ 4); `VLLM_ALLREDUCE_USE_FLASHINFER[_PCIE_IPC]`;
  `VLLM_SKIP_P2P_CHECK` (`custom_all_reduce.py:95`).
- **Fork research gates inside the kernel** (they are live in this build):
  `VLLM_AR_WAITB_SPIN` (default 1), `VLLM_AR_NOSYNC` (default 0),
  `VLLM_AR_SPIN_TEST{,_TICKS,_EVERY,_RING}` + `VLLM_AR_SPIN_TEST_DUMP_S`
  (`custom_all_reduce.cuh:243-300`, `envs.py:366-387`). `VLLM_AR_NOSYNC=1` makes the
  all-reduce **numerically wrong by construction** (`cuh:78-83`) — it is a ceiling
  probe, never a deliverable.

**QuickReduce on gfx90a here: compiled, wired, advertised — and off, twice over.**

- Compiled: `csrc/rocm/quickreduce/{torch_bindings.cpp,custom_quickreduce.cu}` are added
  unconditionally for HIP (`CMakeLists.txt:372-376`); `base.h` has gfx90a branches
  (`csrc/rocm/quickreduce/base.h:26,102-103`).
- Advertised: `QuickAllReduce._rocm_arch_available` accepts `gfx90a`
  (`quick_all_reduce.py:331-338`), world sizes {2,4,8} (`:51`).
- Off #1 — **config**: `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` defaults to `NONE`
  (`envs.py:1717-1721`), and `QuickAllReduce.__init__` returns early on `NONE`
  (`quick_all_reduce.py:187-193`), leaving `disabled = True` → the backend never appears.
  The measured run shows exactly that: `Using ['CUSTOM', 'PYNCCL'] … out of
  ['FLASHINFER_PCIE_IPC','FLASHINFER','NCCL_SYMM_MEM','QUICK_REDUCE','AITER_CUSTOM',
  'CUSTOM','SYMM_MEM','PYNCCL']`
  (`tools/rebase-prep/w4a8-qwen4/evidence/session-qwen4-w4a8-4.log.txt:32`).
- Off #2 — **size**: even enabled, `should_quick_allreduce` requires
  `inp_size >= _QR_MIN_SIZE[(bf16, 2)][level]` = 2 MiB (FP) / 8 MiB (INT8/INT6/INT4/INT3)
  (`quick_all_reduce.py:57-67,371-380`). The decode payload is ~80 KiB → QR can only be
  used by overriding `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB` (`envs.py:1743`).
  QuickReduce therefore is **not a path for this payload** (and it has no norm epilogue).

**AITER on gfx90a: refused by name.** `VLLM_ROCM_USE_AITER` defaults to `False`
(`envs.py:1484-1486`) and the fork disables aiter paths on gfx90a explicitly —
`vllm/platforms/rocm.py:1471-1473` (*"AITER not built for gfx90a, rmsnorm → SEGV"*),
`vllm/_aiter_ops.py:3194-3199` (`are_gdn_triton_kernels_available … and not on_gfx90a()`).
`is_custom_all_reduce_enabled()` is under `@if_aiter_supported`
(`_aiter_ops.py:2893-2894,380-391`) and `use_aiter_allreduce` requires it
(`cuda_communicator.py:76-81`), so `aiter_ar_comm` is never created and
`RocmAiterAllReduceFusionPass` bails at `allreduce_rms_fusion.py:1640-1653`
(*"Set VLLM_ROCM_USE_AITER_CUSTOM_AR=1"*). Same reason `enable_allreduce_rms_fusion`
returns False (`config/vllm.py:241-247`), which is why the step carries a plain AR and
not an aiter-fused one.

**Pass defaults in this build:** `fuse_allreduce_rms` follows
`enable_allreduce_rms_fusion` (level 2/3) → False on gfx90a; `fuse_ar_norm_quant`
is **False** at every optimization level (`config/vllm.py:316,339,362,385`). The
measured serve flags set only `-cc.pass_config.fuse_norm_quant=True`
(`research/w4a8-c8-band/REPORT.md:63`), so **no AR-fusion pass was active at all**.

---

## 5. Minimal edit set for a fused variant to actually be USED

Target motif (Qwen4, TP=2, decode):

```
partial[t,d] = Σ_r  block_out_r[t,d]                       # [N,2048] bf16, N<=32
out[t,s,d]   = bf16( res[t, s*2048+d] + partial[t,d]*inj(t,s) )     # s in [0,4)
xn[t,s,d]    = out·rsqrt(mean_d(out²)+eps)·(1+w)                    # grouped Gemma
```

Recommended shape: **no model-file edit**, an Inductor pattern pass that replaces
`all_reduce + qwen4_exp_hc_combine_norm` with one new custom op (this is exactly the
integration point the fork already uses for the w8a8 variant —
`ar_norm_quant_fusion.py:6-28`).

| # | file | symbol / change | ownership |
|---|---|---|---|
| 1 | `vllm/kernels/triton/` (new file, e.g. `hc_ar_combine_norm.py`) | new `@triton.jit` kernel + `direct_register_custom_op(op_name="qwen4_exp_hc_combine_norm_ar", …)`, reusing `ArNormQuantComm` + `ring_geometry` + `_zero_flags` verbatim from `vllm/kernels/triton/ar_norm_quant.py:413-495` (publish slot / int32 release-acquire flag / in-kernel `seq`) | **fork-owned** (same lineage as E) |
| 2 | `vllm/compilation/passes/fusion/` (new file, e.g. `hc_ar_norm_fusion.py`) | pattern: `torch.ops.vllm.all_reduce(x, group_name)` + `auto_functionalized(torch.ops.vllm.qwen4_exp_hc_combine_norm)(residual, x, injection, w, eps, hc)` → new op; `extra_check` = decode regime (`rows<=32`), bf16/fp32 dtypes, `hc·D` static, TP=2..4 | **fork-owned** (new file) |
| 3 | `vllm/compilation/passes/pass_manager.py:201-205` | `if self.pass_config.<newflag>: self.passes += [HcArNormFusionPass(config)]` — 2 lines, before `fuse_allreduce_rms` | **heavily-shared core** (upstream file) |
| 4 | `vllm/config/compilation.py:280,361` + `vllm/config/vllm.py:316,339,362,385` | new `PassConfig` field + its value in the four optimization-level dicts | **heavily-shared core** (upstream files) |
| 5 | `vllm/models/qwen4_exp/amd/ops/hc.py:434` (only if a layer-level call is preferred over a pattern pass) | route `hc_combine_norm` to the fused op when the peer partial is available | upstream model file (campaign has never touched `vllm/models/qwen4_exp/`, `REBASE-PREP-REPORT.md:112-114`) |
| 6 | `vllm/models/qwen4_exp/amd/model.py:225,236,245,253` + `hyperconnection.py:287` (only for the layer-level variant) | `reduce_results=False` at the two sites and pass the **un-reduced** partial into `combine_and_mix` | upstream model files |

Nothing is needed in `csrc/`, in `custom_all_reduce.cuh`, or in the communicator:
`CustomAllreduce.create_shared_buffer` is a `@staticmethod`
(`custom_all_reduce.py:895-906`), which is what `ArNormQuantComm` already uses
(`ar_norm_quant.py:435-450`), so no `ca_comm` instance is required and the existing
`cross_device_reduce_1stage` can be left untouched.

Hard pre-conditions to check **before** writing code:

- **row count per site.** `FUSE_MAX_ROWS = 32` (`ar_norm_quant.py:98`): above it the
  fork's own kernel is measured slower than the chain it replaces (128 rows:
  31.29 vs 27.74 µs). The reported ~80 KiB payload = 40 960 bf16 = 20 rows at
  `hidden = 2048` → inside 32, but the row count *per site* is **NON VÉRIFIÉ**
  (the trace reports a per-call average over 85.4 calls/step, no shapes).
- **numerical boundary.** `_hc_combine_norm_kernel` rounds the combine to bf16 before
  the norm (`hc.py:314-317`) and the AR output is already bf16; the fused kernel must
  reproduce `bf16(fp32(self)+fp32(peer))` then round `out` again — E's chain already
  does exactly this (`ar_norm_quant.py:12-30`).
- **`hc_count = 4` weight layout.** `W_SHARED` (weight numel == `hc_dim`) vs
  per-branch (weight numel == `hc_count·hc_dim`) both exist (`hc.py:60,299-301`).
- **graph capture.** The ring's `seq` must stay in-kernel (E's `PEERS_MAX` docstring,
  `:117-149`); a host-side counter is frozen by capture.
- **both AR sites** should be covered or neither is worth it: attention `o_proj`
  (40/step) and MoE finalize (40/step) — 2 of 85.4 launches/step are not from these sites.

---

## 6. What is NOT supported (state plainly)

- **No C++/HIP all-reduce kernel in this tree has a residual/RMSNorm epilogue.**
  `csrc/custom_all_reduce.cuh` (1-stage, 2-stage), `csrc/custom_all_gather_reduce_scatter.cuh`
  and `csrc/rocm/quickreduce/*` have no `residual`/`norm_weight`/`eps` parameter. Any
  fused variant here is Triton (`vllm/kernels/triton/`, `moe_finalize_ar_kernels.py`)
  or external (aiter).
- **The aiter fused AR+RMSNorm is unavailable on gfx90a by design**:
  `vllm/platforms/rocm.py:1473` — `and not on_gfx90a()  # AITER not built for gfx90a,
  rmsnorm -> SEGV.` plus `_aiter_ops.py:3194-3199`. The whole
  `RocmAiterAllReduceFusionPass` (`allreduce_rms_fusion.py:1626`) is therefore dead
  code on this part.
- **The NVIDIA-side fused variants are CUDA-only**: `csrc/minimax_reduce_rms_kernel.cu`
  is appended only inside `if(VLLM_GPU_LANG STREQUAL "CUDA")` (`CMakeLists.txt:532,574`)
  and uses inline PTX (`:120`); FlashInfer's `fused_allreduce_rmsnorm` is kept for
  CUDA by `enable_allreduce_rms_fusion` (`config/vllm.py:243-255`,
  `current_platform.is_cuda() and is_device_capability(90|100)`); MiniMax-M3's
  fused finalize is NVLink-multicast (`tests/models/minimax_m3/test_finalize_allreduce_norm.py:14-16`
  skips unless CUDA).
- **QuickReduce cannot serve this payload** (min 2 MiB for bf16 TP=2,
  `quick_all_reduce.py:57-67`) and has no norm epilogue.
- **`finalize_ar` (MoE finalize as one collective) is W4A16-only**
  (`vllm/config/kernel.py:487`), so it cannot be selected for the Qwen4 w4a8 experts;
  its kernel is reachable only through `TritonWNA16ExpertsFinalizeAR`
  (`oracle/int_wna16.py:120-125`).
- **The Qwen4 monokernel is gfx950-only, TP=1-only, FlyDSL-only**
  (`vllm/models/qwen4_exp/amd/specialized_decode/runtime.py:96-112`).
- **`VLLM_AR_NOSYNC=1`** produces wrong results by construction
  (`csrc/custom_all_reduce.cuh:78-83`) — ceiling probe only.

---

## 7. The four tests: what they actually cover, and reachability from Qwen4

| test | component | reachable from Qwen4 decode on gfx90a? |
|---|---|---|
| `tests/compile/fusions_e2e/test_tp2_ar_rms.py` | end-to-end `fuse_allreduce_rms` / `fuse_ar_norm_quant` fusions on TP=2, dummy weights, models `llama3_8b_fp8`, **`qwen3_a3b_fp8`**, `deepseek_coder_v2_lite_fp8` on ROCm (`:39-53`); on ROCm it asserts the **aiter** AR+RMS pattern (`:143-152`) | **No.** It covers *Qwen3-A3B*, not Qwen4, and on ROCm it asserts the aiter pass, which is dead on gfx90a (§4). It is the right harness to copy for a new motif. |
| `tests/compile/passes/distributed/test_fusion_all_reduce.py` | unit-level `AllReduceFusionPass` + `RocmAiterAllReduceFusionPass` pattern tests on synthetic FX graphs, incl. `_fused_ar_workspace_hidden_dim` / `_select_flashinfer_allreduce_use_oneshot` (`:13-20`) | **No** — synthetic `RMSNorm`/`GemmaRMSNorm` + `fused_add_rms_norm` graphs. It is the assertion style to imitate. |
| `tests/model_executor/test_moe_finalize_ar.py` | the **F** kernel (`moe_finalize_ar`), off-GPU: arithmetic vs a two-reduce reference, backend-name selection, and **"both kernels compile for gfx90a"** with `--noconftest` (`:1-20,373-460`); real shapes M=8, H=5120, TP=4 | **No** for Qwen4 (`hidden 2048`, w4a8 experts, `--moe-backend finalize_ar` is W4A16). It is the closest existing gfx90a proof that an in-tree fused residual+RMSNorm Triton kernel compiles and runs on this part. |
| `tests/models/minimax_m3/test_finalize_allreduce_norm.py` | MiniMax-M3 (G) NVLink-multicast fused MoE finalize; explicitly `skipif(torch.version.cuda is None)` (`:10-12`) and asserts `disable_custom_all_reduce` turns it off (`:15-40`) | **No** — NVIDIA-only, different model. |

---

## 8. Open / NON VÉRIFIÉ

- **`triton_poi_fused_add_all_reduce_2` provenance** — NON VÉRIFIÉ. Named as if it
  contained an `all_reduce`, but 2.05 µs/call cannot hold the 80 KiB collective that
  costs 13.9 µs; it fires once per linear-attention layer (31.2 ≈ 30/40). Not resolved
  from the sources in this pass. Total cost 0.064 ms/step (0.3 %).
- **Rows per AR site** — NON VÉRIFIÉ. `80 KiB ⇒ 20 rows @ hidden 2048` is arithmetic,
  not a measurement; the trace records an average payload, not per-site shapes. This
  decides whether `FUSE_MAX_ROWS = 32` covers the site.
- **Where the 85.4 launches come from** — `2 × 40 layers = 80` accounts for the two
  sites; the remaining ~5.4/step were not attributed in this pass (NON VÉRIFIÉ).
- **Whether the `hc_combine_norm` custom op is still an `auto_functionalized` node in
  the Inductor graph on this torch version** — NON VÉRIFIÉ without a graph dump; the
  pass would have to run after `NormalizeAutoFunctionalizedPass`
  (`pass_manager.py:174-179`), exactly as `allreduce_rms_fusion.py` does.
- **Whether an 80 KiB QR-FP all-reduce would beat `cross_device_reduce_1stage` on
  gfx90a** — NON VÉRIFIÉ (QR's own tables say it is out of regime; nobody measured it
  below 2 MiB).
