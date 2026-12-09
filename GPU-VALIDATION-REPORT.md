# GPU Validation Report — Strategy-B merged branch

- **Date**: 2026-12-09 (Europe/Paris)
- **Branch validated**: `rebase-prep-qwen4-20261208` @ `3c66771cd6` (the executed
  Strategy-B merge `a89afad9a6`: campaign base `11903fab15` + upstream/main
  `b624cae81f`, 53 conflicts resolved)
- **Image**: `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-3c66771cd6-justai120`
  registry manifest digest `sha256:aa9fc508c8f065d2940d9d1617d052c8d26b41f23b484f140689c168c3377e7e`
  (proven equal to the local image id by `verify_registry_digest.sh`, both tags)
- **Hardware**: aragorn, 2× AMD Instinct MI210 (gfx90a, 63.98 GiB each) per session,
  DRA claim via the Kueue `gpu-test` queue (quota 2 GPU / 32 CPU / 128 GiB)
- **Scope decisions (operator, this session)**:
  - DSv4.1 smoke-load gate **SKIPPED** (« You can skip step 3 »). The DSv4.1
    coexistence claim (4329 upstream commits + campaign dsv41 work) is therefore
    **NOT GPU-validated** — open item, not a pass.
  - The gfx90a W4A8-Int8 MoE seam (branch `gfx90a-qwen4` @ `a0bb4ddba2`) is a
    **parallel branch**, neither in the merged tree nor in the campaign base
    (`git merge-base --is-ancestor` fails both ways). Operator decision
    **Option A**: it will be merged/rebased OVER this tree as a second step.
    This report validates the upstream-merge part only; this tree's readiness
    ≠ the final integrated state.

## Verdict summary

| # | Gate | Verdict | Evidence |
|---|------|---------|----------|
| 1 | BUILD (csrc/HIP compile + wheel + image + push) | **PASS** | `evidence-3c66771cd6/build-*.log`, `registry-digest-3c66771cd6.txt` |
| 2 | Kernel/quant unit tests | **PASS** (after harness fixes; 1 dependency finding F5) | int-gpu1/3/4 logs |
| 3 | Qwen4-35B-A3B smoke-load + generations (TP=2) | **PASS** | `int-gpu2-attempt3-session.log` |
| 4 | mhc/numa test suites | **FAIL — characterized open items** (F1 race-like/toolchain-sensitive, unresolved; F2–F4 provenance clashes, git-attributed) | int-gpu1/3 logs, git attribution below |

**Integration-readiness statement**: the merged tree **builds clean and serves
Qwen4-35B on gfx90a** — the two highest-risk mechanical claims of the merge hold.
It is **NOT integration-ready as-is**: (a) the mhc TileLang path on gfx90a fails
its numerical tests in a race-like, toolchain-sensitive way that the 3-arm A/B did
NOT resolve to a single cause (F1, open); (b) the numa/branch_stats/dsv41-consumer
failures are git-attributed kernel-vs-test provenance clashes needing operator
decisions (F2–F4); (c) the wheel-only image route has two deployment gaps
(F5 orjson breaks `vllm serve`, F6 tilelang pin mismatch). The DSv4.1
coexistence claim remains unvalidated (skipped), and the W4A8 seam merge
(Option A) is still ahead.

---

## Gate 1 — BUILD: PASS

Mechanism: the proven dsv41 wheel-only route (campaign recipe
`aragorn/research/deepseek-v41-flash-int4-2026-12-02/engram-clean-2026-12-07/`),
adapted as a labeled harness (`tools/rebase-prep/evidence/gpu-validation/`):

- base nightly pinned by digest `docker.io/vllm/vllm-openai-rocm@sha256:94e39a6e…`
  (torch 2.12.0+rocm10.0.0, Python 3.12.15, triton 3.8.0, tilelang **0.1.10**);
- context = `git archive 3c66771cd6` (no `.git`), built on the **workstation**
  (podman), `PYTORCH_ROCM_ARCH=gfx90a`, `MAX_JOBS=8`,
  `VLLM_VERSION_OVERRIDE=0.31.1rc0+3c66771cd6`;
- triton_kernels pin updated to the merged tree's cmake pin
  `3ef5021860f07f76820cce2e4c8e92d5e834bf39`
  (`cmake/external_projects/triton_kernels.cmake`);
- merge-lineage content gates before the compile (campaign seams mhc/dsv41/qwen4_exp
  present, registrations, `numa_wrapper.sh` packaged; quickreduce gate path updated
  to `csrc/rocm/quickreduce/base.h` — the merge moved it);
- final stage: numactl + explicit `pip uninstall vllm` + `--no-deps` wheel install,
  then a GPU-less identity gate on the installed package;
- E=48 MI210 int4_w4a16 MoE tile table layer added (13 entries), campaign parity.

**The full csrc/HIP compilation of the merged tree succeeded** — the merge report's
5630/5630 `.py` compile check did not exercise this; it is now exercised. Rust
frontend skipped (no cargo in the nightly; `setuptools-rust` optional, same as the
campaign recipe).

Two build iterations were needed, both in the **harness identity gate**, not in
kernel/campaign code (no repo code was patched):
1. GPU-less import of `vllm.platforms.rocm` resolves `_GCN_ARCH` via
   `torch.cuda.get_device_properties` → fixed with the campaign's own
   process-scoped stub pattern (`verify_moe_finalize_ar.py`);
2. `layers/mhc.py` probes aiter at import (rocminfo chip detection, impossible in
   a GPU-less builder) → the gate checks `fused_seam` import + `layers/mhc.py`
   presence instead; the real import is proven by the GPU suites.

Honesty note: the first attempt's full compile log was overwritten by the retry
runs (same evidence path); the retained logs record the cached builder stages and
the final stages in full. Compile warnings observed on attempt 1: deprecated HIP
API declarations in `csrc/cumem_allocator_compat.h` (hipCtxGetCurrent /
hipCtxSetCurrent / hipDevicePrimaryCtxRetain) — warnings only.

Installed-package identity gate output (build log lines 52–57):
`vllm version OK: 0.31.1rc0+3c66771cd6`, `fused_seam import OK`,
`registrations OK: Qwen4ExpForCausalLM, DeepseekV41ForCausalLM,
Qwen4ExpForConditionalGeneration, Qwen4MoeForConditionalGeneration, Qwen4ExpMTP`,
`numa_wrapper.sh packaged OK`.

Push: Harbor `robot$aragorn`, password via stdin from the git-crypt'd file (never
printed); tag counter allocated by registry probe (119 was the highest, 120 free);
both tags (`…-justai120`, `strategy-b-merged-validation-3c66771cd6`) resolve to one
manifest whose config digest equals the local image id
(`evidence-3c66771cd6/registry-digest-3c66771cd6.txt`). 48 layers, 16.88 GB.
Nothing was imported into the node's containerd; the node pulled from the registry.

## Gate 2 — Kernel/quant unit tests: PASS

Suites run against the **installed wheel** of the merged-tree image, on a gfx90a
MI210, via a mini `tests/` tree extracted from the merged worktree (selected files
+ helper modules; root conftest replaced by a labeled shim carrying verbatim copies
of the fixtures used — the real 2126-line conftest assumes the full serving stack).

| Group | Result | Session |
|-------|--------|---------|
| `tests/kernels/quantization/test_int8_kernel.py` + `test_int8_quant.py` | **334 passed**, 15 warnings, 192 s | int-gpu1 |
| `tests/kernels/test_dsv41_int8_wo_a_bmm_interpreted.py` + `test_dsv41_mega_attn_layouts.py` | **5 passed, 3 skipped** (DeepGEMM/CUDA-gated), 41 s | int-gpu3 (fixed harness) |
| moe: `test_moe_kernel_oracle.py`, `test_fused_topk.py`, `test_grouped_topk.py`, `test_count_expert_num_tokens.py`, `test_fused_globalize_align_block_size.py` | **2136 passed, 586 skipped**, 54 s | int-gpu4 (fixed shim) |
| `tests/kernels/mhc/test_mhc_tilelang_jit.py -k hijack` (HIP-symbol hijack guard) | **1 passed** | int-gpu3 |

Harness adjustments (all labeled, none touches kernel/campaign code):
- the interpreted-kernel dsv41 tests load the kernel **source** by repo-relative
  path; the mini tree carries tests only → the file is copied from the installed
  wheel and **sha256-proven identical** to the worktree copy
  (`dsv41_int8_wo_a_bmm.py`, check `OK` in the logs). First-pass failures
  (3 × `FileNotFoundError`) were this harness gap, not kernel failures.
- `dist_init` fixture: first shim omitted it (1 setup error), then importing
  `tests.utils` pulled the serve CLI stack → **orjson missing** (finding F5);
  final shim copies `ensure_current_vllm_config` verbatim and is self-contained →
  the previously-erroring `test_modelopt_fp8_converts_oot_weights` **passes**.
- `check_no_tilelang_hijack.py` was missing from the first payload (1 failure);
  shipped in the fixed payload → passes.

Skips are hardware-gated (CUDA-only, flashinfer, DeepGEMM unsupported on gfx90a,
SM100-only) — expected on MI210, not silent drops.

## Gate 3 — Qwen4-35B-A3B smoke-load: PASS

`/srv/models/Qwen4-35B-A3B` (bf16, 33 safetensors shards, 105.84 GiB on disk),
offline `LLM()` API, TP=2, `gpu_memory_utilization=0.92`, `max_model_len=4096`,
`max_num_seqs=8`, `enforce_eager=True`, `trust_remote_code=True` (see open items).
Full log: `evidence-3c66771cd6/int-gpu2-attempt3-session.log` (205 lines, read in full).

**Weight-name compatibility (the merge report's UNVERIFIED item): CLOSED.**
33/33 shards loaded in 67.3 s, zero missing/unexpected-name errors.
Architecture resolved `Qwen4MoeForConditionalGeneration` → the AMD
`Qwen4ExpForConditionalGeneration` path; `tokenizer_mode=qwen4` auto-selected.

**Memory situation (measured, per card, both TP ranks identical):**

| Quantity | Value |
|----------|-------|
| Device total | 63.98 GiB (MI210) |
| Free at startup | 62.68 GiB |
| Weights + non-torch | **41.86 GiB** (model loading took 40.48 GiB) |
| Peak activation | 0.87 GiB |
| KV cache allocated | **16.13 GiB = 328,643 tokens** (1364 blocks × 1088) |
| Budget at util 0.92 | 58.87 GiB |
| Max concurrency @ 4096 tokens | **80.24×** |

The naive estimate (106 GB / 2 = 53 GB/card) overstates the GPU footprint: the
PLE n-gram embedding lives in **pinned CPU RAM** (`weight_device=cpu, pinned=True`),
and the measured per-card weight footprint is 41.86 GiB. **Runnable, not just
loadable**: 16 GiB of KV cache and 80× concurrency at 4096 context remain after
weights. Load wall time 265.5 s (init + profile + warmup 124.75 s); 3 prompts ×
64 tokens generated in ~11 s eager.

**The Qwen4-Exp AMD path EXECUTED** (backend table from the log):
- `GDN_ATTN` × 30 linear-attention layers (Triton/FLA prefill kernel,
  `fused_recurrent` packed-decode `num_warps=1`);
- `QWEN4_EXP_QSA_TRITON` × 10 full-attention layers + `QWEN4_EXP_QSA_INDEXER` × 20
  indexer caches (QSA path);
- `PLE_SHORT_CONV_ATTN` × 1 (layer 1 PLE);
- mHC hyperconnection weights loaded and served (`attn_hyper_connection`,
  `mlp_hyper_connection`, `hyper_connection_mixer` — HC path);
- MoE: `TritonExperts` × 40 layers, E=256, using the **MI210 tuned config from the
  wheel** (`E=256,N=256,device_name=AMD_Instinct_MI210.json`);
- campaign seams visible in the log: skinny-GEMM guard on lm_head
  (124160×2048 > 256 MiB cap → wvSplitK skipped), `[ar-retrait] waitb_spin=1`,
  `[ar-vol] mode=off`, custom all-reduce `['CUSTOM','PYNCCL']` for TP;
- vision tower loaded (27 FLASH_ATTN blocks), multi-modal warmup 6.0 s.

**Generations (greedy, coherent):**
- "The capital of France is" → " Paris. …" (continues into a syllogism discussion);
- "Compute 17*23 step by step:" → correct decomposition 17*20=340, 17*3=…;
- "Write one sentence about the ocean:" → coherent ocean sentence.

**MTP: NOT exercised.** The checkpoint has no nextn/MTP weights
(`num_nextn_predict_layers=None`; engine `speculative_config=None`). The QSA and
HC paths are proven; the MTP claim stays open (needs a checkpoint with MTP weights).

Warnings observed (full inventory in the log): slow tokenizer (custom tokenizer,
no fast version); `torchcodec` optional module absent; GELU-tanh instability
fallback on ROCm; `queue-intercept` system-memory ring fallback (profiling
descriptor); one 60 s `shm_broadcast` stall during warmup (JIT compilation);
lm_head skinny-GEMM guard (above); extensible-KV-cache headroom advisory;
shutdown force-killed workers after grace period + 1 leaked shared_memory object
(shutdown hygiene, post-generation).

**`Op 'sparse_attn_indexer' doesn't exist … enabling has no effect`**: benign for
Qwen4-on-AMD. The op IS registered in the tree
(`vllm/model_executor/layers/sparse_attn_indexer.py:1362`,
`direct_register_custom_op(op_name="sparse_attn_indexer")`) but its module is only
imported by consumers (DSv4.1 attention, NVIDIA/XPU QSA); the AMD Qwen4 path uses
`qwen4_exp/amd/qsa.py` and never imports it, so the global `+sparse_attn_indexer`
compile enablement is a no-op there. Not a missing kernel.

### Open items from Gate 3 (do not paper over)
1. **MTP unexercised** (no nextn weights in this checkpoint).
2. **`trust_remote_code=True` required**: the checkpoint ships custom tokenizer
   code; transformers refuses to load it without the flag (attempt-1 failure,
   `int-gpu2-attempt1-session.log`). The production load path (`vllm serve`) will
   need the same flag or a vendored/fast tokenizer — it must not become a silent
   dependency.
3. **F5 (orjson)** below breaks `vllm serve` in this wheel-only image; the offline
   `LLM()` path used here does not import it.

## Gate 4 — mhc/numa suites: FAIL (findings, attributed; not patched)

First pass (int-gpu1, full log read): mhc **22 failed / 245 passed / 221 skipped**
(796 s); mhc warmup suite **5/5 passed**; numa **3 failed / 117 passed**.
Every failure was classified and attributed with git evidence; none was "fixed".

### F1 — mhc TileLang numerics on gfx90a: race-like, toolchain-sensitive, NOT provenance-attributed (14 failures in the full suite)

Failing tests (all in `tests/kernels/mhc/test_mhc_kernels.py`):
`test_mhc_pre_tilelang[False-4-4096-{1,4,128}]`, `[False-4-7168-128]`;
`test_mhc_fused_post_pre[4-{4096-{1,4,8,128},7168-{1,4,8}}]`;
`test_deepseek_v41_mhc_pre_delayed[{False-False,True-False}-carried-{33,1024}]`;
`test_deepseek_v41_mhc_fused_post_pre_delayed[True-4096-128]`;
`test_mhc_fused_post_pre_delayed_custom_op_supports_compile[{False,True}-True]`.
Divergences are large (e.g. 30.8 % elements mismatched, greatest absolute diff
17.5 vs 0.016 allowed; 48–50 % mismatch on the fused pre output) — not tolerance
noise. The TileLang compiler emits
`[ThreadSync] Hoisting sync from inside if to before if. Condition is not safe
for in-if sync: tx < 32` while compiling `mhc_pre_big_fuse_tilelang`.

Git attribution (verified):
- `vllm/model_executor/kernels/mhc/tilelang.py` and `tilelang_kernels.py`:
  **HEAD == upstream `b624cae81f`**, ≠ campaign base (111 / 68 changed lines).
  The upstream delta includes wrapping the sinkhorn iteration loop in
  `if rms[0] >= 0.0:` (a NaN-guard whose comment says `T.isfinite does not lower
  on HIP`) — a conditional containing thread-synced reductions, exactly what the
  ThreadSync warning flags.
- The failing **test bodies are byte-identical** across campaign base, upstream
  and HEAD (AST-extracted comparison) — the tests are not the variable.
- `fused_seam.py` (campaign) kept identical to the campaign base.

**A/B discrimination (int-gpu3, pod-only overrides, never a repo patch):** the same
failing subset runs on the same image with the kernel source swapped, sha256-proven.
Three attempts were needed to make the experiment valid — each failure mode is
recorded so the next session does not repeat it:

1. *Attempt 1* overrode both `tilelang.py` and `tilelang_kernels.py` with the
   campaign versions → died at **collection**: the union test module imports
   `mhc_fused_post_pre_tilelang_reuse_residual`, an upstream-only wrapper symbol
   (`int-gpu3-session.log`, rc=2).
2. *Attempt 2* overrode only `tilelang_kernels.py` (the numerics), keeping the
   upstream wrapper → control 13 failed / 45 passed, override 12 failed / 46 passed.
   **VACUOUS**: the override arm shows **zero TileLang compile lines** — the JIT
   disk cache (`$HOME/.tilelang/cache`) served the control's compiled binaries, so
   both arms executed the same upstream-compiled kernel
   (`int-gpu3-attempt2-session.log`).
3. *Attempt 3* (completed): three arms, each with a **fresh `TILELANG_CACHE_DIR`**
   (control = installed upstream kernels; override = campaign `tilelang_kernels.py`,
   sha `61a384a0…`; arm 3 = upstream kernels + **tilelang 0.1.15**, the merged
   tree's pin, installed in the pod as a labeled environment adjustment).

**Nondeterminism observed (same image, same compiled kernels):** the failing shape
set SHIFTS between runs — int-gpu1 failed `test_mhc_pre_tilelang` at
4096-{1,4,128} + 7168-128 while the int-gpu3 control failed 4096-128 + 7168-8
(the others passed). A deterministic semantic change would fail the same shapes
every time; a shifting failure set points at a **race in the compiled kernel** —
consistent with the ThreadSync hoisting warning on the upstream NaN-guard
conditional (`if rms[0] >= 0.0:` wrapping thread-synced sinkhorn reductions).

<!-- AB-RESULT -->
**Attempt-3 result (three arms, each cold-cache, recompilation proven by the
TileLang compile lines in every arm):**

| Arm | kernel source | tilelang | result (subset: 70 tests) |
|-----|---------------|----------|---------------------------|
| control | upstream-adopted (installed) | 0.1.10 | **12 failed** / 46 passed / 12 skipped |
| override | campaign-base `tilelang_kernels.py` (sha `61a384a0…`) | 0.1.10 | **16 failed** / 42 passed / 12 skipped |
| arm 3 | upstream-adopted (restored, sha `400b32f5…`) | **0.1.15** (pod-only pip install) | **32 failed** / 26 passed / 12 skipped |

**The kernel-provenance attribution is REFUTED as a sole cause**: the campaign
kernel set fails too (worse), and the merged tree's declared tilelang pin (0.1.15)
makes it worse still. What the evidence supports:

- **Nondeterminism / race-like behaviour**: failure sets shift between runs with
  identical binaries (control: 13F in attempt 2 vs 12F in attempt 3; different
  shapes; int-gpu1's full-suite set differs again). The `supports_compile` failures
  are eager-vs-AOT output divergences of the same op — consistent with a race.
- **TileLang emits the unsafe-sync warning for BOTH kernel sets**: `[ThreadSync]
  Hoisting sync from inside if to before if. Condition is not safe for in-if sync:
  tx < 32` — 4 occurrences in the control arm, 5 in the campaign arm (0.1.10),
  **284** in the 0.1.15 arm. The campaign kernels contain in-if synced reductions
  as well, so the upstream NaN-guard conditional is not the only trigger.
- **No evidence this suite was ever green on MI210**: no campaign-era gpu-test
  session ran `test_mhc_kernels.py` (searched `aragorn/gpu-test-sessions/done/`);
  the campaign's mhc validation was the fused-seam probe (`verify_mhc_fused.py`),
  and the campaign's own gate comment (`layers/mhc.py:28-31`, identical in the
  campaign base) acknowledges TileLang mHC "produces incorrect results on gfx942"
  while leaving gfx90a enabled.

**F1 status: unresolved but characterized — an honest open item, NOT closed as
"merge defect" or "not a merge defect".** Leading hypothesis (labeled as such): a
TileLang/HIP codegen race (unsafe thread-sync hoisting) in the mhc tilelang kernels
on gfx90a, sensitive to the toolchain version; the merge's adoption of upstream
kernels + the 0.1.15 pin changes the failure surface but is not the demonstrated
root cause. Caveat on arm 3: the pod-side `pip install tilelang==0.1.15` output was
captured only as its last 2 lines (pip notices), so collateral dependency changes
by pip are not fully excluded. The production-critical mhc paths on gfx90a (fused
Triton seam, aiter, ROCm fallbacks, warmup) are in the 245 + 5 PASSED tests; the
tilelang path is the fallback, and it is not correctness-validated on this platform.
<!-- /AB-RESULT -->

Environment note (pin facts, cited): the merged tree pins `tilelang==0.1.15`
(`requirements/rocm.txt:25`, taken from upstream `b624cae81f:requirements/rocm.txt:25`),
while the **campaign base pinned `tilelang==0.1.10`**
(`11903fab15:requirements/rocm.txt:25`) — the version the nightly base actually
ships. So the merge adopted upstream's kernel change AND its toolchain pin bump,
but the wheel-only image route (nightly + `--no-deps` wheel) still provides 0.1.10.
Arm 3 tests whether the upstream kernels are correct under the pin the merged tree
declares. This environment-vs-pin mismatch is a finding in its own right (F6),
separate from the kernel-race hypothesis.

### F2 — numa: campaign hardening + upstream tests unioned without reconciliation (3 failures)

- `test_parallel_config_numa_lists_imply_numa_bind[nodes]` (upstream test, absent
  from the campaign base): builds `ParallelConfig(numa_bind_nodes=[0,1])` with 1
  local rank; HEAD's **campaign per-rank list validator**
  (`vllm/config/parallel.py`, present in campaign base, absent upstream) refuses
  length ≠ local-rank count.
- `test_auto_numa_multi_node_topology_is_local` and
  `test_explicit_numa_nodes_bypass_auto_eligibility` (upstream tests): fabricate
  NUMA nodes [2,3] / [7] without mocking sysfs; HEAD keeps the **campaign**
  `_validate_requested_numa_nodes` (present in campaign base, absent upstream),
  which refuses nodes the machine (0,1) does not have.

The merge report (§5.2) records the union decision ("upstream base + 14 campaign
NUMA tests"); the module side kept campaign semantics. The tests and the module
now disagree — an integration decision, not a runtime defect of either side alone.

### F3 — branch_stats: module gained a branch, campaign test kept verbatim (1 failure)

`test_mhc_branch_stats.py::test_counts_every_branch_and_reports_once` expects 4
branches; HEAD's `branch_stats.py` has 5 — the merge **added `aiter_fused_seam`**
(report §5.2: "added aiter_fused_seam branch (campaign file)"; the dispatch records
it at `layers/mhc.py:521`), while the test file is byte-identical to the campaign
base. Stale test expectation.

### F4 — dsv41 AMD model: campaign `mhc_pre_delayed` consumer gone (1 failure + 2 environment)

- `test_mhc_fused_seam_return_contract_matches_consumer` (campaign test): reads
  `models/deepseek_v41/amd/model.py` for unpacked `.mhc_pre_delayed(...)` calls —
  campaign base has 5, **upstream has 0, HEAD has 0**. The merge took upstream's
  mega-MHC/akr/mono machinery (report §5.2); the campaign delayed-pre seam is no
  longer consumed by the dsv41 AMD model. Whether upstream's machinery supersedes
  it behaviourally is **not GPU-proven here** (DSv4.1 smoke skipped) — operator
  decision.
- `test_deepseek_v41_gfx942_seam_keeps_pre_delayed[no_post|packed_fn]` (2 failures):
  monkeypatch targets `aiter.ops.mhc.mhc_fused_post_pre_delayed`, which the
  **nightly's aiter does not have** (the campaign's newer aiter build does).
  Environment gap of the wheel-only route, same family as F5.

### F5 — orjson: new upstream runtime dependency missing from the wheel-only image (deployment gap)
`requirements/common.txt` gains `orjson>=3.11.6` with the merge (absent in the
campaign base, present upstream + HEAD). The nightly base does not ship it and the
wheel is installed `--no-deps`. Proven in-pod: `tests/utils.py` →
`vllm.entrypoints.cli.serve` → … → `api_utils` → `ModuleNotFoundError: orjson`
(int-gpu3 log), and `import orjson` fails in the image. **`vllm serve` (the
production entrypoint) cannot start in this image**; the offline `LLM()` path
(Gate 3) does not import it. Fix direction: install the merged tree's runtime
requirements in the image build (or use the mono-repo Containerfile route, which
does). Not patched in this session.

### F6 — tilelang pin mismatch: merged tree declares 0.1.15, wheel-only image ships 0.1.10

`requirements/rocm.txt:25` — campaign base `tilelang==0.1.10`, upstream and HEAD
`tilelang==0.1.15` (with matching `apache-tvm-ffi==0.1.12`). The nightly base ships
0.1.10 and the `--no-deps` wheel install does not upgrade it. Any test or runtime
path sensitive to the 0.1.10→0.1.15 codegen difference runs under an undeclared
toolchain in this image. Same family as F5: the wheel-only route must install the
merged tree's declared pins (or the mono-repo route must be used).

### mhc/numa passes worth recording

245 mhc tests pass on gfx90a, including the campaign fused-seam suites
(`test_mhc_post_rocm_aiter`, the ROCm fallback norm tests, tilelang post/hc-expand
families, JIT warmup), and the 5-test mhc prenorm-GEMM warmup suite is 5/5.
117 numa tests pass. The failures are the specific kernel/test provenance clashes
above, not a wholesale breakage.

## Infrastructure lessons (for the next session — do not re-chase)

1. **`bash -c` argument > 128 KiB → `exec /bin/bash: argument list too long`
   (E2BIG), exit 255, container dies before writing anything.** This — not the
   etcd-size policy — killed int-gpu1 attempt 1 (579 KB body) and int-gpu3
   attempt 1 (165 KB body); proven by the retained pod's container log
   (TTL=3600). Linux `MAX_ARG_STRLEN` = 128 KiB per argument. Fix: pre-stage
   payloads in the session results dir (the campaign's own pattern,
   dsv41-ipc-real) and keep the body small; sha256-prove the staged files.
2. The cluster's `etcd-object-size/cap-object-size` policy (512 KiB) DID fire
   warnings on the oversized pod objects (fail-open), a red herring for the
   deaths; `kubectl apply` also fails outright at ~256 KB via the
   last-applied-configuration annotation — use `kubectl create` or server-side
   apply for large manifests.
3. `ttl_seconds_after_finished=0` deletes the job+pod immediately on completion —
   set a TTL when a failure must stay observable.
4. Spawn-method engine scripts need the `if __name__ == "__main__":` guard
   (int-gpu2 attempt 2 died re-constructing `LLM()` in every spawned child).
5. The Qwen4 checkpoint's custom tokenizer needs `trust_remote_code=True`
   (int-gpu2 attempt 1).
6. **A kernel-source override A/B is vacuous unless the JIT cache is cold.**
   TileLang's disk cache (`$HOME/.tilelang/cache`, `TILELANG_CACHE_DIR`) served
   the control arm's compiled binaries to the override arm (zero compile lines in
   its log). Give each arm a fresh `TILELANG_CACHE_DIR` and require the compile
   lines as proof the override was actually built.

## Evidence index

All under `tools/rebase-prep/evidence/gpu-validation/` (this branch) unless noted:

- `build-conventions.md` — extracted build/push conventions (scout, file:line cited)
- `Dockerfile.merged`, `Dockerfile.table.merged`, `build-merged.sh`,
  `verify_merged_identity.py` — the labeled build harness
- `evidence-3c66771cd6/provenance-3c66771cd6.txt`, `build-3c66771cd6.log`,
  `build-table-3c66771cd6.log`, `push-3c66771cd6.txt`,
  `registry-digest-3c66771cd6.txt`, `image-3c66771cd6.txt`
- `make_sessions.py`, `make_int_gpu3.py`, `render_patch.py` — session generators
  (mini tests tree + conftest shim + payload staging + model-mount patch)
- `evidence-3c66771cd6/int-gpu1-attempt2-session.log` (6187 lines — gates 2+4 first pass)
- `evidence-3c66771cd6/int-gpu2-attempt1-session.log` (trust_remote_code failure)
- `evidence-3c66771cd6/int-gpu2-attempt3-session.log` (Qwen4 PASS, 205 lines)
- `evidence-3c66771cd6/int-gpu3-session.log` (attempt 1: dsv41/moe/hijack reruns + A/B control)
- `evidence-3c66771cd6/int-gpu3-attempt2-session.log` (A/B v2 — vacuous override, kept as evidence)
- `evidence-3c66771cd6/int-gpu3-attempt3-session.log` (3-arm cold-cache A/B, 9358 lines)
- `evidence-3c66771cd6/int-gpu4-session.log` (moe 2136 passed)
- node results: `aragorn:/srv/gpu-test-sessions/gpu-test-int-gpu{1,2,3,4}/`
- session specs archived in `aragorn/gpu-test-sessions/done/` (audit trail)

## Glossary

- **AITER**: AMD Instinct Tensor Engine Repository — AMD's kernel library for
  vLLM on ROCm (the nightly ships an older build than the campaign's mono-repo).
- **DRA**: Dynamic Resource Allocation — Kubernetes device allocation mechanism
  used by the gpu-test queue's GPU claims.
- **DSv4.1**: DeepSeek-V4.1-Flash-1017 checkpoint (smoke gate skipped by operator).
- **GDN**: Gated Delta Net — the linear-attention mechanism of Qwen4's 30
  linear-attention layers.
- **gfx90a**: the AMD CDNA2 GPU architecture of the MI210.
- **mHC**: multiplexed Hyper-Connection — the campaign's residual-stream mixing
  mechanism (hc_count=4 in Qwen4-35B).
- **MTP**: Multi-Token Prediction — speculative draft layers; absent from this
  Qwen4 checkpoint.
- **PLE**: Per-Layer Embedding — Qwen4's n-gram embedding table (CPU-resident here).
- **QSA**: Qwen Sparse Attention — the indexer-based sparse attention of Qwen4's
  10 full-attention layers.
- **TP**: Tensor Parallelism.
- **W4A8**: 4-bit weights / 8-bit activations MoE quantization seam (parallel
  branch, Option A).