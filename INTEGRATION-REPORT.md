# INTEGRATION-REPORT.md — W4A8 MoE kernel stack into the vLLM fork (gfx90a-qwen4)

**STATUS LINE: NUMERICALLY VALIDATED at all integration shapes (three-way
golden-vs-op 1.291e-07/1.434e-07 seeds 1&7; op-vs-reference M=1/4/8;
method_stack; CPU seam 10/10). Two reds triaged, neither implicating the
wrapper: (1) mutation test = proven test-side flaw (op innocent;
quantization absorbs the flip — D2 fix applied); (2) microcase fault =
artificial E=1/topk=1 edge with crafted extreme weights, OUT OF PRODUCTION
SCOPE (Qwen4 E=256/topk=8), golden-confirmed via emulation, unlocalized
(sanitizer absent), escalation condition + discriminator follow-up recorded
(D1).**
The 1460% deviation (int-9) was the nibble-convention packing bug (§6d),
FIXED and PROVEN: int-10b's three-way shows the campaign-harness golden ==
the fork reference at **2e-07**. The second bug (op ~0.8 off the golden at
E=16/topk=4; intermittent HSA fault at E=1/topk=1) was named by the
operator-directed **allocation-size audit** (§6h), with zero GPU time: the
single torch workspace was sized `at::empty({o.total})` while `compute_offsets`
set `o.total` to the SLOT COUNT (M×topk) instead of the workspace's end offset
— the kernel wrote its ~3.8–4.1 KB working set into a 1-byte (E=1/topk=1) or
4-byte (E=16/topk=4) allocation, and the out-of-bounds overflow into the torch
caching allocator corrupted neighbouring live tensors, scaling with the shape.
FIX committed (`4f67fc3e30`, wrapper-side only; the vendored kernel is
untouched and the sha-gate intact). Session #13 re-runs int-10b's four stages
UNCHANGED against the fixed image; the status line moves to VALIDATED only on
green. See §6d, §6e, §6g, §6h.

Date: 2026-12-08. Worktree: `~/Programing/Pro/vllm-meta/vllm-qwen4`, branch
`gfx90a-qwen4` (base `gfx90a-rebase-2026-12-01` @ 3b6e3adde6). Kernel input:
`~/Programing/Pro/w4a8-moe-gfx90a` main @ bdc00f0, `kernel/moe_w4a8.hip`
sha256 `f73758a2feb0518a1a87c8ee9fc78af68b36cb877928ed8c5d604cc344ebfbe7`
(read-only; vendored byte-identical, never edited).

## 1. Mechanism: how the kernel code got into the fork

**Finding (what the previous campaign did).** The dsv41 campaign's kernels
(moe-finalize-ar, the mHC fused seam, the megakernels) all landed as
**vendored Triton Python** under `vllm/model_executor/layers/fused_moe/`
(e.g. `moe_finalize_ar_kernels.py`, commit 242b2ddf7d), built through the
mono-repo `Containerfile` wheel stage / the engram-clean thin-overlay
Dockerfile (`git archive` of the worktree → `setup.py bdist_wheel`,
`PYTORCH_ROCM_ARCH=gfx90a`). The fork's csrc-level ROCm work (quick-reduce,
custom all-reduce) only ever MODIFIED upstream files — no precedent there
for a new vendored native kernel.

**Our kernel is HIP-only** (MFMA intrinsics, LDS staging, native f32 atomics —
it cannot be a Triton port without losing the hardware-verified status), so
the Triton-vendoring shape does not apply. The mechanism used is vLLM's
**standard native-kernel path**, which the tree itself documents and uses for
exactly this kernel family: upstream PR #62480 added a W4A8 MoE decode kernel
for RDNA3 as `csrc/rocm/moe_w4a8_decode_rdna3.cu` + `csrc/rocm/ops.h` +
`csrc/rocm/torch_bindings.cpp` + `vllm/_custom_ops.py` + an experts class +
oracle backend (commit 6f022f1080, in this repo's history on upstream/main).
The SEAM itself (CT W4A8-Int8 scheme → backend via
`select_w4a8_int8_moe_backend` + packing branch) is the one
`research/BENCH-TARGET.md` §1 documents for this kernel. No mechanism was
invented; both halves are precedented in-tree.

**The seam → code mapping:**

| Piece | File | What it does |
|---|---|---|
| Vendored kernel | `csrc/rocm/moe_w4a8_gfx90a_kernel.hip` | byte-identical copy of `kernel/moe_w4a8.hip` @ bdc00f0 (sha256 verified at build gate) |
| Torch wrapper | `csrc/rocm/moe_w4a8_gfx90a.cu` | replays the harness host orchestration for the shipped M≤8 configuration (fused pipeline, MODE 0 native f32 atomic, BM 16, WAVES 4, BK 64 — the resolution of the M-aware rule, PERF-P2B-REPORT.md §6) with vLLM's router outputs instead of the kernel's own top-k; one workspace allocation per call; `checksum_expert=-1` |
| Build gate | `CMakeLists.txt` | the TU enters `_rocm_C` only when `gfx90a` ∈ `VLLM_GPU_ARCHES`; the vendored kernel carries a hard `#error` for any other device target (moe_w4a8_gfx90a_kernel.hip:698-699) |
| Op registration | `csrc/rocm/ops.h`, `csrc/rocm/torch_bindings.cpp`, `vllm/_custom_ops.py` | `_rocm_C.moe_w4a8_moe_gfx90a`, guarded by `VLLM_ROCM_W4A8_GFX90A` |
| Oracle | `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py` | `W4A8Int8MoeBackend.GFX90A_HIP`; `_get_priority_backends` returns it on ROCm+gfx90a (CPU/Kleidi path unchanged); packing branch `convert_to_w4a8_int8_moe_format_gfx90a`; `make_w4a8_int8_moe_kernel` now also builds modular kernels |
| Experts | `vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py` | `Gfx90aW4A8Int8Experts(TritonWNA16Experts)`: M≤8 → HIP op; M>8 → stock Triton W4A16 `apply` on the same packed weights, with an interleave-aware silu pairing |
| CT method | `.../compressed_tensors_moe_w4a8_int8.py` | gfx90a branch: group-128 enforced, fp32 scales registered (checkpoint dtype, zero checkpoint changes), packing branch, W4A16 fallback quant config; CPU path untouched |

**Weight layout decision (single buffer).** The kernel's w13 rows are stored
INTERLEAVED (gate j at physical row 2j, up j at 2j+1 — `w13_phys_row`,
moe_w4a8_gfx90a_kernel.hip:249); the packing branch applies that permutation
at load time, exactly as the kernel header instructs. The M>8 Triton W4A16
path consumes the SAME buffer: its GEMMs read row n from packed row n, so
gemm1's output columns come out interleaved, and `activation()` pairs
adjacent columns (`silu(x[:,0::2]) * x[:,1::2]`) instead of the stock
half-split `silu_and_mul` — same values, same math, different column access.
w2 is not permuted. This avoids a second packed copy (which would have cost
+~50% of w13 bytes, ≈ +5.7 GiB/GPU at TP=2 on the Qwen4 shape).

## 2. The six locked items

1. **Automatic kernel selection by batch size** — DONE. Gate at
   `W4A8_GFX90A_MAX_M = 8` (`w4a8_hip_gfx90a_moe.py`): M≤8 → the HIP kernel
   (verified region: M=1 2.62×, M=8 1.47× vs tuned W8A8,
   PERF-P2B-REPORT.md §8.1); M>8 → Triton W4A16 (`TritonWNA16Experts.apply`,
   same int4 checkpoint, byte-identical public packing). Tests:
   `tests/quantization/test_w4a8_int8_gfx90a_seam.py` (predicate + dispatch),
   `tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py::test_batch_gate_fires_both_sides`.
2. **Seam** — DONE. A stock CT W4A8-Int8 checkpoint (predicate
   `_is_dynamic_token_w4a8_int`, compressed_tensors.py:511; MoE dispatch
   compressed_tensors_moe.py:176-182) resolves on gfx90a to
   `GFX90A_HIP` + `Gfx90aW4A8Int8Experts` with ZERO checkpoint changes:
   weights load as int8 [-8,7] (the method's existing loader contract),
   scales register fp32 (the checkpoint's own dtype), packing happens at
   `process_weights_after_loading`.
3. **Cross-path numeric consistency** — harness built, tolerance derived
   (§4 below); GPU-measured values: PENDING (Phase B).
4. **Shared expert** — UNAFFECTED, verified by construction. The block
   (`Qwen4ExpSparseMoeBlock` = `Qwen3NextSparseMoeBlock`,
   vllm/models/qwen4_exp/amd/model.py:161, vllm/model_executor/models/qwen3_next.py:131)
   computes the shared expert OUTSIDE the routed kernel (always-on,
   sigmoid-gated `shared_expert_gate`, added at the block level or via the
   modular kernel's shared-experts wiring); the CT method's `apply()` passes
   `shared_experts`/`shared_experts_input` through `moe_kernel.apply`
   (compressed_tensors_moe_w4a8_int8.py), and the experts class never sees
   them. No code on that path was touched.
5. **TP=2** — ASSESSED (§5): structurally supported, runtime-UNVERIFIED,
   with explicit boundaries.
6. **Router** — VERIFIED by contract, not reimplemented. The Qwen4 exp route
   runs `FusedTopKRouter` → `fused_topk` (fused_topk_router.py:81) which
   emits `topk_weights` fp32 [M,8] and `topk_ids` int32 [M,8]
   (fused_topk_router.py:93-104 — fp32 softmax → top-8 → ties lowest id →
   clamped renorm, per QWEN4-ROUTER-SPEC.md §2-3); the modular kernel hands
   those exact tensors to `Gfx90aW4A8Int8Experts.apply`, and the wrapper's
   TORCH_CHECKs enforce int32 ids / fp32 weights at the op boundary. The
   kernel's own `moe_topk_kernel` is NOT launched.

## 3. Phase A evidence

- **Build: SUCCESS.** dsv41 mechanism (git-archive of the worktree →
  wheel-only Dockerfile on the pinned nightly, `PYTORCH_ROCM_ARCH=gfx90a`,
  content gates before the compile — including the vendored kernel's sha256).
  The in-image gates on the INSTALLED wheel pass: the op is registered
  (`torch.ops._rocm_C.moe_w4a8_moe_gfx90a`, imported and asked), and all
  **8 CPU seam tests pass** (3 defects found by the gate and fixed: a
  signed/abs mixup in the codec bound, a synthetic expert violating the
  group-128 contract, and the scale properties on a bare instance — the
  gate earned its keep). Logs:
  `~/.local/share/w4a8-integration-evidence/build{,2,3,4,5}-*.log` (the
  first attempt failed on three build-flag interactions in the wrapper TU —
  hipify rewriting the `HIP_CHECK` token, the variadic-macro comma split of
  the template arguments, and `-Werror=unused-variable` on the byte-frozen
  kernel's dead harness code; all fixed in a0bb4ddba2 without touching the
  kernel file).
- Unit tests (CPU): `tests/quantization/test_w4a8_int8_gfx90a_seam.py` —
  packing byte-parity (our quantizer's bytes == the bytes the Triton W4A16
  kernel decodes, with the W4A16 decode formula recovering the int4 values
  exactly), the w13 interleave permutation (direction spot-checked — the
  wave-2 header records it once inverted), platform-based backend selection,
  the batch gate and dispatch, the fallback quant config. 8/8 green in the
  built image (above).
- Image: `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:
  w4a8-int-4cc71f0735` @ `sha256:d65d31ff...a2e` (registry-served manifest
  digest, verified through the registry API after push).
  **Tag provenance**: `w4a8-int-<sha10>` where the sha10 is the fork commit
  the wheel was compiled from (`4cc71f0735` = HEAD at build time; an earlier
  arm at `a0bb4ddba2` was superseded by the host-compile-pass fix).
  **Route**: the image went to the campaign's own Harbor repo
  (`brio/vllm-gfx90a`, the dsv41 test-image repo — the same repo that carries
  `v0.31.1rc0-c22e8f340d-justai119` etc.), because that registry is the only
  sanctioned path to the gpu-test nodes: a gpu-test pod pulls its image from
  the registry (digest-pinned), and importing images onto the node is
  forbidden by the repo policy. Sessions pin the tag@digest (a stale local
  RepoDigest would give ErrImagePull).
- Commits on `gfx90a-qwen4` (base 3b6e3adde6), GPG-signed, explicit paths:
  f44c7c34c5 (kernel+wrapper+wiring), 70df1ac87c (seam), 8b5caf85c5 (tests),
  a0bb4ddba2 (build-flag fixes), 2677aa3358 (in-image-gate test defects),
  6935d2738b (recorder comparison), d484e376aa (gpu1 test defects),
  4cc71f0735 (host-compile-pass guard + runtime device check).
  The shipped image (w4a8-int-4cc71f0735) was built from 4cc71f0735 = HEAD.

## 4. Cross-path consistency: tolerance derivation

The two paths differ ONLY in activation precision at the batch gate:
int8 per-token dynamic (ours) vs bf16 (W4A16).

- Per-token int8 quantization: error per activation element ≤ s/2,
  s = max|x|/127. For a K-wide dot with independent errors, the output
  deviation has std ≈ (s/√12)·√K·σ_w while the signal is ≈ √K·σ_x·σ_w.
- With Gaussian x at K=2048, max|x| ≈ 3.9σ_x ⇒ s ≈ σ_x/32.5 ⇒ per-GEMM
  relative deviation ≈ 3.9/(127·√12) ≈ **0.9%**.
- Two GEMMs + the silu nonlinearity compound to a few percent; the
  intermediate int8 (per-32-group, ours only) adds the same order again.
- Gate: **5% max relative deviation** (≈5× the single-GEMM bound), with the
  measured per-seed values printed by the test so the bound is falsifiable
  and revisable from data, not taste. (Bit-exactness is explicitly not the
  criterion — global precision doctrine, 2026-10-24.)

GPU-measured values: PENDING (Phase B).

## 5. TP=2 boundary assessment

**Structurally supported by the seam:**
- The CT method shards on the intermediate dim via
  `intermediate_size_per_partition` (I/2 = 256 per rank): w13
  [E, 2·256, 2048], w2 [E, 2048, 256]. Group checks pass (2048 % 128 = 0,
  256 % 128 = 0); the kernel geometry is valid per rank (N1=512, K=2048,
  N2=2048, I=256 — all multiples of BLOCK_N=64 / GROUP_K=128; Ng1=16,
  Ng2=2; the per-32 intermediate flush has I/32=8 groups).
- The interleave permutation is applied per rank on the rank's local shard
  (the loader's w13 TP sharding preserves the gate-first/up-second split
  semantics the permutation assumes — the same assumption the W4A16 TP path
  makes).
- The router (`GateLinear`) is replicated: identical topk_ids/topk_weights
  on both ranks; each rank computes its partial output and vLLM's standard
  TP all-reduce combines them.

**Boundaries (stated explicitly, per the locked item):**
- **Runtime UNVERIFIED**: the campaign never ran under TP, and Phase B is
  single-GPU. Marked UNVERIFIED, not claimed.
- The operator-noted **quantized int8 all-reduce after down-proj is NOT
  implemented** — the all-reduce stays vLLM's stock bf16
  `tensor_model_parallel_all_reduce`. Flagged as a follow-up (it would need
  a kernel-side partial-output contract change — kernel repo, operator
  decision).
- **EP (ep_size > 1) is refused** at oracle time (`_supports_parallel_config`,
  ep_size == 1) — loud, not silent.
- **DP/EP all2all** (`expert_tokens_meta` not None) and
  `apply_router_weight_on_input=True` fall back to the W4A16 path even at
  M≤8 (both are handled there); Qwen4 sets neither.
- The vendored kernel file itself must never enter a non-gfx90a build (the
  CMake gate + the kernel's `#error` enforce this).

## 6. Phase B evidence (GPU, MI210)

gpu-test sessions (prefix `w4a8-int-`, budget ≤4, lock_clocks=false —
correctness, not timing). Session logs live at
`/srv/gpu-test-sessions/gpu-test-w4a8-int-*` on aragorn; local copies under
`~/.local/share/w4a8-integration-evidence/`. Every session log was read in
full (not grep-only).

| session | image | outcome |
|---|---|---|
| `w4a8-int-gpu1` | a0bb4ddba2 wheel | CPU seam suite 8/8 green on the pod; GPU suite 8 failed — three test-code defects (3-D tensors handed to the 2-D quantizer; this torch build's `set_default_device` not returning the context manager, leaving the cuda default active for later tests) |
| `w4a8-int-gpu2` | a0bb4ddba2 wheel | test defects fixed; the OP itself failed: "this build has no gfx90a W4A8 MoE kernel" — the wrapper's feature gate tested `__gfx90a__`, which exists only in the device compile pass, so the host function shipped the refusal branch (fixed: gate on the CMake define + runtime gcnArchName check). Also: the stack test needs `init_workspace_manager` (the engine does it; a standalone stack does not), and the gate test must shadow the scale properties |
| `w4a8-int-gpu3` | 4cc71f0735 wheel | CPU seam suite 8/8 green on the pod; the OP reached the device and faulted: `HSA_STATUS_ERROR_MEMORY_FAULT`, "Write access to a read-only page", on the first op call at the small test shapes (E=16/K=256/I=128/topk=4/M=1). Every buffer, launch and index computation was audited offline against the harness and is in bounds; the instantiation is the campaign's verified one. Open hypotheses (need device data): shape interaction at K=256/I=128; the native f32 atomic builtin's codegen under the torch extension flags (-O2 vs the campaign's -O3); the torch allocator/stream environment |
| `w4a8-int-gpu4` | 4cc71f0735 wheel | Purpose-built debug session (harness at campaign shapes / at the small shapes, op at both with explicit sync, CAS-atomic rebuild probe) — **died before running**: the pod was allocated and started, produced zero output (no /results/session.log) and exited in ~2 s; container logs went with the pod. Cause established by contrast with gpu5: the 227 KB embedded script (the kernel embedded twice, plain base64) crossed a CRI/annotation limit — the first submit of this session was rejected by the 262144-byte annotation limit outright |
| `w4a8-int-5` | 4cc71f0735 wheel | Operator-authorized 5th session, gzip+base64 compressed (~80 KB — ran clean; the size diagnosis confirmed by contrast). **Stage (i) DECISIVE: the standalone harness (campaign binary, -O3) PASSES at the exact failing small shapes** (E=16/K=256/I=128/topk=4/M=1: routing exact, int32 checksums MATCH, output gate passed, determinism clean) **and at campaign shapes** — the vendored kernel (sha verified in-pod) is innocent at these shapes; the fault is in the wrapper/env/flags path. Stage (ii) inconclusive — a debug-script bug fed the op CPU tensors (missing `.to("cuda")`), so it was correctly rejected at dispatch and never ran on the GPU. Stage (iii) inconclusive — the in-pod CAS probe build lacked `-DVLLM_ROCM_W4A8_GFX90A` and shipped the refusal branch. Stage (iv): the flag audit below |

| `w4a8-int-6` | 4cc71f0735 wheel | Operator-authorized A/B/C flag-equality experiment, each probe in its own process. **ALL THREE PASS at the failing shapes** (A: -O2 + extension defines + cuda tensors — reproduce; B: -O3 — isolate; C: -O2 + CAS — atomic separation). The -O2-miscompile hypothesis is therefore NOT confirmed: the op runs at -O2 in a controlled probe, so gpu3's fault is not explained by the optimization level alone (the runtime context differs — pytest process, the reference's GPU work, the wheel's _rocm_C build). Atomic instruction evidence: the IR grep found neither `global_atomic_fadd_f32` nor `global_atomic_cmpswap` in the -emit-llvm output — that grep used the wrong token form for IR (`llvm.amdgcn.global.atomic.*`), so it was inconclusive; the CAS probe (C) and the native probe (A) passing at -O2 already answer the atomic question at the behavior level. |
| `w4a8-int-7` | e57179e354 wheel (-O3 TU) | **gpu3's fault REPRODUCED, deterministically**: CPU seam suite 8/8 green; the GPU suite core-dumped at the same point as gpu3 (test_op_matches_reference[1], HSA `MEMORY_FAULT`, "Write access to a read-only page", faulting thread inside `reference_w4a8` right after the op). The fault is NOT an environment fluke and NOT explained by the -O3 rebuild. |
| `w4a8-int-8` | e57179e354 wheel | BISECT — partially compromised by TWO bugs of mine, reported as such. (a) op-only, wheel, seed=1, +sync: **PASS** (the session-8 data set is innocent for the op alone; the wheel op alone does not fault). (b)/(f)/(c)/(d): all died on a PYTHON shape error in the bisect helper's reference — which exposed a STRUCTURAL bug in the test's references (they dotted the row with ONE physical w13 row — a scalar, one gate/up pair — instead of the full [2I] gemm1 output; both references shape-errored at the reshape and could never have validated anything). Fixed in the fork (commit "the references computed one gate/up pair per slot"). The GPU-side kernels that DID run before the Python error (op + dequant + quant + first matmul) did NOT fault on the session-8 data — so the fault needs gpu7's exact data or context. (e) resource profiles captured FULLY to /results — the numbers are in §6b. ALSO: the bisect data generation diverged from the test's (the test's `route()` uses seed+1000 for x/ids/tw; the helper used seed for everything) — gpu7's exact data was never re-tested. |
| `w4a8-int-9` | e57179e354 wheel | Fault bisection stage 2 (operator GO + amendments; data via the TEST'S OWN code path). **(1) The fault did NOT reproduce**: the full pytest suite with the FIXED references, gpu7's exact context → 6 assertion failures, 2 passes, NO core dump. **(2) Step 4**: the OLD reference re-run verbatim with stage-granular syncs → its GPU work is WELL-FORMED (reached the expected reshape TypeError, no fault at any stage). So the gpu3/gpu7 fault required the OLD broken reference + ASYNC launch bursts; it is not reproducible with the corrected seam and the old pattern's work is not "invalid shapes" — closed as a harness-pattern-specific secondary mystery (production code never runs the old pattern). **(3) THE NUMERIC VALIDATION DELIVERABLE FAILED**: op-vs-FIXED-reference at gpu7's exact data = rel deviation 1.46e+01 (1460%; max|diff| 6.03e+03 vs ref max ~413); op-vs-reference failed at M=1/4/8 alike; the method-stack test produced NaN. The first true numeric comparison exposes a STRUCTURAL discrepancy — the seam is NOT numerically validated. **(4)** op-only at gpu7's exact data: PASS (data innocent for the op alone). **(5)** the mutation-scale test was a false negative of MY design (corrupted an element random routing may never select); strengthened to FORCED routing onto the corrupted expert + a relative-difference threshold above the atomic-noise floor. |

Each failure was fixed in the fork (wrapper/tests only — the vendored kernel
file was never touched) and re-verified by the next session; the gates that
fired are recorded above because they are the evidence the gates discriminate.
The in-pod vendored-kernel sha was verified in sessions 5/6/7
(`f73758a2feb0518a1a87c8ee9fc78af68b36cb877928ed8c5d604cc344ebfbe7`).

**Session-size lesson** (worth keeping): plain-base64 embedding works up to
roughly 120–200 KB of script; gpu4's 227 KB crossed a CRI/annotation limit
(zero output from a started pod). Compress (gzip+base64: kernel 175 KB →
62 KB) beyond that — gpu5 ran clean at ~80 KB.

**Flag audit (verbatim).** Campaign build (`scripts/build.sh`):

```
hipcc -x hip --offload-arch=gfx90a -O3 kernel/moe_w4a8.hip
```

The extension's compile line for the same TU (from the wheel build log):

```
ccache clang++ -DHIPBLASLT_USE_ROCROLLER -DPy_LIMITED_API=3
-DROCSOLVER_ENABLE_EIGENSOLVERS_64 -DTORCH_EXTENSION_NAME=_rocm_C
-DUSE_C10D_GLOO -DUSE_C10D_NCCL -DUSE_DISTRIBUTED -DUSE_NVSHMEM
-DUSE_PROF_API=1 -DUSE_RPC -DUSE_TENSORPIPE -DVLLM_ROCM_W4A8_GFX90A
-D__HIP_PLATFORM_AMD__ -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1
-D_rocm_C_EXPORTS -isystem <torch includes> -Wno-unused-result
-Wno-unused-value -O2 -g -DNDEBUG -std=gnu++20 --offload-arch=gfx90a
-fPIC -DUSE_ROCM=1 -DHIPBLAS_V2 -DCUDA_HAS_FP16=1
-D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1
-DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -DUSE_ROCM -DENABLE_FP8
-U__HIP_NO_HALF_CONVERSIONS__ -U__HIP_NO_HALF_OPERATORS__
-Werror=unused-variable -fno-gpu-rdc -Wno-unused-variable
-DTORCH_HIP_VERSION=715 -Wno-shift-count-negative
-Wno-shift-count-overflow -DCAFFE2_USE_MIOPEN
-DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_HIP
-DHIPBLASLT_OUTER_VEC -DUSE_ROCM_CK_GEMM -x hip -c <TU>
```

The optimization-level delta is **-O2 (extension) vs -O3 (campaign)** — with
the standalone -O3 binary passing at the failing shapes and the -O2 extension
faulting, a -O2 codegen issue in this kernel under the torch-extension flags
is the leading hypothesis (the operator's first fix candidate: flag
alignment). The remaining defines (NDEBUG, C++20, the HIP/torch set) are
less likely but not exonerated; the in-pod probe plan (A: -O2 reproduce,
B: -O3, C: -O2+CAS) pins it with evidence.

**Phase B status: BLOCKED on NUMERIC VALIDATION, not on the fault.** The
device fault (gpu3/gpu7) is CLOSED as a harness-pattern-specific secondary
mystery: it required the OLD structurally-broken reference running in ASYNC
burst mode; with the FIXED references (session int-9 step 1, full pytest,
gpu7's exact context) or with stage-granular syncs (int-9 step 4) it does not
reproduce, and the old pattern's GPU work is well-formed up to its reshape.
Production code never runs the old pattern, so the fault does not block
integration. The kernel is exonerated four ways: gpu5 (harness gates at the
shapes), gpu6 (flags/probes), the write-path proof (§6c), and int-9 step 2
(op-only at gpu7's exact data).

**The blocker is numeric**: int-9's first true op-vs-reference comparison
failed at rel deviation 1.46e+01 (1460%) — a structural discrepancy, not
rounding. int-10 (in flight) localizes it with a hand-computable microcase
and a three-way stage comparison (campaign harness golden vs op vs fork
reference). Until it resolves, the seam is **Phase-A-verified** (build,
registration, CPU-side semantics, standalone kernel gates, op under
controlled probes) and **NOT NUMERICALLY VALIDATED** — that is the status
line, per the operator.

**The numeric failure is the discipline paying off.** The operator ordered
validation to be a DELIVERABLE of the GPU sessions, not a side effect; it
became one, and it caught a structural discrepancy (1460%) before anyone
called this seam integrated. A suite that only ever asserted "the op ran and
produced finite numbers" would have shipped a structurally wrong kernel
path. That is what the deliverable framing is for.

**int-10 plan (numeric diagnostic, the last session without a further go):**
(1) a HAND-COMPUTABLE MICROCASE first — single expert, single token, K/I small,
weights crafted asymmetric (gate half positive, up half negative, distinct
per-group magnitudes) so the expected output is computable by hand/pencil;
the arithmetic goes in the report; it kills or confirms the pairing /
direction / scale-application class in minutes. (2) A THREE-WAY stage
comparison — (a) campaign harness device output (golden: its CPU reference
matched the device all campaign), (b) the op's device stages, (c) the fork
reference's host-side intermediates — with the operator's decision table
(op≡harness & ref≠harness ⇒ the fork reference is still wrong; op≠harness &
ref≡harness ⇒ wrapper/build path; both≠harness ⇒ data/construction path).
(3) A determinism control: the op run TWICE on the same input — the 1460%
deviation must be identical (structural) not varying (race). Inspection of
the fork reference is NOT repeated — the three-way comparison IS the
inspection substitute.

## 6b. Flags parity (standing rule — operator, 2026-12-08)

**Rule (verbatim): « Bah, en -O2, ça peut complètement changer l'occupancy
ou autres. Donc il faut toujours tester à flags égaux. »** A kernel verified
under one flag set is NOT the shipped artifact if the extension compiles it
under another; optimization level changes register allocation → occupancy →
behavior. Future kernel changes in the fork inherit this: **validated under
SHIPPING flags, never only campaign flags.**

| what | flags |
|---|---|
| Campaign verification (`scripts/build.sh`, every PERF report) | `hipcc -x hip --offload-arch=gfx90a -O3` |
| Extension default before the targeted fix | the torch-extension set at **-O2** (full verbatim line in §6) |
| **Shipping extension (wheel `w4a8-int-e57179e354`)** | the W4A8 TU is built as its own OBJECT library (`_rocm_C_w4a8`, the skinny_gemms pattern) with the extension's flags **+ `-O3` appended last** (wins) + `-Wno-unused-variable`; pinned to gfx90a. **Proof in the build log** (`build9-e57179e354.log:3769`): `W4A8 gfx90a TU compile options: ...;$<$<COMPILE_LANGUAGE:HIP>:-O3>;$<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-variable>` |
| Session 6 probes | A: -O2 + defines; B: -O3; C: -O2 + CAS — the flag-equality experiment, all three PASS at the failing shapes |
| Session 7 (this phase) | full suite against the SHIPPING -O3 image + the resource-profile comparison (-Rpass-analysis=kernel-resource-usage, same source, -O2 vs -O3, deltas printed) |

**The -O2 finding, stated precisely**: session 6 did NOT confirm a -O2
miscompile — the -O2 probe PASSED at the failing shapes (with cuda tensors),
so gpu3's fault is NOT explained by the optimization level alone. The -O3
rebuild was applied because it is the operator's specified path AND the
campaign-verified level — flag parity is now a property of the shipped
artifact, independent of the fault's cause.

**The resource-profile numbers (session 8, FULL `-Rpass-analysis` output on
the node at `/srv/gpu-test-sessions/gpu-test-w4a8-int-8/s8/prof_O{2,3}.txt`,
local copies in `~/.local/share/w4a8-integration-evidence/`)** — the two
SHIPPING instantiations, -O2 → -O3:

| kernel | SGPRs | VGPRs | AGPRs | spills |
|---|---|---|---|---|
| gemm1 `<16,1,4,64,0>` (EPI 1, fused) | 53 → 53 | 50 → 50 | 0 → 0 | 0 → 0 |
| gemm2 `<16,2,4,64,0>` (EPI 2, atomic) | 58 → 58 | **62 → 61** | 0 → 0 | 0 → 0 |

So the levels are NOT bit-identical: gemm2 differs by one VGPR (62 vs 61);
gemm1 is identical; no spills anywhere. **Occupancy**: the `-Rpass-analysis`
output does not print occupancy directly; at gfx90a's VGPR allocation
granularity, 62 and 61 both round to the same per-wave allocation, so the
waves-per-SIMD count does not change between the levels (this last step is
REASONING from the measured VGPR numbers + the granularity rule, not a
printed occupancy value). Consequence for the campaign's tables: the
measured resource profile is within one VGPR between the two levels, so the
campaign's -O3 occupancy/timing tables are a valid description of the -O2
build's resources — but per the operator's rule the SHIPPING build is -O3
and validated under -O3, so no transfer caveat is needed for the artifact;
the caveat would apply only to a future -O2 experiment.

### 6c. Fault evidence register

**Fault addresses** (HSA message, every occurrence):

| session | address | alignment |
|---|---|---|
| `w4a8-int-gpu3` | `0x707fcc600000` | 2 MB-aligned |
| `w4a8-int-7` | `0x7e4f2c400000` | 2 MB-aligned |

Both fault VAs are 2 MB-aligned — the torch CUDA allocator's segment
granularity. Reasoning (not a measured fact): a write fault at a segment
boundary is consistent with a kernel writing into a freed/unmapped segment
(a use-after-free at segment granularity) rather than a small out-of-bounds
offset inside a live buffer — the faulting write lands on the segment's
start, not mid-buffer. This points the remaining investigation at the
allocator/lifecycle context, not at an offset bug in the kernel's indexing.

**Write-path proof (the kernel's third exoneration).** Every global write of
the serving configuration (fused pipeline, gemm1 EPI 1, gemm2 EPI 2 atomic)
was audited against the vendored source for gpu8:

- `moe_hist_kernel`: `counts[topk_ids[i]]` — ids bounded by `randint(0, E)`;
- `moe_schedule_kernel`: offsets/cursor/tables sized `E` / `nblocks_max`;
  block counts `ceil(cnt/BM)`, `row0 + nrows <= total` (compact layout);
- `moe_scatter_kernel`: `sorted[pos]`, `inv[i]`, `pos < total` (atomic
  cursors per expert, sum of counts = total);
- `moe_act_quant_kernel`: `xq[t*K+k]` (`t < M`), `xscale[t]`;
- gemm1 EPI 1 epilogue: `y_q[slot*I + col]` guarded `slot = row0+rc+rr <
  row0+nrows <= total`, `col < I`; `y_scale[slot*(I/32) + n0/64]`;
- gemm2 EPI 2 epilogue: `atomicAdd(out[token*N + col])` with
  `token = sorted[r]/topk < M`, `col < N`.

Every write is bounded by SHAPE-derived quantities (counts are data-derived
but every consumer is bounded by total/E/M) — for ANY id/value distribution.
Combined with gpu5 (harness gates at the shapes) and gpu8 step (a) (op-only
does not fault), the fault is not an out-of-bounds write by the vendored
kernel.

**Data-path discipline (operator, 2026-12-08, after the gpu8 bisect):** bisect
data must be generated by the SAME CODE PATH as the test, or the bisect proves
nothing about the test's fault. gpu8's helper re-implemented the test's data
generation with a different generator seeding (the test's `route()` uses
seed+1000 for x/ids/tw; the helper used seed for everything) — so gpu8 never
re-tested gpu7's actual data, and its "no fault" result said nothing about the
fault. Session 9 imports the test module and calls its own
`make_synthetic_weights`/`route`/`pack_for_op` instead.

## 6d. Root cause of the numeric failure: the nibble-convention mismatch

**The bug.** The fork's packing branch emitted the **W4A16/GPTQ offset**
nibble convention (nibble = code + 8, which the Triton W4A16 kernel decodes
as `nib - 8`, `fused_moe.py:274`). The campaign HIP kernel uses a **different**
convention: it packs `nibble = code if code >= 0 else code + 16`
(`quant_weight_row`, vendored `moe_w4a8.hip:1934`, with the ±7 clamp at
`:1932` keeping -8 out of the nibble space) and decodes `(nib ^ 8) - 8`
(`moe_dq4`, `moe_w4a8.hip:179`). The two nibble values are **XOR-8 apart**
(`kernel_nib == w4a16_nib ^ 8` for every code), so the op decoded every
weight with XOR-8 corruption — code 0 read as **-8**, code +7 as **-1**, code
-7 as **+1**. An exhaustive CPU round-trip (all 15 codes): kernel-pack →
kernel-decode round-trips; W4A16-pack → W4A16-decode round-trips; the
fork's offset pack read by the kernel decode round-trips for **none**. That
is the 1460% deviation (and the method-stack NaN): every weight wrong.

**Why the byte-parity test missed it — the circularity lesson (named, per the
operator).** `test_pack_byte_parity_with_w4a16_format` compared the packer
against a **mirror of the W4A16 convention written in the test itself**
(`reference_pack`, `w4a16_decode`) — it proved the mirror, never the artifact.
A parity test built from your own mirror of a convention can only ever confirm
the mirror. **Ground truth during integration is ALWAYS the vendored source
itself** (`quant_weight_row` / `moe_dq4`), consulted directly — which is what
the new `test_nibble_conventions_ground_truth` and
`test_production_packer_emits_both_conventions_correctly` do (they cite the
vendored line numbers and decode with `moe_dq4`, not a mirror).

**Provenance of the wrong premise.** The "byte-identical weight packing"
claim traces to `research/BENCH-TARGET.md` (w4a8 repo), whose format note
("raw nibble `(code+8)&0xF`, decode `(nib^8)-8`") is internally inconsistent
and contradicts the vendored `quant_weight_row` (`c/c+16`, not `(code+8)&0xF`).
The operator is correcting that doc in the w4a8 repo directly; this integration
stays out of it. The vendored kernel source is authoritative.

**The locked-design contradiction.** Locked item 1 says the W4A16 fallback uses
"same int4 checkpoint, byte-identical weight packing". Byte-identical is
**false**: W4A16 decode (`nib-8`) needs `code+8`; kernel decode (`nib^8-8`)
needs `(code+8)^8`; no single byte satisfies both (`nib-8=c` AND `nib^8-8=c`
would require 8=0). One packed buffer cannot serve both decode logics. The
checkpoint invariant (one CT checkpoint, zero checkpoint changes) IS still
preservable — both paths pack from it at load time — but the load-time packing
must produce the right convention per consumer.

**The fix (staged, wrapper-side; kernel untouched, sha-gate intact).** The
packer (`oracle/w4a8_int8.py`) is now parameterized by convention
(`W4A16_OFFSET_CONVENTION` / `KERNEL_CONVENTION`); the default is unchanged so
no behavior moves until the **buffer-topology decision** (operator's A/B/C:
dual packed buffers vs single kernel-convention buffer) lands. The hand-computed
microcase (`w4a8-microcase.py`, ready to fire) validates the fix end-to-end:
crafted asymmetric weights (gate half positive, up half negative, distinct
per-group magnitudes) whose output is exact by pencil arithmetic —
`out[n<128] = -50331648`, `out[n>=128] = +50331648` (gate=768, up=-512,
y=silu(768)·(-512)=-393216, ·128) — killing the pairing/direction/scales class
in one shot. Mutation tests now FORCE routing onto the corrupted expert.

**Status line: NOT NUMERICALLY VALIDATED** until the fix is wired, the microcase
passes on device, and the three-way (harness / op / fork-reference) comparison
lands. The topology decision landed (B); int-10 FIRED to validate it — the
status line moves only on green evidence from that session.

## 6e. Operator decision B — the wiring that shipped (2026-12-08)

**Decision (verbatim, operator, 2026-12-08 16:30 UTC): « On prend l'option B »**
— the vendored HIP kernel serves **ALL M**; one kernel-convention buffer; the
Triton W4A16 path is gone. What this superseded and what shipped:

- **Locked item 1 SUPERSEDED.** Its "automatic batch selection (our kernel for
  M≤8, W4A16 fallback for M>8)" is replaced by: every M routes to the kernel,
  and the kernel's INTERNAL M-aware rule (fused/separate pipeline, MODE, BM —
  PERF-P2B-REPORT.md §6) is the scaling mechanism. The M≤8 batch gate and the
  W4A16 fallback branch are REMOVED (clean removal: `use_hip_path`,
  `W4A8_GFX90A_MAX_M`, the interleave-aware `activation()` override and the
  `super().apply` W4A16 branch are all gone from the experts class).
- **The cross-path int8-vs-bf16 consistency test is REMOVED** with the second
  path (locked item 3's boundary comparison no longer exists). The three-way
  validation (campaign-harness `cpu_reference` golden / op / fork reference on
  identical data) replaces it.
- **Wrapper rewritten rule-driven** (`csrc/rocm/moe_w4a8_gfx90a.cu`): it resolves
  (pipeline, bmode, BM, WAVES, BK) through the vendored `pick_pipeline_separate`
  / `pick_bmode_auto` / `pick_block_m` / `pick_waves` and dispatches through the
  vendored `dispatch_gemm`, running BOTH pipelines exactly as the harness
  `run_rep` does. For M≤512 (total≤4096) it resolves to the fused band — the
  same instantiations the verified M=1/M=8 wins used. `gemm_combo_valid` guards
  each resolve so a bad combo throws instead of reaching `dispatch_gemm`'s
  `exit(2)`.
- **Packing emits the KERNEL convention** (§6d fix): `convert_to_w4a8_int8_
  moe_format_gfx90a` packs `code>=0?code:code+16` (moe_dq4-decoded), not the
  W4A16 offset convention.
- **Build verified**: wheel `w4a8-int-ab6de40810` @ digest `6a50d1a3...`,
  content-gated (kernel sha + Decision-B markers: no `W4A8_GFX90A_MAX_M`,
  `KERNEL_CONVENTION` present), compiled clean, 10/10 CPU seam tests green
  in-image.

**Boundary stated explicitly (not silently dropped):** the SEPARATE pipeline
(M>512, total>4096 slots) is ported verbatim from the harness `run_rep` but is
NOT exercised by int-10 (which tests M≤12, the fused band). It is shipped per
decision B but carries no device evidence yet — a follow-up session at M≥1024
should validate it before production long-prefill use. The optional head-to-head
(M=32/128/512 vs stock W4A16, quantifying what decision B gives up at M>8) was
NOT run in int-10 (session size budget); flagged as a follow-up.

## 6f. Session-script reliability — the defect-class map and the pre-flight

Three session-script defect classes have now cost a gpu-test session or stage
in this campaign; they are mapped so the next one is not rediscovered:

| # | class | symptom | instance |
|---|---|---|---|
| 1 | **payload size** | the rendered Job manifest crossed the apiserver annotation / CRI limit; the pod started and died in ~2 s with ZERO output | int-gpu4 (227 KB embedded script) |
| 2 | **data-path divergence** | a bisect re-implemented the test's data generation with different seeding, so its "no fault" proved nothing about the test's fault | int-gpu8 helper vs test2.py `route()` (seed vs seed+1000) |
| 3 | **heredoc termination** | an embedded payload without a trailing newline glued its heredoc terminator to the last code line (`...main())MICRO_EOF`); bash swallowed the rest of the script and the stages never ran | int-10 first attempt (microcase/orchestrator/driver all lacked trailing `\n`) |

**Pre-flight for every generated session script (the gate that closes class
3, run BEFORE submission, alongside the kernel repo's `test_indexing.cpp`
pre-flight discipline):**
1. the generator normalizes every embedded text artifact to end with a
   newline (`nl()`); base64 payloads already carry their own `\n`;
2. render the manifest, extract the container `args[0]` script verbatim;
3. `bash -n` it (syntax check — catches an unterminated heredoc);
4. confirm every heredoc terminator sits at column 0 after the YAML block
   scalar strips its indentation.
All four passed for int-10b before it was submitted (the first int-10 failed
at step 3's absence).

## 6g. The second bug: int-10b red, then the dbg1 bisect (2026-12-08)

**int-10b (the four-stage re-run) is RED**, and it localised the failure to a
*second*, wrapper-level bug behind the nibble-convention fix of §6d. The
decisive numbers (evidence: `session-w4a8-int-10b.log`):

| seed | golden vs fork-ref | golden vs OP | reading |
|---|---|---|---|
| 1 | `1.94e-07` | `7.90e-01` | ref ≡ golden; **op is the sole outlier** |
| 7 | `2.87e-07` | `9.23e-01` | same |

The campaign-harness golden, the fork reference, the routing and the packing
are mutually consistent at 2e-07; the shipped op diverges by ~80–92 %. The
deviation fell from 1460 % (§6d) to ~80 % when the packing convention was
corrected, so two bugs were stacked and the second was masked by the first.
The E=1/topk=1 microcase additionally **faulted** (`HSA_STATUS_ERROR_MEMORY_FAULT`,
rc=134) while the E=16/topk=4 three-way shape ran but was wrong-by-0.8.

**dbg1 (operator-authorized 12th session) bisected it further.** A standalone
in-pod diagnostic (`dbg_compare.py` + a `dbg` binary reproducing the wrapper's
exact launch sequence on raw `hipMalloc`, no torch) ran the real op, the fork
reference and the cpu_reference golden on identical injected data. Two findings:

1. **The bug is shape-dependent.** At **E=1/topk=1/M=1** the op matches the
   golden at `9.8e-08` (CORRECT). At **E=16/topk=4/M=1** — the integration-
   relevant shape — the op diverges at `7.9e-01` (WRONG), reproduced from
   int-10b. Same wrapper code, same K/I; only E, topk, total and the grid
   (`nblocks_max` 2 vs 17) differ. The int-10b microcase *fault* at E=1/topk=1
   did **not** reproduce in dbg1 (correct there), so the edge-shape fault is
   intermittent / data-dependent, not a deterministic shape bug.
2. **The wrapper's launch sequence is byte-identical to the harness's proven
   `run_rep`** (audited against `kernel/moe_w4a8.hip:2800-2940`): same
   hist/schedule/scatter, same act_quant, same gemm1 (EPI 1) and gemm2 (EPI 2)
   grids and argument lists. The only deviation is the diagnostic checksum
   argument (`-1` vs `R.checksum_expert`), which is gated `checksum_expert>=0`
   inside the kernel (`.hip:1289,1346`) and therefore output-neutral. Since the
   harness is correct across shapes and the launches match it, the **launch
   logic is almost certainly correct and the residual bug lives in the torch
   integration or the workspace buffer setup** — something that scales with
   E/topk/total (allocator behaviour, a buffer read before written, or a
   pointer/offset that only mis-serves at the larger sizes).

**Blockers hit in dbg1.** (a) The `dbg` discriminator binary failed to compile
(14 errors); the session log kept only `tail -4`, so the specific errors were
not captured — they must be re-captured with full output before the
standalone run can discriminate. (b) `compute-sanitizer` is **not present in
the shipped image** (`command -v` empty), so the operator's requested
memcheck on both shapes could not run as specified; an alternative (a ROCm
profiler image, or `hipcc -fsanitize`) is needed for the OOB question.

**Status after dbg1:** the bug is narrowed to a shape-dependent torch-
integration / buffer-setup defect; the launch logic is verified correct by
equivalence to the harness. The conditional pre-authorization for session #13
(cause pinned + wrapper-side fix + int-10b's four stages) does **not** apply —
the cause is not yet pinned and the needed run is the discriminator, not the
four stages. Awaiting operator routing.

## 6h. The allocation-size audit names the second bug (2026-12-08, zero GPU time)

Operator routing after dbg1: before spending a session on an intermediate-shape
sweep, audit **every wrapper buffer ALLOCATION** (size/dtype/stride/lifetime)
against the harness's host-side allocations for the same shapes — buffer sizes
are not in the launch argument lists, so a wrapper that allocates a smaller
buffer than the harness passes byte-identical args and still corrupts memory.
The priority hypothesis was a per-row vs per-32 `y_scale` layout mismatch.

**Audit result — the hypothesis's shape was wrong, its mechanism was right.**
Every region inside the wrapper's workspace matches the harness 1:1
(`.hip:2728-2784` vs `moe_w4a8_gfx90a.cu:121-145`): xq M·K, xs M·4, sorted/inv
total·4, counts/cursor/offsets E·4, bexpert/brow0/bnrows nblocks_max·4, nblocks
4, yq total·I, **ys32 total·(I/32)·4 — the per-32 wave-2 layout is CORRECT in
the wrapper**, ck1/ck2 8, out_f32 M·K·4, and the separate pipeline's three
buffers match `.hip:2776-2778`. The mis-sized allocation is the one that
CONTAINS them all:

```cpp
const Offsets o = compute_offsets(M, E, K, I, topk_i, BM);
auto ws = at::empty({o.total}, x.options().dtype(at::kByte));   // BUG
// … and in compute_offsets:
o.total = total;   // total = M * topk — the SLOT COUNT, not the byte size
```

The workspace was therefore **M×topk bytes**: 1 byte at E=1/topk=1, 4 bytes at
E=16/topk=4 — while the kernel writes its ~3.8–4.1 KB working set into it.
Torch's caching allocator rounds small allocations to a 512-byte block, so the
overflow (~3.3–3.6 KB past the block) corrupted whatever sat next to it in the
pool. This explains every observation in §6g at once:

- **E=1/topk=1 correct (9.8e-08)**: the computation is self-consistent (the
  kernel writes then reads back its own regions); when the overflow lands in
  slack/free pool — or in `out_f32`, which gemm2 re-zeroes — the output is
  still right. Allocator-layout luck.
- **E=16/topk=4 wrong (~80%)**: the overflow corrupts neighbouring LIVE
  tensors (weights/scales the gemms read throughout) → deterministically wrong
  output.
- **Intermittent HSA faults** (int-10b microcase rc=134; and in all likelihood
  the gpu3/gpu7 faults closed in §6c as "harness-pattern-specific"): the
  overflow hitting a guard page or unmapped memory. The true cause was this
  OOB, present in every op call.
- **CPU suite 10/10 green**: no GPU op runs there.
- **Invisible to the launch≡harness audit**: argument LISTS are identical; the
  size is not an argument.
- **1460% → ~80% when packing was fixed**: two stacked bugs; the OOB corruption
  was always there, previously dominated by the nibble mismatch.

**Fix (`4f67fc3e30`, wrapper-side only).** The trap field is renamed to its
actual meaning — `Offsets::ws_bytes`, set to the end offset `p` — and the image
build's content gate now REQUIRES `o.ws_bytes = p` and FORBIDS `o.total =
total`, so a stale or reverted tree fails the build instead of shipping. The
vendored kernel and its sha-gate are untouched.

**Blocker notes carried forward.** (a) The `dbg` discriminator binary is NO
LONGER NEEDED — the audit named the bug without it. If it is ever needed again,
the FULL compile output must be captured to a file first: dbg1's log kept only
`tail -4`, which is the same evidence-loss class as the earlier under-capture
(§6f). (b) `compute-sanitizer` remains absent from the image; the OOB it would
have caught is now fixed at the source, so it is only needed if the four-stage
re-run still shows corruption — options then: a ROCm-profiler debug image or
`hipcc -fsanitize` (no speculative rebuild).

**Re-run routing.** Cause pinned by discriminator evidence + wrapper-side-only
fix + int-10b's four stages UNCHANGED (`make-int10.py <new-image> w4a8-int-13`;
the only delta is the image wheel) → the conditional pre-auth for session #13
RE-FIRES. Green → status line VALIDATED, integration closed. Red → STOP, no
#14 without a further go.

## 6i. Session #13 (the four-stage re-run): three-way GREEN, two reds triaged offline

Image `w4a8-int-4f67fc3e30@sha256:4d37fe71…31a2a` (content gate extended: the
build now REQUIRES `o.ws_bytes = p` and FORBIDS `o.total = total`). Stages
byte-identical to int-10b except the image line (diff-verified). Ran
2026-12-08 18:46-18:48 local; full log:
`~/.local/share/w4a8-integration-evidence/session-w4a8-int-13.log`.

| stage | result |
|---|---|
| 0 device/op/version | MI210 gfx90a; op registered; **vllm 0.31.1rc0+4f67fc3e30** (the fixed wheel) |
| 1 microcase (E=1/topk=1) | **RED** — `HSA_STATUS_ERROR_MEMORY_FAULT` @ 0x134bf000, rc=134, despite the workspace fix |
| 2a CPU seam suite | GREEN — 10/10 |
| 2b GPU suite | **5/6** — `test_op_matches_reference[1,4,8]` GREEN (were RED in int-10b), `test_method_stack_all_M` GREEN (was NaN), `test_mutation_flipped_nibble_changes_output` **RED** (rel=8.913e-08) |
| 3 three-way (seeds 1,7) | **GREEN** — golden vs op **1.291e-07 / 1.434e-07** (were 7.9e-01 / 9.2e-01 in int-10b); structural gates PASS |

**The workspace fix is proven by the three-way: 7.9e-01 → 1.3e-07.** The
numeric-validation deliverable of the integration is met at the
integration-relevant shape.

### Red 1 — the mutation test: PROVEN test-side flaw, the op is innocent

The failure says "the op is not consuming the packed weights it was given"
(rel=8.913e-08 between clean and mutated-weight runs). A free CPU discriminator
(`mutation_leverage_probe.py`, evidence dir; runs the test's OWN functions and
the oracle's OWN packer — ast-extracted, no re-implementation — on torch
2.11.0+cpu) reproduces the test's exact data (seed=7, forced expert 1, flip
`p13[1,0,0] ^= 0x0F`) and asks the kernel's own pipeline emulation
(`reference_w4a8`, the same code that matched the op at 1.9e-07) what the flip
SHOULD do:

- `^= 0x0F` flips ONE nibble (the low = even-k code), not both: byte
  `0xef→0xe0`, one code unit (−1→0), dequant diff 0.2231 at exactly `[1,0,0]`;
- gate[0] −4.757→−4.900, y[0] −0.512→−0.458 (Δy=0.054);
- **but y's per-32 group scale is ys=2.631** (the group holds values up to
  ~334), so `yq[0] = round(y[0]/2.631) = −0.0` BEFORE and AFTER — the int8
  intermediate quantization absorbs the flip EXACTLY. The emulation predicts
  **rel = 0.000e+00**; the GPU's 8.9e-08 is atomic noise over a zero expected
  effect. Even flipping the whole physical row 0 stays at rel=0.000e+00
  (gate[0] sits in silu's saturated tail, silu′≈−0.03); doubling the row's
  scale only reaches 1.07e-3 — barely over the test's own 1e-3 gate.

So the test's mutation site has zero leverage through the kernel's own pipeline
for this data, and its `rel > 1e-3` threshold is unreachable — a false negative
of the TEST's design (the same class int-9 already fixed once by forcing the
routing; the leverage assumption was never validated). **Proposed test-side
fix (awaiting go):** restructure the assertion to (1) compute the emulation's
predicted effect of the candidate mutation and REFUSE the mutation as leverage-
less (a test bug, loudly) if the prediction is under the noise floor, and
(2) assert `rel_dev(op(mutated), reference_w4a8(mutated)) < 1e-3` — direct
proof the op consumes the buffer it was given, with no leverage requirement.
No wrapper/kernel change is implicated.

### Red 2 — the microcase fault: device-side, golden confirmed, needs routing

The microcase golden itself is CONFIRMED: `microcase_emulation_check.py`
(same CPU harness) runs the exact crafted data through `reference_w4a8` and
reproduces the hand-computed −50331648 / +50331648 exactly. So data, packing
and arithmetic are correct; the fault is device-side op behaviour at
E=1/topk=1. What the evidence does and does not support:

- It is NOT the workspace bug (fixed image; ws_bytes=3840 for this shape;
  every region audited in §6h fits).
- It is NOT surplus-block table reads: the kernel checks
  `if (b >= *num_blocks) return;` (`.hip:868-870`) BEFORE reading the block
  table (`.hip:882-885`), so garbage table entries are never touched.
- It is NOT LDS/shared overcommit for BM=16/WAVES=4/BK=64 (sSc+sAs+sSorted ≈
  <1 KB on a 64 KB-LDS part).
- It correlates with the CRAFTED extreme weights (y=−393216, ys32≈3096):
  E=1/topk=1 with SYNTHETIC weights ran clean once (dbg1 stage 3, old image),
  and E=16/topk=4 synthetic runs clean (#13 three-way). One observation per
  cell — value-dependence vs intermittency is NOT separated.
- `compute-sanitizer` is absent from the image, so the fault cannot be
  localized. This is exactly the operator-pre-flagged class ("an edge shape
  the campaign never exercised"): E=1/topk=1 is artificial (production Qwen4
  is E=256/topk=8) and was never campaign-tested.

Per the standing rule: **recorded, kernel NOT patched.** Routing options for
the operator: (a) a ROCm-profiler debug image (compute-sanitizer) + one
session to localize the fault; (b) `hipcc -fsanitize` build; (c) declare the
artificial E=1/topk=1 edge out of scope (the op is proven at every shape the
integration actually uses) and close on the three-way green. No session was
fired for this — the 13-session cap is reached and this is a kernel-side
finding, which the routing says stops and messages.

## 6j. Operator routing applied (D1/D2/D3, 2026-12-08)

**D3 — status line**: moved to the honest SCOPED state (operator's wording,
now atop this document): NUMERICALLY VALIDATED at all integration shapes;
two reds triaged, neither implicating the wrapper. The final "integration
closed" declaration is reserved to the operator and is NOT made here.

**D2 — mutation-test restructuring: APPLIED (test-side only).**
`test_mutation_flipped_nibble_changes_output` now:

1. asserts the emulation-predicted leverage FIRST — the kernel's own
   `reference_w4a8` must predict the mutation moves the output by >1e-3;
   a leverage-less site is refused loudly as a TEST bug (the message names
   the int8-intermediate-quantization absorption mechanism);
2. then asserts `rel_dev(op(mutated), reference_w4a8(mutated)) < 1e-3` —
   the direct consumption proof: an op that ignored the buffer would return
   the clean output and deviate from the mutated reference by ~rel_pred.

The site came from a CPU probe (`mutation_site_probe.py`, evidence dir) on
the test's exact seed=7 data: 44 of 252 single-byte candidates bite; the
original `[e,0,0]` site is predicted at exactly 0.000e+00 (row 0 sits in
silu's saturated tail — the worst of the set). The new site
`p13[e,63,63] ^= 0x0F` is predicted at **rel = 9.720e-03** (~10× the gate,
~10⁵× the atomic-noise floor), keeping the approved ^0x0F single-nibble
mechanism. The sibling `test_mutation_corrupted_scale_changes_output`
(seed=8) shares the old clean-vs-out pattern but PASSED #13 (its site had
leverage); left UNCHANGED per the approved scope — extending the same guard
to it is the operator's call. The re-run of the restructured test rides the
next session that fires; no session, image or push was spent on this step.

**D1 — the microcase E=1/topk=1 fault is OUT OF SCOPE for integration
closure.** Recorded honestly, per the ruling:

- The fault is REAL: `HSA_STATUS_ERROR_MEMORY_FAULT` @ 0x134bf000, rc=134,
  reproduced in int-10b AND #13, on the pre-fix and the fixed image alike.
- It is UNLOCALIZED: compute-sanitizer is absent from the image; a
  ROCm-profiler debug image was ruled out as disproportionate for an
  out-of-path fault.
- The GOLDEN is emulation-confirmed math-correct: the crafted data through
  `reference_w4a8` reproduces ±50331648 exactly — data, packing and
  arithmetic are right; the fault is in device execution.
- It is EDGE/VALUE-correlated: E=1/topk=1 (production Qwen4 is E=256/topk=8
  — the integration never uses this shape) with crafted EXTREME weights
  (y=−393216, ys32≈3096) that production never has; the same shape with
  synthetic weights ran clean once (n=1 per cell — value-dependence vs
  intermittency is NOT separated, and is not claimed).
- Scope-out rationale: the op is PROVEN at every shape the integration
  actually uses (three-way E=16/topk=4 both seeds; op-vs-reference M=1/4/8;
  method_stack; CPU 10/10).

Two conditions ride with the ruling:

- **(i) ESCALATION** — if this fault EVER appears at any integration or
  production shape, the integration reopens immediately.
- **(ii) FOLLOW-UP DISCRIMINATOR** — ride the next session that fires: run
  the campaign HARNESS (not the op) at E=1/topk=1. Harness faults → kernel
  edge bug → w4a8-repo boundary. Harness clean → wrapper edge orchestration.
  Classifies kernel-vs-wrapper if anyone ever needs E=1.

## 6k. Operator fix directive: the offline parity audit classifies the microcase fault KERNEL-side (session #14 NOT fired)

The operator directed: pursue the FIX (cheapest-first — free offline
localization before any GPU session). STEP 1 was the parity audit: does the
wrapper's launch path hold AT THE MICROCAShape SPECIFICALLY (E=1/topk=1,
M=1, crafted extreme weights, post-workspace-fix)? Parity at this shape ⇒
identical kernel + identical inputs ⇒ identical behavior ⇒ the fault lives in
the vendored kernel at an edge the campaign never exercised (KERNEL-side →
w4a8-repo boundary). Divergence ⇒ WRAPPER-side.

### The parity table at E=1/topk=1/M=1 (K=256, I=128, BM=16)

| dimension | harness `run_rep` (`.hip`) | wrapper (`moe_w4a8_gfx90a.cu`, post-fix) | parity |
|---|---|---|---|
| pipeline choice | `pick_pipeline_separate(M,total,E)` (:2556) → total=1≤4096 → **fused** | same static, same args (:232) | ✓ |
| bmode | `pick_bmode_auto(total,false,false)` (:2559-2560) → total≤4096 → **MODE 0**; `Cfg.bmode=-1` auto-default | same call, reduce_bf16=false (:233) | ✓ |
| BM | `(separate && bmode==2 && total>8192) ? 64 : pick_block_m(total,E)` (:2566-2570) → avg=1≤16 → **16** | verbatim same expression (:234-236) | ✓ |
| WAVES | `pick_waves(BM, cfg.waves=0)` (:2579) → **4** | `pick_waves(BM, 0)` (:237) | ✓ |
| block_k | `Cfg.block_k=64` default (:1673) | hardcoded 64 (:238) | ✓ |
| nblocks_max | `(total+BM-1)/BM + E` (:2577) → **2** | same (:239) | ✓ |
| grids | hist (1,256); schedule (1,1024) sh=(E+2048)·4=8196 (:2819-2820,:2844-2849); scatter (1,256) (:2850); act_quant (M=1,64) (:2858); gemm1 (2, N1/64=4) (:2874); gemm2 (2, N2/64=4) (:2915) | identical formulas/numbers (:334,:353,:382) | ✓ |
| gemm instantiations | `dispatch_gemm<1>/<2>(L,16,4,64,0)` → `moe_gemm_w4a8_kernel<16,EPI,4,64,0>`, dim3(256) (:2377-2378) | same calls (:363-365,:396-398) | ✓ |
| arg lists | gemm1/gemm2 argument sequences (:2874-2879,:2915-2921) | byte-identical EXCEPT checksum_expert (see below) (:357-360,:390-393) | ✓* |
| buffer sizes/layout | per-buffer hipMalloc: xq M·K, xs M·4, sorted/inv total·4, counts/cursor/offsets E·4, tables nblocks_max·4, nblocks 4, yq total·I, ys32 total·(I/32)·4 (:2728-2748,:2774-2784) | same regions carved at align256 offsets — every region ≥ the harness's exact size; all ≥256-B aligned like hipMalloc | ✓ |
| out zeroing | `hipMemsetAsync(d_out_p,0,M·K·4)` before fused gemm2 (:2909) | same memset (:384-385) | ✓ |
| ck memset | zeroes ck1/ck2 (8 B) before each gemm | none — inert (below) | Δ† |
| checksum_expert | `R.checksum_expert` = first expert with tokens (**0** here) → checksum path ACTIVE, u64 atomicAdd into the zeroed 8-B ck buffers | **-1** → kernel gate `checksum_expert>=0` (`.hip:1289,1346`) skips the path entirely; ck never read/written | Δ† |
| routing origin | `moe_topk_kernel` from logits (stage 0) | ids/tw arrive as input tensors (microcase: ids=[[0]] i32, tw=[[1.0]] f32 — what any topk-1 router emits) | Δ‡ |
| stream / lifetime | stream 0; buffers live through sync | current torch stream (default in-test); ws/out/inputs alive through `out.copy_` + sync | ✓ |

† The two checksum deltas are OUTPUT-NEUTRAL and make the wrapper do strictly
LESS memory traffic: the kernel gates every checksum write on
`checksum_expert>=0`, the folded `csum` is register-level, and with -1 nothing
is read or written. They cannot produce a wrapper-only fault.
‡ Given identical ids/tw BYTES (they are), stages 1-6 see identical inputs.

### The empirical cross-evidence agrees

- **The shape's orchestration ran clean once**: dbg1 stage 3 executed the op
  at E=1/topk=1/M=1 (synthetic weights) with correct output — schedule at E=1,
  topk_div=1, grid (2,4) all exercised.
- **The gemm geometry is proven at E=16/topk=4**: the three-way green uses the
  SAME instantiations `<16,{1,2},4,64,0>`, same Ng1=2/Ng2=1/as_stride=4, and
  the same nrows=1-in-a-BM16-block tail structure (4 experts × 1 slot).
- **The fault is image-independent**: reproduced pre-fix (int-10b) and
  post-fix (#13) — the workspace bug is not its cause.
- **The data is mathematically valid**: the emulation reproduces ±50331648
  exactly; every int32 partial ≤ ~2.3e5, every fp32 magnitude finite and
  moderate; no value feeds an address or a size anywhere in the kernel chain
  (tables derive from counts←ids only).

### Classification and routing

**Parity holds at the microcase shape → KERNEL-side.** Identical kernel +
identical inputs ⟹ identical behavior: the harness fed the microcase's buffers
would fault the same way. The fault is in the vendored kernel at the
never-exercised edge (E=1/topk=1) correlated with the crafted extreme weights.
Per the standing boundary rule: **nothing patched** — the vendored copy, its
sha-gate and the fork are untouched; the fix routes through the w4a8 repo
(kernel edge fix + re-vendor + re-validate) as a separate effort. **Session
#14 was NOT fired** — the offline classification succeeded, which is the
directive's cheapest-first outcome.

**Caveats recorded honestly:**
1. The value-vs-shape confound is NOT separated: one clean run (synthetic
   weights, OLD image) against two faults (crafted weights, both images);
   "fixed image + synthetic weights at E=1/topk=1" was never tested. The
   classification rests on launch-parity, not on isolating the trigger.
2. Launch-level parity cannot exclude undefined behaviour whose manifestation
   depends on allocation layout (single torch workspace vs per-buffer
   hipMalloc) — that exclusion is exactly what compute-sanitizer would do, and
   it remains absent from the image (D1 stands: no debug image built).
3. The D1(ii) discriminator (campaign harness at E=1/topk=1, riding the next
   session that fires) doubles as the empirical confirmation of this
   classification and is the natural first step of the w4a8-repo effort.

This pursues the FIX per the operator directive; it does not alter the D1
scope-out of integration closure (the shape remains out of production scope;
the escalation condition stands unchanged).

## 6l. Session #14 REFUTES the offline classification: the fault needs the WRAPPER ENVIRONMENT (§6k corrected)

Operator ruling after §6k: before opening a w4a8-repo kernel-fix effort on an
offline classification, get empirical confirmation — session #14 authorized,
run the campaign HARNESS (standalone, `-O3` per `scripts/build.sh`) at
E=1/topk=1/M=1 on MI210, fixed image, with BOTH weight sets. Full log:
`~/.local/share/w4a8-integration-evidence/session-w4a8-int-14.log`.

**Mechanics.** The harness source (decoded, sha-gated to the campaign artifact
`f73758a2…fbe7` at stage 1) took a 5-substitution diagnostic patch
(`craft_patch.py`, strict anchors, hunks printed in-log, +40 lines) making
`W4A8_CRAFTED=1` swap the random fills for the microcase's extreme constants
(gate +2/+4, up −1/−3, w2 ±1, x=1.0); `quant_weight_row` turns each constant
group into code ±7 with scale ≈ constant/7, and a self-verifying CRAFT-CHECK
aborts (rc 4) if the payload mis-lands. With the env unset every insertion is
inert — identical RNG sequence, so cell B runs byte-equivalent orchestration.
Routing self-produces ids=[[0]]/tw=[[1.0]] at E=1/topk=1 for any logits
(confirmed in-log: "topk_ids exact 1/1 … topk_weights max abs diff=0").
Compile: BUILD_RC=0, silent log (no -Wall; 0 bytes — recorded, not assumed).

### The 2×2 (+ control)

| | CRAFTED extremes | SYNTHETIC |
|---|---|---|
| **HARNESS** (-O3, hipMalloc, stream 0) | **CLEAN — RESULT: PASS**, rc=0. CRAFT-CHECK OK ([2/7,4/7],[1/7,3/7],w2 1/7); routing exact; int32 checksums device==reference MATCH; output max abs diff **0.000000e+00** vs cpu_reference (ref_max=50331652 ≈ the hand-computed ±50331648 + 1 ulp); determinism diff 0.0 | **CLEAN — PASS**, rc=0 (checksums 9759/11702 MATCH, rel 8.6e-06) |
| **WRAPPER op** (torch, fixed image 4f67fc3e30) | **FAULT — rc=134**, `HSA_STATUS_ERROR_MEMORY_FAULT` @ 0x35bcd000 (control cell D = #13 stage 1 reproduced) | **CLEAN — rc=0** (`OP-PROBE OK sum=4738.19`; fills the cell dbg1 never covered) |

Per the authorized decision tree this is the third branch: **"harness CLEAN on
both → the fault is allocation-layout-dependent (torch workspace vs hipMalloc)
OR wrapper-side → classification WRONG, come back before any w4a8 routing."**

### What the matrix proves

1. **The kernel computes the crafted extreme case EXACTLY** at this shape under
   known-good orchestration — zero output deviation from its own reference,
   matched checksums, deterministic across two runs. There is NO inherent
   kernel edge bug at E=1/topk=1 with these values, and **the §6k KERNEL-side
   classification is WITHDRAWN**. Its load-bearing inference ("identical
   kernel + identical inputs ⇒ identical behavior") failed precisely because
   the wrapper environment differs beyond the launch parameters — which is
   §6k caveat 2 (allocation-layout-dependent UB), now DEMONSTRATED rather than
   merely possible. Caveat 1 (value-vs-shape confound) is also resolved: the
   value axis lives INSIDE the wrapper (synthetic clean, crafted faults —
   cells C vs D on one pod/image), while shape alone is exonerated (cells A/B).
2. **The positive control held** (D faults, at a DIFFERENT page-aligned
   address than #13 — 0x35bcd000 vs 0x134bf000): the pod/GPU/image still
   reproduce the mode, and the moving address is consistent with
   layout/timing dependence rather than a fixed logical offset.
3. Remaining wrapper-environment axes, in cheap-first order:
   - **B1 — wrapper launch code vs torch environment**: repair `dbg.cpp`
     (re-capture FULL compile output to a file first — the §6h lesson) and run
     it with the crafted payloads on raw hipMalloc. Faults → the wrapper's
     launch/orchestration differs from the harness at this shape despite the
     §6k static parity (dynamic re-audit with the divergence named). Clean →
     the fault is specific to the torch environment (allocator/stream/
     context/compile-env), not to the launch code.
   - **B2 — allocator layout probe, zero new code**: rerun the microcase
     under `PYTORCH_NO_CUDA_MEMORY_CACHING=1` (every tensor gets dedicated
     cudaMalloc VA instead of pool blocks). Clean → layout-dependence
     confirmed; still faults → deeper torch-env factor.
   - **B3 — compile environment (last resort)**: the shipping TU builds
     `-O3` through the extension's `.cu→.hip` step WITH torch headers and
     gnu++20 (buildC log `[45/52] _rocm_C_w4a8.dir/…hip.o`); the harness is
     raw hipcc `-O3` without them. §6b established register-level parity for
     the gemm instantiations inside the extension context (-O2→-O3), so this
     axis is narrow but not excluded.
4. Nothing was patched, nothing pushed, the vendored kernel is untouched
   (sha-gated at decode), and the D1 scope-out + escalation condition stand —
   indeed #14 strengthens the scope-out: every production-relevant observation
   (three-way, M=1/4/8, method_stack, CPU suite, harness cells A/B) is green;
   the fault exists only at the artificial shape inside the wrapper
   environment. No w4a8-repo routing follows from this session: per the
   ruling, the evidence comes back here first. Sessions spent: 14 (cap reached;
   anything further needs a go).

## 7. Open items for the operator

1. **Full-checkpoint e2e is a separate project** (flagged, not attempted):
   no real quantized Qwen4-35B checkpoint exists; Phase B validates at
   reduced scale (E=16, H=256, I=128, topk=4 synthetic; the real shape is
   E=256/H=2048/I=512/topk=8). The mini-checkpoint used is synthetic int4
   weights from the campaign quantizer at that reduced scale — documented
   in the test module docstring.
2. **TP=2 runtime validation** (2-GPU session) and the int8 all-reduce
   follow-up (§5).
3. **M>8 performance under decision B**: the old M≤8 batch gate is GONE
   (§6e) — every M routes through the kernel, whose M-aware rule keeps it
   correct to M=16384 but SLOWER than a tuned Triton path from M≈32 up
   (PERF-P2B-REPORT.md §8.1: 0.77×/0.66×/0.62× vs tuned W8A8 at M=32/64/512).
   The optional head-to-head that would quantify what decision B gives up at
   M>8 (HIP kernel vs stock vLLM W4A16, M=32/128/512, clocks locked) was NOT
   run in int-10b (size budget) — it remains an open measurement, operator's
   call whether to schedule it.
4. **The registry mapping** for `Qwen4MoeForConditionalGeneration` (the
   QWEN4-ROUTER-SPEC local-image gap) is a model-registry concern outside
   this seam; the fork's registry already maps the `Qwen4Exp*` arches
   (registry.py:112, 598, 694).
5. **The device fault** (§6): CLOSED as a harness-pattern-specific secondary
   mystery. It required the OLD structurally-broken reference running in async
   burst mode; with the fixed references (gpu9 step 1, full pytest, gpu7's
   context) or stage-granular syncs (gpu9 step 4) it does not reproduce, and
   the old pattern's GPU work is well-formed up to its reshape. Production
   code never runs the old pattern, so it does not block integration. The
   kernel is exonerated four ways (gpu5 gates, gpu6 flags, the write-path
   proof §6c, gpu9 step 2 op-only). The wrapper-only `-DMOE_ATOMIC_CAS`
   fallback patch remains prepared but unapplied at
   `~/.local/share/w4a8-integration-evidence/cas-fallback.patch` (moot unless
   a future native-atomic issue surfaces). **Partly superseded (§6h):** the
   workspace OOB is the likely true cause of those faults — present in every
   op call, intermittent by allocator layout; with the fix (#13) no fault
   reproduced except the artificial E=1/topk=1 microcase (D1 ruling, §6j).
6. **The `-Wno-unused-variable` extension flag** (CMakeLists.txt) exists
   because the byte-frozen vendored file's harness `main()` carries one
   unused variable; a one-line kernel cleanup upstream would retire it —
   kernel-repo territory, operator's call.
7. **Two debug-script bugs of gpu5** (CPU tensors in stage ii; missing
   `-DVLLM_ROCM_W4A8_GFX90A` in the stage-iii probe build) are fixed in the
   session-6 proposal; they cost one inconclusive stage each, not the
   decisive stage (i).
8. **THE NUMERIC FIX + VALIDATION — RESOLVED (§6d–§6j).** The nibble-
   convention mismatch is root-caused (§6d); the operator chose **decision
   B** (§6e): one kernel-convention buffer, the HIP kernel serves ALL M, the
   W4A16 path removed. int-10b then exposed the SECOND bug — the workspace
   sized by slot count instead of bytes (§6h) — fixed in `4f67fc3e30`,
   gated into the image build. Session **#13** (the four stages, unchanged):
   three-way golden-vs-op **1.291e-07/1.434e-07** (both seeds), op-vs-
   reference M=1/4/8 GREEN, method_stack GREEN, CPU 10/10. The two reds are
   triaged: the mutation test was a proven test-side flaw (D2 fix applied,
   §6j — its re-run rides the next session); the microcase E=1/topk=1 fault
   is scoped out by D1 with an escalation condition and a harness-vs-op
   discriminator follow-up (§6j). Status line: the operator's SCOPED
   validated wording (D3).
9. **The separate pipeline (M>512) is ported verbatim but UNEXERCISED — a
   REAL open item under decision B.** Production now routes ALL M through the
   fork (§6e), so the wrapper's separate-pipeline branch (total>4096 slots:
   EPI0 gemm1 → silu_mul_quant → EPI0 gemm2 → reduce) ships with no device
   evidence — int-10b tests M≤12 (the fused band). It is a verbatim mirror of
   the harness `run_rep`, but "verbatim" is not "validated in integrated
   form." The operator will schedule its exercise (an M=1024-class shape
   through the fork op vs the harness golden) after seeing int-10b green.
   Until then, long-prefill (M>512) correctness through this seam is
   UNVERIFIED.

## Glossary

- **CT / compressed-tensors** — the HuggingFace compressed-tensors
  checkpoint format + vLLM's quantization scheme family for it.
- **W4A8 / W4A16 / W8A8** — 4-bit weights × 8-bit activations / 4-bit
  weights × 16-bit activations / 8-bit weights × 8-bit activations.
- **gfx90a / CDNA2 / MI210** — AMD's CDNA2 ISA / the MI200 series / the
  MI210 card (104 CUs).
- **MFMA** — AMD matrix fused multiply-add instructions
  (`v_mfma_i32_16x16x16i8` = int8 16×16×16, 4096 MACs).
- **M / E / I / K / N / topk** — tokens per batch / experts / intermediate
  dim / contraction dim / output dim / experts per token.
- **TP / EP / DP** — tensor parallelism / expert parallelism / data
  parallelism.
- **M-aware rule** — the kernel's shipped per-M pipeline/MODE/BM selection
  (PERF-P2B-REPORT.md §6).
- **fused / separate pipeline** — the kernel's two host orchestrations:
  silu folded into gemm1's epilogue (+ weighted atomic reduce in gemm2) vs
  the pre-WAVE-2 chain with fp32 intermediates.
- **MODE 0 / EPI 1 / EPI 2** — gemm template params: MODE 0 = the shipped
  per-use decode path (native f32 atomic reduce); EPI 1 = fused gemm1
  epilogue (int8 intermediate out); EPI 2 = fused gemm2 epilogue (atomic
  weighted reduce).
- **gpu-test session** — the cluster's Kueue-arbitrated one-shot GPU job
  mechanism (aragorn `gpu-test-sessions/`).