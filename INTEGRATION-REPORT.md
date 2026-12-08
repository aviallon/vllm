# INTEGRATION-REPORT.md — W4A8 MoE kernel stack into the vLLM fork (gfx90a-qwen4)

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
  w4a8-int-a0bb4ddba2` @ `sha256:8dcc23f5...4e47b` (registry-served digest;
  pushed via the established dsv41 route — the only way an image reaches a
  gpu-test node).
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
| `w4a8-int-gpu4` | 4cc71f0735 wheel | Purpose-built debug session (harness at campaign shapes / at the small shapes, op at both with explicit sync, CAS-atomic rebuild probe) — **died before running**: the pod was allocated and started, produced zero output (no /results/session.log) and exited in ~2 s; container logs went with the pod. Suspect: the 227 KB embedded script (the kernel embedded twice) hit a CRI/pod size limit — the first submit of this session was rejected by the 262144-byte annotation limit. A compressed re-run (gzip+base64, ~75 KB script — the size range that provably works) is prepared |

Each failure was fixed in the fork (wrapper/tests only — the vendored kernel
file was never touched) and re-verified by the next session; the gates that
fired are recorded above because they are the evidence the gates discriminate.

**Phase B status: BLOCKED** on the device fault + the session budget (4
submitted; gpu4 yielded no data). The operator has been asked for a 5th
session for the compressed debug re-run and, optionally, for a wrapper-only
`-DMOE_ATOMIC_CAS` fallback to bisect the atomic-codegen hypothesis (the wave-3
CAS path is numerically identical; the campaign's A/B record shows it
wins-or-ties at every fused M). Until then the seam is **Phase-A-verified**
(build, registration, CPU-side semantics) and **not yet device-verified** —
that distinction is the point of this section.

## 7. Open items for the operator

1. **Full-checkpoint e2e is a separate project** (flagged, not attempted):
   no real quantized Qwen4-35B checkpoint exists; Phase B validates at
   reduced scale (E=16, H=256, I=128, topk=4 synthetic; the real shape is
   E=256/H=2048/I=512/topk=8). The mini-checkpoint used is synthetic int4
   weights from the campaign quantizer at that reduced scale — documented
   in the test module docstring.
2. **TP=2 runtime validation** (2-GPU session) and the int8 all-reduce
   follow-up (§5).
3. **M-band policy**: the gate sits at 8 per the locked design; the kernel
   itself stays competitive to M=512 per its M-aware rule, but the locked
   comparison target (tuned W8A8) wins from M=32 up — moving the gate needs
   new measurements against the W4A16 path, not the W8A8 one.
4. **The registry mapping** for `Qwen4MoeForConditionalGeneration` (the
   QWEN4-ROUTER-SPEC local-image gap) is a model-registry concern outside
   this seam; the fork's registry already maps the `Qwen4Exp*` arches
   (registry.py:112, 598, 694).
5. **The device fault + dead debug pod** (§6): a 5th gpu-test session for
   the compressed debug re-run, and optionally the wrapper-only
   `-DMOE_ATOMIC_CAS` fallback, are awaiting the operator's decision. The
   gpu4 pod-level death (started, zero output, ~2 s) may also deserve a
   cluster-side look if it recurs — it is not reproducible from the fork.
6. **The `-Wno-unused-variable` extension flag** (CMakeLists.txt) exists
   because the byte-frozen vendored file's harness `main()` carries one
   unused variable; a one-line kernel cleanup upstream would retire it —
   kernel-repo territory, operator's call.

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