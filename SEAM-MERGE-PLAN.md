# SEAM-MERGE-PLAN — integrating `gfx90a-qwen4` (W4A8 seam) over the Strategy-B merged tree

**Phase: PREPARE / ASSESS ONLY. No merge executed.**
Prep worktree: `~/Programing/Pro/vllm-meta/vllm-rebase-prep`, branch `rebase-prep-qwen4-20261208`.
`HEAD` = `3c66771cd6` (executed upstream merge). Seam branch `gfx90a-qwen4` = `5fbc04c1bf`.
All facts below verified against repo refs; simulation was read-only (`git merge-tree --write-tree`).

---

## 1. Topology (verified)

| Fact | Value | Evidence |
|---|---|---|
| merge-base(HEAD, gfx90a-qwen4) | `3b6e3adde6` ("Merge branch 'dsv41-engram-clean' into gfx90a-rebase-2026-12-01") | `git merge-base HEAD gfx90a-qwen4` |
| merge-base is ancestor of campaign base `11903fab15` | **YES** | `git merge-base --is-ancestor 3b6e3adde6 11903fab15` |
| gfx90a-qwen4 descendant of campaign base `11903fab15` | **NO** (parallel) | `git merge-base --is-ancestor 11903fab15 gfx90a-qwen4` → false |
| gfx90a-qwen4 already in HEAD | **NO** | `--is-ancestor gfx90a-qwen4 HEAD` → false |
| commits in `HEAD..gfx90a-qwen4` (what a merge brings) | **32** | `git rev-list --count` |
| commits in `gfx90a-qwen4..HEAD` | 4334 | `git rev-list --count` |

**The "large parallel-history drag" concern is NOT borne out.** Because the merge-base
`3b6e3adde6` is *already* an ancestor of HEAD (via the campaign base), a straight merge
adds only the **32 W4A8-integration commits** to reachable history — not thousands. Those
32 are a coherent body: `feat(rocm)` vendored kernel + wrapper, `feat(quant)` CT scheme
routing, the decision-B rework, the mutation/seam tests, and the `INTEGRATION-REPORT.md`
session log (§6a–§6l). `git log --oneline HEAD..gfx90a-qwen4` lists them; tip
`5fbc04c1bf docs(integration): session #14 …`.

## 2. Simulated merge result

`git merge-tree --write-tree --name-only HEAD gfx90a-qwen4` → result tree
`e8b60014093f1cca9ce5a094af27fbc3cbba2a09`, exit 1 (conflicts present).

**Conflicted files: 4** (all content conflicts; no add/add, no rename, no delete/modify):

1. `CMakeLists.txt`
2. `csrc/rocm/ops.h`
3. `vllm/_custom_ops.py`
4. `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py`

**Auto-merged (textually clean): 2** — `csrc/rocm/torch_bindings.cpp`,
`vllm/.../compressed_tensors_moe/compressed_tensors_moe_w4a8_int8.py`.
⚠️ The CT scheme auto-merge is a **false clean** — see §4.1.

**Total tree delta vs HEAD: 12 files, +6422 / −16** (`git diff --stat HEAD e8b60014…`):

| File | Δ | Kind |
|---|---|---|
| `csrc/rocm/moe_w4a8_gfx90a_kernel.hip` | +3359 | new (vendored kernel, byte-frozen) |
| `INTEGRATION-REPORT.md` | +1060 | new (campaign evidence log) |
| `tests/quantization/test_w4a8_int8_gfx90a_seam.py` | +585 | new |
| `tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py` | +469 | new |
| `csrc/rocm/moe_w4a8_gfx90a.cu` | +416 | new (torch-facing wrapper) |
| `vllm/.../oracle/w4a8_int8.py` | +207/−… | **conflict (semantic)** |
| `vllm/.../experts/w4a8_hip_gfx90a_moe.py` | +161 | new (`Gfx90aW4A8Int8Experts`) |
| `vllm/.../compressed_tensors_moe_w4a8_int8.py` | +87/−… | auto-merged (**semantic landmine**) |
| `CMakeLists.txt` | +43 | **conflict (positional)** |
| `vllm/_custom_ops.py` | +29 | **conflict (adjacent-add)** |
| `csrc/rocm/ops.h` | +11 | **conflict (adjacent-add)** |
| `csrc/rocm/torch_bindings.cpp` | +11 | auto-merged (clean) |

**Overlap is exactly 6 files** (`comm -12` of `MB..ours` vs `MB..HEAD` name lists):
CMakeLists.txt, ops.h, torch_bindings.cpp, _custom_ops.py, oracle/w4a8_int8.py,
compressed_tensors_moe_w4a8_int8.py. The other 6 files are pure additions with **no
upstream counterpart** (`git ls-tree HEAD -- <kernel/wrapper/experts>` → empty).
**`fused_moe/__init__.py` is NOT touched by the seam branch** — the task's predicted
hot spot there does not materialize (verified: not in `MB..gfx90a-qwen4` name list).

## 3. Conflict-by-conflict analysis & resolution intent

### 3.1 `csrc/rocm/ops.h` — TRIVIAL (adjacent addition)
Both sides insert immediately after `moe_gptq_gemm_rdna3` (HEAD `ops.h:47`).
Upstream added `moe_q4_wmma_gemm_rdna3`, `moe_w4a8_decode_rdna3`, RDNA attn decls
(+61). Ours adds the `moe_w4a8_moe_gfx90a` declaration (+9, `MB..ours` diff).
**Resolution: keep both** — our decl after upstream's block. No semantic interaction.

### 3.2 `vllm/_custom_ops.py` — TRIVIAL (adjacent addition)
Same anchor: upstream inserted `moe_w4a8_decode_rdna3` et al. at hunk
`@@ -732,6 +720,68 @@ def moe_gptq_gemm_rdna3` (`MB..HEAD` diff); ours inserts the
`moe_w4a8_moe_gfx90a` Python wrapper (+31) at the same spot. The file was heavily
refactored upstream (604+/1600−) but **our insertion point survives**
(`moe_gptq_gemm_rdna3` still at HEAD `_custom_ops.py:691`).
**Resolution: keep both** — re-insert our wrapper after upstream's new functions.

### 3.3 `CMakeLists.txt` — TRIVIAL (positional port, mechanisms intact)
Upstream restructured the HIP block (675+/823−); our +41-line gfx90a W4A8 OBJECT-library
block lost its anchor (was after `moe_q_gemm_rdna3.cu` at MB line 1536). **Every mechanism
our block uses still exists at HEAD** (verified `rg -c CMakeLists.txt`):
`hipify_sources_target` (the `_rocm_C_skinny` OBJECT template, HEAD line 1314),
`VLLM_ROCM_EXT_FLAGS` (1303), `VLLM_GPU_ARCHES`, `define_extension_target(_rocm_C …)` (1368),
`VLLM_ROCM_HAS_GFX1100` define site (1399). The skinny OBJECT pattern at HEAD is byte-for-byte
the shape our block copies.
**Resolution: re-apply our 41 lines at the new location** — OBJECT block before
`define_extension_target(_rocm_C)` (~1366), `target_link_libraries`/`target_compile_definitions`
after the GFX1100 define (~1400). No semantic rewrite.
*Note:* upstream now ships its own `moe_w4a8_decode_rdna3.cu` (gfx11/RDNA3, HEAD CMake 1356) —
a **different** kernel; no name collision with our `moe_w4a8_moe_gfx90a` (gfx90a/CDNA2).

### 3.4 `oracle/w4a8_int8.py` — SEMANTIC (the real conflict)
Upstream refactored selection onto a new `MoEKernelOracle` base (`oracle/base.py`):
added `W4A8Int8MoEKernelOracle`, a `NONE` placeholder backend for requantization sources,
replaced the inline `_return_or_raise`/loop with `oracle.return_or_raise`/`oracle.try_backend`,
and **replaced the whole body of `make_w4a8_int8_moe_kernel` with
`return make_moe_kernel(...)`** (`MB..HEAD` oracle diff).
Ours added (+174/−13): `GFX90A_HIP` enum + rocm/gfx90a priority branch,
`probe_w4a8_int8_backend()`, the `backend_to_kernel_cls` gfx90a branch, the nibble-convention
constants + `_pack_int4_rows_to_uint8` + `_w13_interleave_index` +
`convert_to_w4a8_int8_moe_format_gfx90a`, and a **manual modular-experts branch in
`make_w4a8_int8_moe_kernel`**.

**Resolution intent: keep upstream's oracle structure, port our additions into it.**
- Enum / priority branch / probe / `backend_to_kernel_cls` branch / packing helpers:
  **purely additive**, re-apply on top of upstream's file.
- Our manual modular-experts branch in `make_w4a8_int8_moe_kernel` is **SUBSUMED** by
  upstream's generic `make_moe_kernel` (`oracle/base.py:351`): it already uses
  `experts_cls.is_monolithic()` (not a hard monolithic-only check) and already passes
  `max_num_tokens`/`num_dispatchers` for batched formats — exactly what our branch hand-rolled.
  **Drop our modification; keep upstream's one-liner.** (Verified `Gfx90aW4A8Int8Experts`
  supplies `activation_format()` → Standard, `experts/w4a8_hip_gfx90a_moe.py:105`, and inherits
  `is_monolithic` from `TritonWNA16Experts`.)
- Our `probe_w4a8_int8_backend()` calls `_get_priority_backends(None)`; HEAD's body uses only
  `current_platform` (oracle:35–44), so `None` is safe. **Keep.**

### 3.5 `csrc/rocm/torch_bindings.cpp` — auto-merged, CLEAN
Our `#ifdef VLLM_ROCM_W4A8_GFX90A` def/impl block (+11) lands after the
`moe_gptq_gemm_rdna3` impl; upstream's additions are elsewhere. Verify the `#ifdef` guard
survives adjacent upstream edits (it does in the result tree). No action beyond review.

## 4. Semantic landmines in AUTO-MERGED files (merge-tree cannot see these)

### 4.1 ⚠️ CT scheme `compressed_tensors_moe_w4a8_int8.py` — BROKEN gfx90a path (must fix)
The textual merge succeeds because the two sides edit different hunks, but the **gfx90a
data path is silently corrupted** in the result tree (`e8b60014…`, verified by reading the
merged blob):

- **Upstream** rewrote `process_weights_after_loading` registration: packed weights go in via
  `replace_parameter` + `move_parameter`, and the scale params are **retired** —
  `retire_parameter(layer, "w13_weight_scale"/"w2_weight_scale")` (merged file lines 270–271).
  Upstream's CPU/Kleidi path *folds scales into the packed weights*, so it no longer needs
  separate scale params.
- **Ours** computes **row-permuted fp32 scales** in the gfx90a branch
  (`convert_to_w4a8_int8_moe_format_gfx90a`, merged lines 236–244) into *local* variables, and
  our `get_fused_moe_quant_config` gfx90a branch reads `layer.w13_weight_scale` /
  `layer.w2_weight_scale` (merged lines 296–297) to feed the experts' `self.w1_scale/w2_scale`.
- **The defect:** upstream's registration block **never installs our permuted scales** — it
  only retires the *original loaded* (unpermuted) scales. `retire_parameter` keeps the data
  registered (`model_executor/utils.py:330`, marks `.retired=True`, does not delete), so
  `layer.w13_weight_scale` still resolves — **to the UNPERMUTED scales**. The kernel then gets
  permuted w13 weights but unpermuted w13 scales → **silent scale/row mismatch**, exactly the
  class of numeric bug the campaign fought (nibble convention / row interleave,
  INTEGRATION-REPORT §6d). The old (our-branch) registration block *did*
  `replace_parameter(layer,"w13_weight_scale", …permuted…)`; upstream removed that.

**Resolution intent (idiomatic mechanism, not a hack):** in the gfx90a branch, after packing,
install the permuted scales with upstream's **`set_kernel_parameter(layer, "w13_weight_scale",
w13_weight_scale)`** (`model_executor/utils.py:338` — "for a tensor kernels read under name",
un-retires + sets runtime name), and likewise w2. This is precisely the mechanism upstream
added for "a kernel reads this tensor under this name"; it replaces our lost
`replace_parameter` call. Do **not** resurrect the old wholesale registration block (it would
fight upstream's move/retire design). The CPU branch keeps upstream's fold-in path untouched.
**This fix is required regardless of merge mechanism (merge or port).**

### 4.2 New experts file inherits an evolved base — verify, don't assume
`Gfx90aW4A8Int8Experts(TritonWNA16Experts)` is additive, but its base changed
`MB..HEAD`: `experts/triton_moe.py` +304, `activation.py` +44, `quant_utils.py` +80.
Verified compatible:
- `apply()` override signature matches HEAD's `TritonWNA16Experts.apply` exactly
  (triton_moe.py:1105–1122, same 17 params incl. `expert_tokens_meta`).
- `_supports_*` hooks and `_supports_shape` still exist (modular_kernel.py:725/827).
- `QuantKey`/`ScaleDesc` only gained `slots=True` (quant_utils diff) — positional construction
  in `_supports_quant_scheme` unchanged, no field reorder.
- `int4_w4a16_moe_quant_config` (config.py:933) and `on_gfx90a` (rocm.py:359) exist at HEAD.

**Residual runtime risks to verify in execution (NOT textual conflicts):**
- HEAD introduced `RouterWeightApplication` enum (modular_kernel.py:144) +
  `router_weight_application()` (663, default PREPARE). Our kernel applies router weights
  *internally* and asserts `not apply_router_weight_on_input`. The enum gates the *prepare*
  side (1693); behavior matches MB when the flag is False, but **confirm the seam test exercises
  the router-weight path** so a double-apply cannot slip through.
- HEAD's `TritonExperts.activation_format()` default is now `PaddedStandard`; our override is
  `Standard`. `make_moe_kernel` checks `activation_format().is_superset(prepare_finalize…)`
  (base.py:387) — **confirm Standard vs the selected prepare/finalize format passes** at runtime.

## 5. Mechanism recommendation

**Recommend (a): straight `git merge --no-ff gfx90a-qwen4` into the prep branch**, resolving
the 4 conflicts (§3) **and** fixing the CT semantic landmine (§4.1).

Evidence for (a) over (b) cherry-pick/port:
- **History drag is bounded and coherent** (§1): only 32 integration commits join; merge-base
  already in HEAD. The premise that a literal merge "carries a large history" is false here.
- The 32 commits include the **1060-line INTEGRATION-REPORT.md session log** and the
  mutation-test evolution — campaign evidence worth preserving as real history, not flattening.
- The prep branch is already merge-shaped (`a89afad9a6 Merge upstream/main`); a merge commit is
  consistent with its existing topology.
- The conflict surface is small (4 files, 3 trivial + 1 semantic) and the **one hard fix (§4.1)
  is identical under either mechanism** — porting buys no correctness advantage.
- A merge commit with `gfx90a-qwen4` as a parent directly satisfies the operator's Option A
  ("the seam W4A8 must become a descendant of / integrated over the rebase-merged tree"): the
  resulting commit descends from **both** the Strategy-B merged tree and the seam tip.

**Ref-topology question for the operator (decide before execution):** "become a descendant"
has two readings, with the **same conflict surface and resolutions**:
- *(i)* merge `gfx90a-qwen4` **into** the prep branch (HEAD = merged tree) → result descends from
  both; the `gfx90a-qwen4` *ref* stays at `5fbc04c1bf`. **This is what the prep can deliver**
  (rules forbid touching the `gfx90a-qwen4` ref).
- *(ii)* make the `gfx90a-qwen4` *branch ref itself* descend from the merged tree → merge HEAD
  **into** `gfx90a-qwen4` (or rebase its 32 commits onto HEAD). Same edits, ours/theirs swapped;
  must be done by the orchestrator on that branch, **not** in this prep.
Recommend confirming which ref topology the operator wants; the resolved *tree* is identical.

## 6. Concrete execution plan (for the operator's go — NOT executed here)

1. **Pre-flight**: confirm prep worktree HEAD = `3c66771cd6`; `free -h` available ≥ 15 GiB
   (shared box; a parallel worker is validating in this same worktree — coordinate via
   `resource_lock`, do not stage its untracked `tools/rebase-prep/evidence/*` files).
2. `git merge --no-ff gfx90a-qwen4` (expect 4 conflicts).
3. Resolve trivial conflicts by **keeping both sides**:
   - `ops.h`, `_custom_ops.py`: re-insert our `moe_w4a8_moe_gfx90a` decl/wrapper after upstream's
     new `moe_*_rdna3` additions.
   - `CMakeLists.txt`: re-apply the 41-line gfx90a OBJECT block at the new HIP-block location
     (before `define_extension_target(_rocm_C)`, link/define after the GFX1100 define).
4. Resolve `oracle/w4a8_int8.py`: **keep upstream's oracle structure**; re-apply our additive
   enum/priority/probe/`backend_to_kernel_cls`/packing helpers; **drop our manual
   `make_w4a8_int8_moe_kernel` modular branch** (subsumed by `make_moe_kernel`).
5. **Fix the CT landmine (§4.1)** in `compressed_tensors_moe_w4a8_int8.py`: in the gfx90a branch
   install permuted fp32 scales via `set_kernel_parameter(layer,"w13_weight_scale",…)` /
   `…"w2_weight_scale"…` after packing; leave upstream's CPU fold-in/retire path intact.
6. Review the two auto-merged files (`torch_bindings.cpp` guard; CT file) line-by-line.
7. **Verify (mutation-disciplined, per operator rules):**
   - Build the gfx90a wheel; confirm the W4A8 TU compile-options log line ships `-O3`
     (CMake `message(STATUS …)`), and the `#ifdef VLLM_ROCM_W4A8_GFX90A` op registers.
   - Run `tests/quantization/test_w4a8_int8_gfx90a_seam.py` +
     `tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py`; **prove the §4.1 fix discriminates**
     (revert the `set_kernel_parameter` install → seam numeric test must FAIL on scale/row
     mismatch; restore → PASS). A green suite alone is not proof.
   - Confirm router-weight + activation-format runtime risks (§4.2) via the seam tests.
   - Real-profile proof the fused kernel is loaded AND executed (operator rule), not just tests.
8. Commit the merge on the prep branch (Conventional, `Assisted-by: $PI_MODEL` trailer).
   **Do NOT push** (operator reviews first). Do NOT touch `gfx90a-qwen4`/`main`/remotes.

## 7. Notes / UNVERIFIED
- **sha256 "gate"**: the CMake comment (ours, line 1546) claims the vendored kernel is
  "sha256-gated at build time", but **no `file(SHA256 …)` gate exists in the branch's
  CMakeLists.txt or cmake/** (`git grep "file(SHA256\|EXPECTED_SHA" gfx90a-qwen4 -- cmake/
  CMakeLists.txt` → empty; only unrelated `tools/*.sh` match sha256). The byte-frozen kernel
  artifact is real; the *build-time sha gate* is **UNVERIFIED / apparently absent** — an
  artifact-internal gap to confirm during execution, **not** a merge conflict.
- The `moe_w4a8_gfx90a_kernel.hip` (3359 lines) and wrapper `.cu` (416) were not line-audited
  here (pure additions, no upstream overlap); their internal correctness is the campaign's
  already-verified artifact, re-checked by the seam tests at execution.
- Conflict count and tree delta are from `git merge-tree` (read-only); no working-tree merge
  was performed. The parallel validation worker's results may refine §4.2 runtime risks.

---

# SEAM-MERGE-EXECUTED — Option A carried out (2026-12-09)

**Status: the seam is INTEGRATED.** `gfx90a-qwen4` is now an ancestor of the prep
branch; the merge commit descends from BOTH the Strategy-B merged tree and the seam
tip. Built, CPU-verified (11/11), and the §4.1 landmine fix is **mutation-proven**.
Nothing pushed; no protected branch touched.

## E1. The merge commit

| Fact | Value |
|---|---|
| Merge commit | `05ebd35c43b42d49072ca8c7fcdcf636c372f3bc` |
| Parents | `b6dde7d128` (prep, Strategy-B merged tree + GPU-validation doc) + `5fbc04c1bf` (seam tip `gfx90a-qwen4`) |
| Signature | GPG-signed (`%G? = G`) |
| Commits joined | 33 (`git rev-list --count b6dde7d128..HEAD` = 32 seam + 1 merge) |
| Topology | `git merge-base --is-ancestor gfx90a-qwen4 HEAD` → YES; `…b6dde7d128 HEAD` → YES |
| Tree delta vs prep | 15 files, +7657/−21 (the 12 seam files + 3 oracle evidence snapshots; seam test expanded by the new regression test) |

`Assisted-by: qwen/qwen4-max` trailer. The `gfx90a-qwen4` ref itself stays at
`5fbc04c1bf` (reading (i) of §5 — the prep delivers the descendant tree; moving the
seam ref is the orchestrator's act, not this prep's).

## E2. Conflict-resolution log (4 conflicts, as predicted)

1. **`csrc/rocm/ops.h`** — keep-both. Our `moe_w4a8_moe_gfx90a` decl re-inserted after
   upstream's `moe_*_rdna3`/RDNA-attn block. Verified: our decl verbatim; vs HEAD **+9/−0**.
2. **`vllm/_custom_ops.py`** — keep-both. Upstream `moe_w4a8_decode_rdna3` +
   `moe_q4_wmma_gemm_rdna3` kept verbatim; our `moe_w4a8_moe_gfx90a` wrapper after them.
   Verified: all three functions verbatim; vs HEAD **+31/−0**.
3. **`CMakeLists.txt`** — the +41-line gfx90a OBJECT block auto-merged into upstream's
   new HIP-block location (before `define_extension_target(_rocm_C)`); only the tail
   define/link block conflicted. Keep-both: upstream GFX115X/RDNA_ATTN/GFX11 blocks +
   our `if(VLLM_ROCM_HAS_W4A8_GFX90A)` define+link. Verified: OBJECT + tail blocks
   verbatim; vs HEAD **+41/−0**.
4. **`oracle/w4a8_int8.py`** (semantic) — kept upstream's `MoEKernelOracle` structure
   (`W4A8Int8MoEKernelOracle`, `NONE` placeholder, `oracle.try_backend`/`return_or_raise`,
   `maybe_skip_for_requantization_source`); ported our additive `GFX90A_HIP` enum,
   rocm/gfx90a priority branch, `probe_w4a8_int8_backend`, `backend_to_kernel_cls` branch,
   nibble-convention constants + `_pack_int4_rows_to_uint8` + `_w13_interleave_index` +
   `convert_to_w4a8_int8_moe_format_gfx90a`. **Dropped** our manual modular-experts branch
   in `make_w4a8_int8_moe_kernel` (subsumed by `make_moe_kernel`, base.py:351).
   **Deviation from the plan's letter, required:** HEAD's wrapper also carried a
   *monolithic-only guard* (`raise ValueError` for non-monolithic experts) that the plan
   described as a bare one-liner. That guard would reject the modular
   `Gfx90aW4A8Int8Experts`, so it was removed; `make_moe_kernel` dispatches on
   `experts_cls.is_monolithic()` and handles both. Verified by diff vs both sides.

`torch_bindings.cpp` auto-merged clean; the `#ifdef VLLM_ROCM_W4A8_GFX90A` def/impl
guard survives (reviewed). No conflict markers remain in any touched file.

## E3. The §4.1 landmine fix + MUTATION PROOF

**Fix** (`compressed_tensors_moe_w4a8_int8.py`, `process_weights_after_loading`): after
upstream's `retire_parameter` loop, the gfx90a branch installs the row-permuted fp32
scales via `set_kernel_parameter(layer, "w13_weight_scale", …)` / `…"w2_weight_scale"…`
(model_executor/utils.py:338 — un-retires + sets runtime name). The CPU fold-in/retire
path is untouched.

**New regression test** (test-harness addition, clearly labeled):
`test_ct_gfx90a_registration_installs_permuted_live_scales` in the CPU seam suite. It
runs the CT registration on a stub layer and asserts the installed scales against the
**checkpoint scales permuted by the interleave index** (an independent expectation),
plus liveness (`get_live_param`) and that the quant config feeds the installed tensors.

**Why a new test was needed (FINDING F-A):** the existing GPU
`test_method_stack_all_M_through_kernel` reads `layer.w13_weight_scale` AFTER
registration and feeds the SAME tensor to BOTH the op and `reference_w4a8`. With the
install reverted, both sides get unpermuted scales over permuted weights and still
agree — that test is **vacuous for this landmine**. No existing CPU test exercised
`process_weights_after_loading` at all. The new test's independent expectation is what
makes the gate bite.

**MUTATION PROOF** (run INSIDE the built image against the INSTALLED wheel; evidence
`~/.local/share/w4a8-integration-evidence/mutation-proof-05ebd35c43.log`):

| Stage | install-call count | registration test | exit |
|---|---|---|---|
| 1. baseline (fixed wheel) | w13=1 w2=1 | PASS | 0 |
| 2. mutate (remove install block) | w13=0 w2=0 | **FAIL** | 1 |
| 3. restore (re-insert block) | w13=1 w2=1 | full suite 11/11 PASS | 0 |

The mutated run failed **exactly** on
`assert torch.equal(layer.w13_weight_scale, w13_s[:, idx, :].contiguous())` →
`assert False` (the scale/row mismatch — the landmine itself), not an unrelated error.
The mutation was proven LIVE (install counts 1→0, block present True→False before the
run). **Verdict: revert→FAIL, restore→PASS — the gate bites.**

## E4. Build result (dsv41 mechanism)

- Context: `git archive 05ebd35c43` → wheel-only Dockerfile on the pinned nightly
  (`vllm/vllm-openai-rocm@sha256:94e39a6e…`), `PYTORCH_ROCM_ARCH=gfx90a`, `MAX_JOBS=8`.
- Wheel: `vllm-0.31.1rc0+05ebd35c43-cp312-cp312-linux_x86_64.whl`.
- Image: `localhost/w4a8-merge-05ebd35c43` (`3ab990a52167`).
- **Content gates OK** (kernel sha `f73758a2…fbe7` + decision-B seam + ws-bytes + the
  scale-install fix + the new test) — buildM log line 21.
- **-O3 TU proof**: `W4A8 gfx90a TU compile options: …;-O3;-Wno-unused-variable`
  (buildM log line 5320); the TU built as its own OBJECT library
  `[84/108] …_rocm_C_w4a8.dir/csrc/rocm/moe_w4a8_gfx90a.hip.o` (line 5738).
- **Op registered** on the installed wheel: `op registered: _rocm_C.moe_w4a8_moe_gfx90a`
  (in-image gate). Independently confirmed: the op schema string + function symbol +
  `TORCH_LIBRARY_init__rocm_C` are in `_rocm_C.abi3.so`, and `VLLM_ROCM_W4A8_GFX90A`
  reaches the `torch_bindings.cpp` compile (build.ninja DEFINES).
- **CPU seam suite: 11/11 PASS** in-image (buildM2 log).

**FINDING F-B (harness fix, clearly labeled):** the first build failed the op gate with
`AttributeError: '_rocm_C' object has no attribute 'moe_w4a8_moe_gfx90a'`. Root cause:
**upstream made platform resolution LAZY** — `import vllm` alone no longer imports
`vllm.platforms.rocm` (hence `vllm._rocm_C`); the campaign gate (written for the seam
branch, eager resolution) assumed it did. The op IS compiled into the .so; accessing
`current_platform` (the production path) resolves ROCm → imports `_rocm_C` → op present.
Fix: `gate_op_registered.py` now accesses `current_platform` before asking for the op
(assertion unchanged). This is a build-gate harness adaptation to the merged tree, NOT a
kernel/campaign change; the wheel was correct throughout. The lazy resolution is
upstream's (the merge's 12-file delta does not touch `vllm/__init__.py`/`platforms/`).

## E5. Library-version policy (operator decision 2026-12-09, F6)

**"Upstream's declared pin wins"** over the base nightly's shipped version. Applied in
the image final stage: `tilelang==0.1.15` + `apache-tvm-ffi==0.1.12`
(requirements/rocm.txt:25/27) and `orjson>=3.11.6` (requirements/common.txt:23, a NEW
upstream dependency absent from the nightly). Installed `--no-deps` for tilelang/tvm-ffi
(protects the nightly torch); import gate printed `tilelang 0.1.15 | orjson 3.13.0`.
**F1 interaction (honest):** 0.1.15 does NOT fix the mhc race — the 3-arm A/B showed
upstream+0.1.15 made mhc WORSE (32F vs 12F on 0.1.10). The operator chose 0.1.15 for
currency, not because it fixes mhc; **F1 stays open.** Future version conflicts resolve
the same way (upstream pin wins) without re-asking.

## E6. GPU kernel-execution proof — boundary stated

The vendored kernel is **byte-identical** (sha256 `f73758a2…fbe7`, gated) to the campaign
artifact already GPU-validated on MI210 gfx90a: session #13 three-way golden-vs-op
**1.291e-07 / 1.434e-07** (both seeds), structural gate PASS, CPU 10/10
(`session-w4a8-int-13.log`). The merge does not alter the kernel/wrapper bytes (pure
additions, no upstream overlap). A **fresh rocprof trace of the merged wheel was NOT
run**: it is not cheap (local GPU is RDNA3/gfx1100 `0x744c`, cannot run gfx90a; a cluster
Kueue gpu-test session needs an image push + allocation + monitoring), and the campaign
already ruled a profiler image "disproportionate" (INTEGRATION-REPORT §6j/line 790) in
favor of three-way numeric validation. The merged wheel's op REGISTRATION is proven
in-image (E4); the new Python wiring is proven by the CPU suite + mutation proof (E3).
Kernel EXECUTION evidence carries over from the campaign on sha-identical bytes. A fresh
profile of the merged wheel is a follow-up if the operator wants it.

## E7. Findings register (for the operator)

- **F-A** — GPU method-stack test is vacuous for the scale-install landmine (shares the
  installed scales between op and reference). Addressed by the new independent-expectation
  CPU registration test (E3). The GPU test still validates op-vs-reference numerics.
- **F-B** — upstream lazy platform resolution broke the campaign op gate; harness fix
  applied (E4). Not a seam defect.
- **F-C** — the plan §7 "sha256 gate" UNVERIFIED is RESOLVED: the gate lives in the build
  Dockerfile (`sha256sum … | grep -q f73758a2…`), not in CMake. The CMake comment
  "sha256-gated at build time" refers to the image build gate. No `file(SHA256)` in CMake.
- **F-D** (cosmetic, seam-owned, NOT changed) — stale decision-B residue in the seam's
  own text kept verbatim for merge fidelity: `ops.h`/`_custom_ops.py` comments and
  `_get_priority_backends` docstring still say "M <= 8 … Triton W4A16 fallback", though
  decision B removed the gate/fallback (the experts file docstring is correct). The seam
  branch owns these; flagging for a future cleanup, not editing in the merge.
- **F6/F1** — library policy + mhc race interaction (E5).

## E8. Evidence (durable paths)

- Build logs: `~/.local/share/w4a8-integration-evidence/buildM-05ebd35c43.log` (first,
  gate-fail), `buildM2-05ebd35c43.log` (success, 11/11), `buildM-builder.log`.
- Mutation proof: `~/.local/share/w4a8-integration-evidence/mutation-proof-05ebd35c43.log`.
- Build context + Dockerfile + gate + mutation scripts:
  `~/.cache/tmp/ctx-w4a8-merge-05ebd35c43/` (scratch; the durable logs above are the record).
- Oracle conflict snapshots: `tools/rebase-prep/evidence/seam-merge/oracle-{base,head,seam}.py`
  (committed).
- Campaign GPU numeric validation: `~/.local/share/w4a8-integration-evidence/session-w4a8-int-13.log`.

## E9. Integration status

**The seam is integrated over the rebase-merged tree (Option A).** Merge `05ebd35c43`
descends from both parents; the 4 conflicts are resolved; the §4.1 landmine is fixed and
mutation-proven; the gfx90a wheel builds with the -O3 TU and the op registers; the CPU
seam suite is 11/11. GPU numeric correctness carries over from the campaign on
sha-identical kernel bytes (E6). Nothing pushed; `gfx90a-qwen4`/`main`/remotes untouched.