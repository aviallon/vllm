# REBASE-PREP-REPORT — Qwen4-35B-A3B on the gfx90a campaign base

Branch: `rebase-prep-qwen4-20261208` (LOCAL ONLY — nothing pushed; the Strategy-B
merge is EXECUTED on this prep branch @ `a89afad9a6`, see §5; no protected branch merged)
Campaign base: `gfx90a-rebase-2026-12-01` @ `3b6e3adde6`
Merge-base with upstream: `fe4df3df0e` (2026-10-12, an upstream PR commit — a strict
ancestor point of `upstream/main`, verified `merge-base --is-ancestor` rc=0)
Upstream target: `upstream/main` @ `b624cae81f` (2026-12-08) — **4329 commits** ahead,
**0 merge commits** (fully linear merge-queue history).
Prepared 2026-12-09. Facts verified against repo refs; anything not verified is marked
**UNVERIFIED**. Recon delegated to scout subagents; all numbers below re-checked
against `git merge-tree` output saved in `tools/rebase-prep/evidence/`.

---

## 0. RECOMMENDATION (leads with Strategy B, per the operator pivot)

**Go with Strategy B — merge `upstream/main` INTO the campaign-derived branch
(upstream flows into our branch), resolved area-by-area — NOT a literal linear
rebase of the 151 campaign commits.**

**Direction, explicitly (operator decision 2026-12-09):** the operator said
« il faut le faire dans l'autre sens (merge depuis upstream notre branche) ».
That is the SAME direction this plan already proposed — "merge upstream into
base" and "merge depuis upstream notre branche" are one and the same operation:
our branch is checked out and `upstream/main` is the incoming parent. Exact
commands on the prep branch (working copy; the operator decides the eventual
integration target):

```sh
git checkout rebase-prep-qwen4-20261208
git merge upstream/main        # upstream flows INTO our branch
```

Our branch moves and carries the merge commit (first parent = campaign side);
`upstream/main` is untouched. See §1.5 for the measured proof that direction
does not change resolved content.

The operator asked for « un rebase propre sur les derniers travaux upstream ». The
honest answer on "clean":

- A **literal linear rebase** (replaying all 151 non-merge commits one by one onto
  4329 commits of upstream drift) is **not clean and not realistic**: measured,
  **96 of 151 commits touch at least one file upstream also changed** (101-file
  intersection), so ~96 sequential conflict-resolution rounds against a moving
  target. That is a multi-day marathon with the worst possible error profile.
- A **merge of `upstream/main` INTO our branch** resolves the collision **once,
  per file**: `git merge-tree` simulation (git 2.55, read-only) of HEAD × upstream/main
  gives **152 files touched by both sides → 99 auto-merge cleanly, 53 conflicts**
  (49 content + 4 modify/delete). 53 files is a bounded, enumerable, reviewable
  job — that is what "clean" can mean here.
- The repo **already has precedent** for exactly this: other refs in the fork carry
  `Merge remote-tracking branch 'upstream/main' into …` commits
  (`dcd8d7a4dc`, `84b09492e2`, `a9fb6e0a29`). The campaign history itself is
  merge-shaped (13 merges of `dsv41-*` feature branches), so merging upstream
  into our branch fits
  the repo's history shape; a linear rebase would not.

**Estimated size of the B job**: 53 conflict files, concentrated in
`vllm/model_executor` (19), `vllm/v1` (10), `vllm/models` (5), `vllm/compilation`
(3), plus 12 singles; `vllm/envs.py` is the universal conflict (appears in 10 of
12 campaign areas). The two heaviest campaign areas by overlap are the
int8-fusion/compilation-pass area (19/27 files overlap) and the ROCm-config/
upstream-ports area (38/50); the **megakernel area (2/15) and qwen4_exp (0
campaign commits) are near-clean**. Plus 4 modify/delete conflicts needing an API
check (upstream deleted `csrc/libtorch_stable/{ops.h,torch_bindings.cpp}` and
`kernels/linear/scaled_mm/{cutlass,triton}.py` — whether the campaign calls APIs
those deletions remove is **UNVERIFIED**, it is the first thing the execution plan
checks).

**Strategy A stays prepared on this branch as the fallback** (1 commit, +17 lines
of production code, zero conflicts): if B's 53-file resolution turns into a
marathon, A alone already makes `Qwen4-35B-A3B` resolvable and config-parseable
on the current base (§2, reachability proof PASS).

**Qwen4-35B end-goal under B**: after the merge, the fork gets upstream's *current*
qwen4_exp (96 commits of evolution since the Oct-12 snapshot, including #71659's
`Qwen4MoeForConditionalGeneration` registration) plus upstream's current
transformers pin (`>=5.18.0, <5.27.0`) — the Qwen4 path arrives *with* the rebase,
and the Strategy-A glue becomes redundant (it is a subset of what upstream carries).
The reachability test in §2.3 then re-runs against the merged tree as the acceptance
gate.

---

## 1. Strategy B (PRIMARY): full integration of current upstream/main

### 1.1 What the campaign carries (measured)

163 commits over the merge-base = **151 non-merge + 13 merge** (the 13 merges each
bring only 1–2 tip commits; ~139 commits sit directly on the integration line).
Area map (commit counts / file footprint / overlap with upstream-changed files):

| Area | commits | files | overlap w/ upstream | notes |
|---|---|---|---|---|
| int8-fusion + AR/norm/quant compilation passes | 42 | 27 | **19/27** | `config/vllm.py` (116 up-commits), `envs.py` (71) |
| megakernel (`moe_megakernel.py` + tests) | 36 | 15 | 2/15 | **near-clean** |
| ROCm cfg / upstream-ports (MI210 MoE tables, `_aiter_ops`, backports) | 20 | 50 | **38/50** | `scheduler.py` (72), `_aiter_ops.py` (52) |
| dsv41 model / MLA / indexer | 13 | 24 | 13/24 | |
| dsv41-ar (custom all-reduce csrc, 2stage, TP4) | 12 | 15 | 8/15 | `platforms/rocm.py` (30) |
| triton_attn int8/int4 | 10 | 3 | 3/3 | small files, hot |
| research gates (gate-0 AR harness) | 6 | 11 | 10/11 | `model_runner.py` (96) |
| dsv41-quant (INT8/INT4 requant at load) | 5 | 16 | 11/16 | |
| mhc / engram / numa / qwen4 misc | 7 | 18 | 13 | |

Structural facts that decide the plan:

- **`vllm/models/deepseek_v41/` is largely UPSTREAMED**: 177 upstream commits touch
  it since the merge-base vs only **7** campaign commits (engram×2, mhc×1,
  quant×3, compile×1). The campaign deltas there are small — the merge mostly
  takes upstream's version and re-applies 7 small deltas.
- **The campaign never touched `vllm/models/qwen4_exp/`** (verified: empty log).
  Upstream has 96 commits there. A merge takes upstream's tree wholesale — the
  Qwen4 evolution (including #71659 / `Qwen4MoeForConditionalGeneration`) arrives
  for free under B.
- **`envs.py` is the universal conflict**: 71 upstream commits, 21 campaign
  touches, present in 10 of 12 areas. Expect it to be resolved first and most
  carefully (it is additive on both sides in practice — env flags append).
- Upstream history is fully linear (0 merges in 4329 commits): no octopus
  complications, conflicts are two-way.

### 1.2 Collision surface (measured, `git merge-tree --write-tree HEAD upstream/main`)

- 152 files touched by both sides → **99 auto-merge, 53 conflicts**.
- Conflict grouping: `vllm/model_executor` 19 · `vllm/v1` 10 · `vllm/models` 5 ·
  `vllm/compilation` 3 · `vllm/config` 2 · `tests/kernels` 2 ·
  `csrc/libtorch_stable` 2 · 12 singles (`vllm/utils`, `vllm/transformers_utils`,
  `vllm/third_party`, `vllm/envs.py`, `vllm/_aiter_ops.py`, `tests/v1`,
  `tests/utils_`, `rust/src`, `docs/features`, `benchmarks/kernels`, …).
- **4 modify/delete** (upstream deleted, campaign modified):
  `csrc/libtorch_stable/ops.h`, `csrc/libtorch_stable/torch_bindings.cpp`,
  `vllm/model_executor/kernels/linear/scaled_mm/cutlass.py`,
  `.../scaled_mm/triton.py`. Upstream removed these files outright; whether the
  campaign's calls into them still have a home upstream is **UNVERIFIED** — step 1
  of the execution plan.
- Full conflict list (53 files): `tools/rebase-prep/evidence/conflict-files-clean.txt`;
  raw merge-tree output: `tools/rebase-prep/evidence/merge-tree-full-output.txt`.

### 1.3 Mechanism — what "clean" can and cannot mean

- **Cannot**: a literal `git rebase fe4df3df0e..HEAD` onto upstream/main. 96/151
  commits would each need conflict resolution against 4329 commits of drift;
  worst offenders: `b77a118c15` (12 overlapping files), `102350d21b`
  (prompt_progress — a *duplicate of upstream PR #40371*, guaranteed clash),
  `077d5b0589` (INT8 act_quant fusion pass, 9). Linear history would also destroy
  the 13 feature-branch merges that give the campaign its reviewable shape.
- **Can**: check out OUR branch and `git merge upstream/main` (upstream flows
  into the campaign-derived branch; on the prep working copy:
  `git checkout rebase-prep-qwen4-20261208 && git merge upstream/main`).
  One resolution per file (≤53), the campaign's
  merge topology preserved, upstream's 4329 commits arrive intact. This is the
  fork's own precedent (`Merge remote-tracking branch 'upstream/main'` exists on
  other refs) and matches the skill
  `replaying-a-fork-onto-upstream-in-clusters` (cluster/squash replay when a
  linear shape is demanded — offered as variant B′ below).
- **Variant B′ (if the operator insists on linear)**: replay the campaign as
  ~9 cluster commits (one per area above, squashed) onto upstream/main via
  `git merge --squash` per cluster in the overlap order. Fewer conflict rounds
  than 151, more reviewable than a raw rebase, but loses per-commit attribution.

### 1.4 Execution plan for B (for operator review — NOT started)

0. **Cut a fresh integration branch** from `3b6e3adde6` (never mutate
   `gfx90a-rebase-2026-12-01` in place); work in its own worktree. The prep
   branch `rebase-prep-qwen4-20261208` is the working copy for assessment; the
   operator decides the eventual integration target.
1. **API-survival check on the 4 modify/delete files** (before merging): grep the
   campaign's call sites of `csrc/libtorch_stable` ops and `scaled_mm`
   cutlass/triton; find their upstream replacements (upstream moved scaled_mm
   around — locate the new home). Decide keep-HEAD / take-upstream / port.
2. **Check out the integration branch, then `git merge upstream/main`**
   (direction fixed by the operator: upstream flows INTO our branch — our
   branch moves and carries the merge commit; `upstream/main` is never
   modified). Resolve in this order (cheap+universal first,
   so later resolutions see a stable base):
   a. `vllm/envs.py` + `vllm/config/*` (additive on both sides; ~15 min);
   b. `vllm/models/deepseek_v41/*` (take upstream, re-apply the 7 campaign deltas);
   c. `vllm/model_executor` 19 files (the int8-fusion/quant/AR area — the real
      work; cluster by cluster per §1.1 table);
   d. `vllm/v1` 10 files (scheduler.py: upstream #40371 supersedes the campaign's
      prompt_progress commit — drop the campaign duplicate, verify behaviour);
   e. `csrc/` + `rust/` + tests + docs (mechanical).
3. **Transformers pin**: the merge brings `>=5.18.0, <5.27.0` — take upstream's.
   `Qwen4ExpConfig` exists in both 5.16.1 and 5.18+ (verified against the PyPI
   wheels), so nothing in the Qwen4 path regresses.
4. **Acceptance gates, in order**:
   - `tools/rebase-prep/qwen4_moe_reachability.py` re-run on the merged tree
     (Qwen4-35B config resolves — §2.3);
   - build the gfx90a image (registry path per repo rules — build on the
     workstation, push, never import on the node);
   - campaign kernel smoke: megakernel + int8 fusion + custom-AR unit tests on a
     `gpu-test` Kueue session (the two near-clean areas are the cheap regression
     proof);
   - DSv4.1 prod-model load smoke (the 177-upstream-commit area is where silent
     semantic drift lives — a load + short generation, then the full log read per
     repo doctrine);
   - Qwen4-35B-A3B bf16 smoke-load on a GPU session (weight-name compatibility is
     UNVERIFIED under both strategies — this is the gate that closes it).
5. **Never** merge into `gfx90a`/protected branches without the operator's explicit
   go; the integration branch is reviewed first.

Effort estimate: the 53-file surface is bounded; steps 2a–2b are hours, 2c–2d are
the bulk (days, semantic not textual), step 4 is one GPU window per gate. A clean
B is **tractable**; a *fast* B is not. UNVERIFIED: exact conflict hunk sizes
(merge-tree lists files, not hunks).

### 1.5 Merge direction — measured, and why it does not change the plan

Operator decision (2026-12-09): « merge depuis upstream notre branche » —
upstream flows into our branch. This is the same direction the plan always
proposed (§0 states it explicitly now). Measured facts so a future reader is
not confused by "merge upstream" phrasing:

- merge-base = `fe4df3df0e` (2026-10-12), a strict ancestor of `upstream/main`
  (`git merge-base --is-ancestor` rc=0); upstream/main is **4329 commits ahead,
  0 merge commits** (fully linear merge-queue history).
- `git merge-tree --write-tree 3b6e3adde6 upstream/main` and the reverse order
  produce **different tree OIDs**, but `git diff` between the two trees is
  **exactly symmetric: 47 files, 1083 insertions / 1083 deletions** (re-measured
  on this branch 2026-12-09; representative files: `deepseek_v41/engram.py`,
  `vllm/v1/attention/*`, `benchmarks/kernels/benchmark_moe.py`,
  `tests/kernels/mhc/*`).
- This is **not a resolution disagreement**: it is the `--write-tree` artifact
  where the FIRST parent is "ours", so cleanly-auto-merged files that BOTH
  sides touched get their ours/theirs labels reversed by direction.
  **Resolved content is identical either way.**
- What direction DOES decide: (a) which branch moves and carries the merge
  commit (ours — the campaign-derived branch), and (b) the ours-vs-theirs
  framing while resolving the 53 conflicts ("ours" = campaign side,
  "theirs" = upstream). The conflict count and the area-by-area plan are
  unchanged.

---

## 2. Strategy A (FALLBACK, prepared on this branch): light port

### 2.1 What was established

- Qwen4-35B-A3B support entered upstream via **`937ab3837e` "[Model] Add Qwen4 MoE"
  (PR #71659, 2026-12-03)**: 95 files, +5436/−835. The arch
  `Qwen4MoeForConditionalGeneration` is registered as an **alias of the existing
  `Qwen4ExpForConditionalGeneration`**
  (`upstream/main:vllm/model_executor/models/registry.py:651-654`).
- Our base already contains the whole Qwen4Exp stack (Oct-12 snapshot):
  `vllm/models/qwen4_exp/{amd,nvidia,common}`, the
  `Qwen4ExpForConditionalGenerationConfig` validator
  (`HEAD:vllm/model_executor/models/config.py:910-950`) and the registry entries.
  Missing only the three registration-glue points of #71659.
- A full cherry-pick of #71659 is NOT viable: 14 of its 84 modified files do not
  exist at our base, and 4 intersect campaign changes (worst:
  `qwen_gdn_linear_attn.py` vs campaign `b28c96555b`). The 3 glue points carry
  none of that.
- transformers: base pins `>= 5.16.1, < 5.20.0`
  (`HEAD:requirements/common.txt:10`). **`Qwen4ExpConfig` exists in 5.16.1**
  (verified against the PyPI wheel: `transformers/models/qwen4_exp/
  configuration_qwen4_exp.py`, `model_type = "qwen4_exp"`), so **no transformers
  bump is needed** for the light path. Upstream's bump to `>=5.18.0`
  (`bc6b89ad68`) concerns other shims.
- Field-level check (measured): every key of the real checkpoint's `text_config`
  survives conversion onto `Qwen4ExpTextConfig` (5.16.1) as an attribute —
  `hc_count=4`, `ple_layer_ids=[2]`, `indexer_n_heads=4`, `ngram_size=3`,
  `layer_types=[linear_attention…, qwen_sparse_attention…]` (the base's
  `_QSA_LAYER_TYPES` shim at `amd/model.py:82-84` accepts this spelling),
  `full_attention_interval=4`, `indexer_budget=2048`. The two fields the base
  model code reads that are NOT in the checkpoint (`num_redundant_experts`,
  `use_sequence_parallel_moe`) are derived at runtime / come from
  `parallel_config`, not from the HF config — no gap.

### 2.2 What is prepared on this branch

Commit `45a3e865a5` — "Add Qwen4MoeForConditionalGeneration registration and
config adapter" (4 files, +156 incl. the test tool; production code +17):

- `vllm/model_executor/models/registry.py` (+4): `Qwen4MoeForConditionalGeneration`
  → `vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration` (verbatim #71659).
- `vllm/model_executor/models/config.py` (+1): `MODELS_CONFIG_MAP` entry →
  `Qwen4ExpForConditionalGenerationConfig`.
- `vllm/transformers_utils/config.py` (+12): the `qwen4_moe` → `Qwen4ExpConfig`
  adapter branch (verbatim #71659, same insertion position as upstream).
- `tools/rebase-prep/qwen4_moe_reachability.py` (new): the proof below.
- `tools/rebase-prep/evidence/`: merge-tree outputs backing §1.2 (committed with
  the report).

Deliberately NOT ported: the `tokenizer_mode="qwen4"` wiring (+3 in
`vllm/config/model.py`) — the base has no qwen4 renderer (new #71659 files);
matters only for chat-template rendering, not load-and-run. And #71659's
`amd/ops/qsa.py` FlyDSL scorer (+188), `amd/mtp.py` (±1) and `csrc/qwen4_exp/*.cu`
(perf/feature work; the `.cu` files do not exist at our base at all).

### 2.3 Qwen4-35B-A3B reachability proof — PASS

`tools/rebase-prep/qwen4_moe_reachability.py` (CPU-only, no torch, no weights):

1. **registry**: the arch maps to the registered Qwen4Exp class (source check).
2. **config map**: `MODELS_CONFIG_MAP` entry present.
3. **adapter executes the SHIPPED code**: the test extracts the
   `elif model_type == "qwen4_moe":` branch verbatim from
   `vllm/transformers_utils/config.py` via AST and runs it against the **real**
   `Qwen/Qwen4-35B-A3B` `config.json` (fetched from HF): produces a
   `Qwen4ExpConfig` with `model_type=qwen4_exp`,
   `text.model_type=qwen4_exp_text`, `vision.model_type=qwen4_exp_vision`,
   `hidden_size=2048`, `num_hidden_layers=40`, `hc_count=4`.

Run: `python tools/rebase-prep/qwen4_moe_reachability.py <repo> <config.json>`
(transformers 5.16.1 = the base's minimum pin). Result: **PASS** (2026-12-09).

Proves: the arch resolves and its config parses under the base's transformers
pin — the wiring is complete at config level. Does NOT prove: weight-name
compatibility of the Oct-12 `amd/model.py` loader with the newer checkpoint
(**UNVERIFIED** — needs a real GPU smoke-load), nor runtime QSA/perf paths.

### 2.4 Strategy A verdict

**Tractable, prepared, integration-ready as a fallback.** One commit, +17 lines of
production code, zero interaction with the campaign (which never touched qwen4_exp
or these glue points). If the operator chooses B, this commit is simply
superseded by the merge (its content is a subset of upstream's) — it costs nothing
to keep on the prep branch and documents the minimum path.

---

## 3. Branch state

- `rebase-prep-qwen4-20261208` @ `45a3e865a5` (+ this report commit), based on
  `3b6e3adde6`. Local only. Nothing pushed, no protected branch touched, the
  campaign worktrees/branches untouched (read-only).
- Files added on the branch: `REBASE-PREP-REPORT.md`,
  `tools/rebase-prep/qwen4_moe_reachability.py`,
  `tools/rebase-prep/evidence/{merge-tree-full-output.txt,
  merge-tree-conflicts.txt,conflict-files-clean.txt}`.

## 4. Open items for the operator's decision

1. **B mechanism**: merge upstream INTO our branch (recommended and operator-
   accepted direction, §0/§1.3/§1.5) vs cluster-squash linear
   (B′) vs literal rebase (not recommended — §1.3 numbers).
2. **Go/no-go on B execution** — the plan in §1.4 is ready; step 0 cuts a fresh
   integration branch, the campaign base is never mutated.
3. **Qwen4-35B GPU smoke-load** (closes the UNVERIFIED weight-compatibility item)
   — one `gpu-test` Kueue session, either before or after B; under B it should run
   on the merged tree.

---

## 5. MERGE-EXECUTED (2026-12-09, operator « Go sur tout »)

**Merge commit: `a89afad9a6bdf240ecffd58a24cb82ffe6e841a0`** on
`rebase-prep-qwen4-20261208`. Parents: `11903fab15` (campaign prep base, first
parent) + `b624cae81f` (`upstream/main`, second parent). Direction as decided:
upstream flowed INTO our branch; `upstream/main` and every protected branch /
worktree untouched; nothing pushed, no tag. GPG-signed (good), trailer
`Assisted-by: qwen/qwen4-max`. Executed with `git merge --no-ff --no-commit
upstream/main`, resolved area-by-area, then committed.

**Collision surface matched the prediction exactly:** 152 files touched both
sides → 99 auto-merged clean, **53 conflicts** (49 content + 4 modify/delete).
0 unmerged paths remain; 0 conflict markers anywhere in the tree.

### 5.1 The 4 modify/delete conflicts — API-survival check then port

Upstream deleted the files outright; the campaign deltas were ported to the new
home (campaign wins on its own dependencies), not dropped:

| deleted file | upstream move | resolution |
|---|---|---|
| `csrc/libtorch_stable/ops.h` | d79b52b182 consolidated headers into `csrc/ops.h` | take deletion; port `gate0_ring_len`/`gate0_ar_stats` decls to `csrc/ops.h` |
| `csrc/libtorch_stable/torch_bindings.cpp` | bindings consolidated into `csrc/torch_bindings.cpp` | take deletion; port the 2 `custom_ar.def` + 2 `custom_ar.impl` gate0 lines |
| `kernels/linear/scaled_mm/cutlass.py` | 70d00f8b31 split scaled_mm → fp8/ + int8/ | take deletion; port `input_quant_key` + QuantizedActivation consumption to `int8/cutlass.py` |
| `kernels/linear/scaled_mm/triton.py` | same split | take deletion; port `fused_quant_eligible` + fused-quant path + QA to `int8/triton.py` |

The gate0 *implementation* rode upstream's rename `libtorch_stable/custom_all_reduce.cu
→ csrc/custom_all_reduce.cu` automatically (verified present). The campaign's
`scaled_mm/aiter.py` int8 delta was likewise ported to `int8/aiter.py`. No
campaign-only file imports the deleted `scaled_mm` package (verified).

### 5.2 Content-conflict resolution log (49 files, by area)

Policy: **ours** = campaign, **theirs** = upstream, **merge** = both intents kept.

**envs / config (6):**
- `envs.py` — merge: all 28 campaign flags kept (both annotation + lambda sections);
  drop `VLLM_USE_V2_MODEL_RUNNER` (upstream removed it; all 6 consumers gone in merged tree).
- `config/kernel.py` — merge: campaign `finalize_ar` + upstream `rdna3_int4_int8` doc entries.
- `config/quantization.py` — merge: campaign `kInt4Static64/128` + upstream `kInt4Static32Asym/kInt8*32Sym`; both QUANT_KEY_NAMES entries + upstream `_WEIGHT_QUANT_KEY_NAMES`.
- `transformers_utils/config.py` — theirs: qwen4_moe adapter auto-merged identical; take upstream's new thinker/inkling/moss elif branches.
- `model_executor/models/config.py` — theirs: upstream consolidated Qwen4Exp config classes (only `Qwen4ExpForConditionalGenerationConfig` remains); Qwen4Moe entry identical both sides.
- `models/deepseek_v4/cpu/cpu_mla.py` — merge: keep both `logits_row_width` + `fused_mqa_topk_eligible` params.

**models (4):**
- `deepseek_v41/amd/model.py` — merge: `fuse_seam_norm = HAS_MHC_FUSED_SEAM_NORM OR HAS_AITER_...`; keep all upstream mega-MHC/akr/mono machinery.
- `deepseek_v41/common/engram.py` — merge: keep campaign shm-reclaim helpers AND upstream `describe_error/gather_errors/_shm_shortfall/_allow_any_numa_node`; reclaim folded into `_shm_shortfall`; campaign `_cuda_error_text` + upstream finalizer.
- `deepseek_v41/quant_config.py` — merge: campaign int4/dense-int8 requant + upstream `_mxfp8_linear_method_cls`/`_mxfp4_moe_method` factories.
- `glm5next/amd/sparse_indexer.py` — merge: campaign streaming-topk → upstream aiter-topk → `_C` fallback nest.

**model_executor (17):**
- `layers/mhc.py` — merge: campaign Triton seam dispatch FIRST, upstream aiter/mega seam second; both flags; restored upstream `_has_aiter_mhc_fused_post_pre_delayed_rms_norm` helper (auto-merge had dropped it).
- `kernels/mhc/__init__.py` — merge: upstream explicit imports + campaign `fused_seam` exports.
- `kernels/mhc/branch_stats.py` — added `aiter_fused_seam` branch (campaign file).
- `compilation/passes/fusion/act_quant_fusion.py` — ours: keep int8 silu-quant import (used); drop unused init_logger.
- `compilation/passes/fusion/allreduce_rms_fusion.py` — merge: upstream Gemma patterns + campaign 3-way-owner guard.
- `compilation/passes/fusion/matcher_utils.py` — merge: upstream `group_shape` arg + campaign schema-indexed `functionalized_mutable_args` (scale-immutable safe).
- `kernels/linear/fp8/aiter.py` — theirs (rename-paired; campaign int8 delta ported to int8/aiter.py).
- `layers/fused_moe/experts/triton_moe.py` — merge: campaign int8 SiLU-quant arm + upstream fp8 per-token arm.
- `layers/fused_moe/experts/rocm_aiter_moe.py` — merge: upstream per-scheme subclasses + new `AiterInt8Experts` (campaign int8); int8 dispatch ported to `derive_aiter_quant_type`.
- `layers/fused_moe/oracle/int_wna16.py` — merge: TRITON+FINALIZE_AR+RDNA3_INT4_INT8 union.
- `layers/fused_moe/oracle/int8.py` — campaign AITER backend → `AiterInt8Experts`.
- `layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py` — merge: campaign gfx90a exclusion + upstream has_shared_expert_gate body.
- `layers/fused_moe/router/fused_topk_router.py` — theirs: upstream CDNA3/4 gate subsumes campaign gfx90a exclusion.
- `layers/fused_moe/router/gate_linear.py` — merge: campaign tier-4b GEMV + upstream tier-4 bf16x3/tier-6 cuBLAS; upstream `refill_derived`.
- `layers/fused_moe/router/rocm_fp32_router_gemm.py` — merge (arch-aware): gfx90a tuned shapes/`_pick_launch_config` + upstream gfx950 swept config + gfx1250 aiter tgemm + EVEN_K kernel.
- `layers/quantization/compressed_tensors/triton_scaled_mm.py` — merge: campaign `_choose_tile_shape` (BM=16/skinny-N) + fused-quant machinery + upstream azp kernel/args.
- `layers/quantization/mxfp4.py` — merge: upstream activation_key/requant-source + campaign k3-situ-int4-gfx942; RESTORED `_setup_kernel_k3_situ_gfx942` + helpers (auto-merge dropped them).
- `layers/quantization/online/base.py` — merge: campaign MXFP4-int4 guard + upstream hadamard/NVFP4; **layer-aware int8 dispatch** (see 5.3).
- `layers/quantization/online/int8.py` — merge: campaign `Int8PtpcOnlineLinearMethod` + upstream lm_head methods (imports union).
- `layers/sparse_attn_indexer.py` — merge: keep gfx90a+gfx950 arch imports (used).
- `layers/utils.py` — merge: upstream skinny restructure + campaign gfx90a n=5 exclusion + unit-output reduction + gfx1250 K%256 guard.

**v1 (10):**
- `attention/backends/mla/indexer.py` — merge: both chunk-planning concerns (campaign `logits_row_width` re-plan + upstream `fused_mqa_topk_eligible`); reconstructed plan() loop.
- `attention/backends/mla/rocm_paged_mxfp4_indexer.py` — merge: both params.
- `attention/backends/triton_attn.py` — merge: campaign gfx90a 32-seg tuning + upstream CDNA3 64-seg/spec-decode scratch.
- `attention/ops/rocm_aiter_mla_sparse.py` — merge: gfx90a indexer path + upstream mxfp4/PCP/RDNA/gfx1250; insert gate admits NORMAL/c4a/v41_tiled.
- `attention/ops/triton_unified_attention.py` — merge: campaign C3-int8 + launch log + upstream B200/B70/XPU/gfx1201 tile tuning + kv_tile_alignment.
- `core/sched/scheduler.py` — merge: campaign `return_progress` emission + upstream logprob-row bookkeeping (progress is fork-only; upstream has no equivalent).
- `engine/async_llm.py` — merge: campaign retry-after + upstream rejection recording.
- `engine/output_processor.py` — merge: campaign progress counters + upstream `observe_prefill`/num_cached_tokens params/child discard.
- `sample/ops/topk_topp_sampler.py` — theirs: upstream removed the aiter sampler class entirely (Triton/flashinfer arch); campaign gfx90a exclusion moot.
- `worker/gpu/async_utils.py` — merge: imports union (removed unused Iterator).

**csrc / rust / tests / docs / benchmarks (6):**
- `csrc/ops.h`, `csrc/torch_bindings.cpp` — gate0 port targets (see 5.1).
- `rust/src/cmd/src/cli/unsupported.rs` — ours: campaign compat arg fields (no duplicates).
- `tests/kernels/test_rocm_fp32_router_gemm.py` — ours: dtype-message order matches code.
- `tests/kernels/mhc/test_mhc_kernels.py` — union: upstream base + 6 campaign fused_seam tests + imports (see 5.3).
- `tests/utils_/test_numa_utils.py` — union: upstream base + 14 campaign NUMA tests + `_TP4_DP2_NODES` (see 5.3).
- `tests/v1/engine/test_admission_control.py` — merge: json+logging imports.
- `docs/features/quantization/online.md` — merge: upstream NVFP4/MoE requant docs + campaign MXFP4→int4 section.
- `benchmarks/kernels/benchmark_moe.py` — merge: campaign int8 W8A16/W8A8 + upstream per_act_token_quant + both Ray device fixes.

### 5.3 Decisions the operator MUST review before integrating

These are genuine semantic merges (not take-one-side); each preserves both
intents but picks a behavior the operator should confirm on hardware:

1. **online int8 `kInt8StaticChannelSym`** (`online/base.py`): one QuantKey, two
   schemes — campaign W8A8 `Int8PtpcOnlineLinearMethod` for general linear vs
   upstream weight-only `Int8PerChannelLMHeadMethod` for lm_head. Resolved with a
   layer-aware dispatch (lm_head → weight-only, else W8A8). Confirm this is the
   intended lm_head scheme on gfx90a.
2. **mHC seam dispatch order** (`layers/mhc.py`): campaign Triton seam runs FIRST;
   upstream aiter/mega seam only when the campaign seam is off (`VLLM_MHC_FUSED_SEAM=0`)
   or shape-unsupported. On gfx950 this means the campaign seam shadows upstream's
   mega-MHC unless disabled. Per doctrine "proven-used becomes default"; confirm.
3. **`rocm_fp32_router_gemm.py`** arch split: gfx90a keeps the campaign tuned-shape
   set + `_pick_launch_config`; gfx950 uses upstream's swept config; gfx1250 aiter.
   The campaign shape-set gate now applies only on CDNA2.
4. **`layers/utils.py`** n=5 wvSplitK exclusion scoped to gfx90a (campaign measurement);
   upstream keeps n<=5 elsewhere. Unit-output reduction kept after the skinny block.
5. **`indexer.py` / `rocm_aiter_mla_sparse.py`** chunk-plan + insert-gate
   reconstructions: both planning concerns coexist; the insert gate now admits
   NORMAL/c4a/v41_tiled. Logic mirrors upstream's loop; needs a GPU correctness run.
6. **`triton_unified_attention.py`** tile tuning: campaign C3-int8 (gfx90a) is an
   elif after upstream's tuned_large_head (sm100/XPU); gfx1201 RDNA override kept.
7. **Test-suite unions** (mhc, numa): upstream base + campaign-unique tests. The
   appended campaign tests (fork-refusal, fused-seam return contract, TP4xDP2 binding)
   assert behavior upstream may have rewritten — they need a test-run to confirm
   they still discriminate; some may need updating to upstream's new NUMA machinery.

### 5.4 Verification results (post-merge tree)

Full detail: `tools/rebase-prep/evidence/merge-exec/VERIFICATION.md`.

- **Conflict markers:** 0 across vllm/tests/csrc/rust/benchmarks/docs.
- **Syntax:** 5630/5630 staged Python files compile (0 failures); 53/53 resolved
  files compile. (One gate_linear.py try/except indentation error found + fixed.)
- **Undefined names (pyflakes, 48 resolved files):** 0. 14 unused-import warnings,
  all pre-existing deliberate probes/noqa except one (async_utils Iterator) removed.
- **Qwen4-35B-A3B reachability: PASS** — re-ran `qwen4_moe_reachability.py` with
  transformers 5.16.1 + the real `Qwen/Qwen4-35B-A3B` config.json: registry +
  MODELS_CONFIG_MAP + shipped adapter → Qwen4ExpConfig (hidden_size=2048,
  num_hidden_layers=40, hc_count=4). Strategy-A glue survived (subset of #71659).
- **Campaign survival: 41/41** symbol/file spot-checks present (megakernel, mHC
  fused seam, gate0 AR, int8 fusion, MXFP4/online-int8 requant, gfx90a
  router/attention/indexer, return_progress, retry-after, numa, engram reclaim,
  qwen4 glue). qwen4_exp upstream tree arrived (80 .py files). 28 campaign envs flags.

### 5.5 Build-risk flags / UNVERIFIED (needs the GPU gates of §1.4 step 4)

- No full compile/GPU run here (no CUDA/ROCm toolchain, no torch in the lint env).
  Proven gates are syntax + undefined-name + config reachability. **Kernel numerics
  and end-to-end serving are UNVERIFIED.**
- Before integrating to a protected branch, run: gfx90a image build (registry path);
  megakernel + int8-fusion + custom-AR unit tests; DSv4.1 prod load+generation smoke;
  Qwen4-35B-A3B bf16 smoke-load (closes the weight-name compatibility item);
  the mhc/numa test suites (confirm the appended campaign tests still discriminate).
- The semantic decisions in §5.3 (esp. online-int8 lm_head scheme, mHC seam order,
  indexer/insert-gate reconstructions) are the items to confirm on hardware.

### 5.6 Branch state

`rebase-prep-qwen4-20261208` @ `a89afad9a6` (merge) — local only, nothing pushed,
no protected branch/worktree touched, no tag. Evidence under
`tools/rebase-prep/evidence/merge-exec/` (resolution diffs, conflict extracts,
verification scripts, VERIFICATION.md, the Qwen4 config). Bulky full-file
extracts (*-ours.py/*-theirs.py) left untracked as reproducible scratch
(`git show HEAD:<path>` / `git show upstream/main:<path>`).