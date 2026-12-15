# PORT-MAP — cutting the gfx90a work into features for `release/v0.35.0+justai1`

Fork-specific document, like `docs/BRANCHING.md`. It answers one question: **what
has to be re-applied on `v0.35.0` to serve Qwen4-35B-A3B W4A8 the way
`justai150` serves it, and what does each piece cost against that tag?**

Written 2026-12-15, read-only against the rest of the tree. Every conflict number
below is **measured** by cherry-picking the feature's own commits onto a throwaway
worktree at `v0.35.0` (see §2). The throwaway worktree has been removed; the
measurement is reproducible with the recipe in §2.4.

---

## 1. The base is not what it looks like

`git diff b624cae81f...gfx90a` is the fork's work: **124 files under `vllm/`,
+18 152/−365**, on top of upstream `main` @ `b624cae81f` (2026-12-08). But:

* `v0.35.0` (`4cc0dd4cb9`, 2026-12-07) is **not an ancestor** of `b624cae81f`.
  The tag sits on the release branch, which carries 23 cherry-picks absent from
  main and **lacks 581 main commits** (`git rev-list --count v0.35.0..b624cae81f`).
* So the fork's changes were authored against code that is up to a week newer
  than the tag. Between the two trees, `git diff --name-only v0.35.0
  b624cae81f | wc -l` = **2 524 files**.
* Of the **127** files the fork touches that already exist in `v0.35.0`, **76
  were also changed by upstream in that window** (`file_status.json`,
  `upstream_churned`). Those 76 are where every conflict below comes from; the
  other 51 merge cleanly by construction.

This is the single most useful number in this document: **the port is not a
conflict-free replay of 8 days of work — it is a replay across a divergence of
581 commits.**

### 1.1 The prerequisite nobody listed: `v0.35.0` cannot load the prod checkpoint

The served checkpoint declares

```
"architectures": ["Qwen4MoeForConditionalGeneration"],
"model_type": "qwen4_moe",
```

(`/srv/models/Qwen4-35B-A3B-W4A8/config.json`, read on aragorn 2026-12-15. The
directory ships `encoding_qwen4.py`, `processing_qwen4.py`,
`tokenization_qwen4.py`, `qwen4_detector.py` — **no modelling file**, so
`--trust-remote-code` cannot supply the class.)

`v0.35.0`'s registry has no such architecture
(`git show v0.35.0:vllm/model_executor/models/registry.py | grep Qwen4` →
`Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration`, `Qwen4ExpMTP`, and
nothing else), and `vllm/transformers_utils/config.py` has no `qwen4_moe`
branch. The alias arrives with upstream **`937ab3837e` "[Model] Add Qwen4 MoE
(#71659)"** (2026-12-05), which is in `main` and not in the tag.

Measured on `v0.35.0`: that commit cherry-picks with **5 conflicted files, all
in `rust/`** (`rust/src/chat/src/backend/hf.rs`, `…/lib.rs`,
`…/renderer/selection.rs`, `rust/src/cmd/src/cli/tests.rs`,
`rust/src/parser/src/tool/qwen_coder.rs`) and 17 files auto-merged — the Python
side (registry, `models/config.py`, `transformers_utils/config.py`) is clean.
The fork's own 17-line adapter (`45a3e865a5`: registry entry + config map +
`qwen4_moe` branch) is net-zero against `b624cae81f` because upstream's version
won, but it is exactly what `v0.35.0` lacks.

**Milestone 1 therefore has a dependency that is not a feature branch of ours:
upstream `937ab3837e` (or our 17-line adapter) must land first.** The Rust half
of it is also what gives the Rust frontend its `qwen4` renderer/parsers, which
prod enables (`--reasoning-parser qwen4 --tool-call-parser qwen4`).

---

## 2. How the numbers were measured

### 2.1 Partitions

* A **feature** is an ordered list of the fork's own commits
  (`b624cae81f..gfx90a`, 431 non-merge commits). Commit → feature by subject
  cue first, then by the feature that owns the most changed lines. The rule
  table, the probe and its outputs are committed under `docs/port-map/`
  (`classify.py`, `probe.py`, `features.json`, `measure-*.json`,
  `file_status.json`; see `docs/port-map/README.md`).
* Files and `+/-` are the final diff restricted to each feature's **code**
  paths (`vllm/`, `csrc/`, `cmake/`, `rust/`, `tests/`, `CMakeLists.txt`,
  `setup.py`, `pyproject.toml`). The fork's diff touches 1 234 paths: 1 107 are
  new files, 127 modify a file that already exists in `b624cae81f`. 1 110 of
  those 1 234 live outside `vllm/` (`research/`, `tools/`, the reports) — **not
  release content**, deliberately excluded; they stay on `gfx90a`.

### 2.2 The probe

Worktree at `v0.35.0` (`git worktree add … probe-portmap v0.35.0`), then for each
feature, in stack order, `git cherry-pick -x <commit>` oldest-first. A
conflicted pick is recorded, resolved with `git checkout --theirs` on the
conflicted paths (keep **our** version of the file) and continued, so the next
feature stays measurable. Two runs: **stacked** (parents applied first) and
**standalone** (fresh `v0.35.0` per feature).

The resolution is mechanical and it has one known bias: once a feature has
rewritten a file, a later feature touching the same file merges cleanly instead
of conflicting. The overlap is bounded — **25 code files are owned by more than
one feature** (listed in §6) — and the standalone column is given so the bias is
visible: e.g. `feat/perf/dense-path-n` shows 5 conflicted commits stacked
against 6 standalone.

### 2.3 The four gates milestone 1 must still pass

Nothing in this document proves the port *works*; it prices the merge. The
numerics / census / degenerescence / aiperf gates are §7.

### 2.4 Reproduce

```bash
git worktree add ~/Programing/Pro/vllm-meta/vllm.worktrees/probe-portmap v0.35.0
python3 docs/port-map/probe.py stack        # -> measure-stack.json
python3 docs/port-map/probe.py standalone   # -> measure-standalone.json
python3 docs/port-map/report.py             # the table in §3, the lists in §6
git worktree remove ~/Programing/Pro/vllm-meta/vllm.worktrees/probe-portmap
```

For a single feature by hand, in that worktree:

```bash
git cherry-pick -x <the feature's commits, oldest first, from features.json>
git diff --name-only --diff-filter=U        # the conflicted files
git cherry-pick --abort
```

---

## 3. The features

Order column = recommended integration order (§4). "Conflicts" = cherry-picked
commits that stopped, of the feature's commits. Files = the code files with the
fork's `+/-`. Full conflicted-file lists: §6.

| feature | commits | files | +/- | what it does (one line) | order | depends_on | stopped picks (stacked) | stopped picks (alone) |
|---|---|---|---|---|---|---|---|---|
| `feat/moe/w4a8-hip-gfx90a` | 32 | 16 | +9879/−64 | the gfx90a W4A8 int8 MoE: vendored HIP kernel (`moe_w4a8_gfx90a.cu` 648 l. + `_kernel.hip` 6 625 l.), `Gfx90aW4A8Int8Experts`, the C++ bindings and the build hook. Carries W1 (fused casts/schedule in the seam) and the batch-8 MoE prep. | 40 | — | 9 / 32 (10 files) | 9 / 32 (10 files) |
| `feat/quant/w4a8-oracle` | 3 | 5 | +633/−48 | the oracle side of the same kernel: `w4a8_weight_layout()` (v1/v2/v5 + pad, `VLLM_W4A8_WEIGHT_LAYOUT`), the gfx90a selection, and the compressed-tensors method that loads the packed buffer. | 50 | `feat/moe/w4a8-hip-gfx90a` | 1 / 3 (3 files) | 2 / 3 (2 files) |
| `feat/perf/dense-path-n` | 13 | 11 | +3578/−34 | vendored dense bf16 MFMA kernel for n=6..8 (`dense_gemm_bf16_gfx90a*`, 2 283 l.), `VLLM_ROCM_DENSE_GEMM_PATH_N`, the per-stream split-K workspace (the race at c≥6), the unit-output reduction and the `lm_head` guard. | 60 | — | 5 / 13 (4 files) | 6 / 13 (9 files) |
| `feat/perf/hc-ar-fused-seam` | 14 | 14 | +2626/−40 | Qwen4's hyperconnection seam: `hc_ar.py` (488 l.), `kernels/mhc/fused_seam.py` (526 l.), `layers/mhc.py` — fuses the attention projection's all-reduce into the HC combine + grouped RMSNorm (`VLLM_HC_AR_FUSION`, default on). | 70 | — | 5 / 14 (8 files) | 6 / 14 (8 files) |
| `feat/perf/moe-triton-chain` | 7 | 16 | +1622/−52 | the Triton MoE chain around the kernel: W2 shared-expert row gate (`_fused_rowgate_sigmoid_mul_kernel`, `VLLM_ROWGATE_FUSION`), W3 row-wise router top-k (`csrc/moe/topk_softmax_kernels.cu` `selectTopkRow`), the router files `qwen3_moe.py` reaches. | 80 | `feat/moe/w4a8-hip-gfx90a` | 6 / 7 (9 files) | 7 / 7 (11 files) |
| `feat/ar/gfx90a-custom-ar` | 4 | 6 | +414/−20 | the custom all-reduce on gfx90a: allowlist, CDNA2 system-scope release/acquire barriers, `VLLM_CUSTOM_ALLREDUCE_ALGO=2stage` reaching the C++ dispatch. Split out of `feat/ar/fused-ar-norm-quant` — this half is on the prod step (SERVING-PROFILE §4), the int8 3-way kernel is not. | 85 | `feat/build/gfx90a-enablement` | 1 / 4 (0 files) | same |
| `feat/build/gfx90a-enablement` | 6 | 4 | +31/−2 | boot-path enablement of the other gfx90a accelerators: safer AITER paths (`_aiter_ops.py`, GDN `fused_recurrent` num_warps), quick-reduce fp16-overflow register. | 90 | — | 1 / 6 (1 files) | 1 / 6 (1 files) |
| `feat/build/rust-frontend` | 3 | 7 | +227/−0 | the Rust OpenAI frontend: the two appended `EngineCoreOutput` fields and the `vllm-rs` wire (`VLLM_USE_RUST_FRONTEND=1`). Every pick conflicts: the Rust tree moved under `v0.35.0`. | 100 | — | 2 / 3 (5 files) | 2 / 3 (6 files) |
| `feat/build/prompt-progress` | 2 | 12 | +397/−7 | `prompt_progress` streaming + `--enable-prompt-tokens-details` (upstream PR #40371 hardened): the billing-visible cached-token count. | 110 | — | 1 / 2 (2 files) | 1 / 2 (2 files) |
| `feat/build/qwen4-parser` | 2 | 3 | +275/−1 | `--reasoning-parser qwen4` / `--tool-call-parser qwen4` agreement between the serving paths (`parser/abstract_parser.py`, `parser/engine/parser_engine.py`). | 120 | — | 0 / 2 (0 files) | 0 / 2 (0 files) |
| `feat/build/overload-retry-after` | 4 | 18 | +686/−36 | `--retry-after-on-overload`, admission control (`v1/engine/admission_control.py`, 148 l.) and the 429/Retry-After surface. | 130 | — | 1 / 4 (3 files) | 1 / 4 (3 files) |
| `feat/moe/plugin-hooks` **(plugin)** | 8 | 16 | +1851/−76 | the three registration hooks the out-of-tree plugin needs: `register_oot_moe_backend` (`platforms/interface.py`), `register_oot_aiter_gate` (`_aiter_ops.py`), `weight_contract.py` + the router files that ask the gate. Inert without the plugin. | 140 | — | 4 / 8 (7 files) | 5 / 8 (7 files) |
| `feat/moe/mi210-config-tables` **(plugin)** | 14 | 7 | +849/−0 | six tuned `AMD_Instinct_MI210` fused-MoE tables (int8 w8a8 + bf16, E=128/N=512, E=256/N=256, E=256/N=512) and the int8-oracle opening to the AITER CK grouped backend. | 150 | — | 4 / 14 (3 files) | 4 / 14 (3 files) |
| `feat/perf/moe-megakernel` **(plugin)** | 72 | 15 | +14110/−0 | the megakernel line: `moe_megakernel*.py` (5 046 l.), INC-A..D, the M-indexed tile tables — `VLLM_MOE_MEGAKERNEL` default off, never enabled by the prod arm. | 200 | — | 7 / 72 (13 files) | 8 / 72 (13 files) |
| `feat/perf/moe-finalize-ar` **(plugin)** | 8 | 7 | +2976/−7 | `moe_finalize_ar` + kernels (1 387 l.): one collective for the routed and shared all-reduces instead of two. | 210 | — | 1 / 8 (2 files) | 1 / 8 (2 files) |
| `feat/quant/w8a8-inductor-fusions` **(plugin)** | 54 | 19 | +2718/−42 | Inductor int8 norm→quant / act-quant motif fusion, `matcher_utils`, `normalize_auto_functionalized`, `triton_scaled_mm` (586 l.), `int8_utils` — the W8A8 lineage; `VLLM_FUSE_INT8_QUANT` ships off. | 220 | — | 12 / 54 (12 files) | 11 / 54 (12 files) |
| `feat/ar/ar-norm-quant-3way` **(plugin)** | 43 | 19 | +4130/−53 | the 3-way Triton AR+add-RMSNorm+per-token-int8-quant kernel (1 021 l.) and its Inductor pass, plus the `VLLM_AR_*` spin/duty probes. Measured as the **unsplit** `feat/ar/fused-ar-norm-quant`; the gfx90a custom-AR commits belong to the row above. | 230 | — | 12 / 43 (13 files) | 12 / 43 (13 files) |
| `feat/attn/triton-unified-int8` **(plugin)** | 20 | 3 | +718/−5 | int8 KV / int8 QK^T Triton attention (`triton_unified_attention.py`, `triton_attn.py`): DSV4.1 decode/prefill. | 240 | — | 4 / 20 (2 files) | 5 / 20 (3 files) |
| `feat/attn/dsv41-indexer` **(plugin)** | 9 | 16 | +3378/−115 | DSV4.1/GLM5.2 sparse indexer: streaming prefill top-k, `dsv41_int8_wo_a_bmm`, AITER MLA sparse split-K. | 250 | — | 3 / 9 (8 files) | 3 / 9 (7 files) |
| `feat/quant/dsv41-requant` **(plugin)** | 9 | 20 | +4334/−45 | load-time requantisation (mxfp4→int4 W4A16, fp8→int8 PTPC), `quantization/online/int8`, DSV4.1 engram/quant config. | 260 | — | 5 / 9 (6 files) | 5 / 9 (7 files) |
| `feat/moe/qwen4-model-registration` **(parked)** | 1 | 3 | +0/−0 | Qwen4 MoE registry + config adapter — net zero, upstream `937ab3837e` has it | — | — | 1 / 1 | 1 / 1 |

### 3.1 The one feature that ports nothing

`feat/moe/qwen4-model-registration` (`45a3e865a5`, registry + config adapter):
**net +0/−0** in the final tree — upstream `937ab3837e` has the same content, so
this branch is a **`parking/` candidate**, not a feature. Its 17 lines are only
relevant if the release does *not* take `937ab3837e` (§1.1).

### 3.2 The candidate manifest

`docs/branches.portmap.yaml`, beside this file, is the same content in the
format `scripts/branch_manifest.py` validates. It was loaded with that very
module (`bm.load(...)` → 21 branches, `.git/machete` layout rendered) and every
declared `tests:` path was checked to exist on `gfx90a`.

Shape: the 11 M1 entries are `status: blocked` (none of those branches exists
under its new name yet); the 10 out-of-release entries are `parking/<slug>,
status: parked` with an `epitaph` saying why they are not this release. Orders
are the ones in §4, so the file can be pasted entry by entry rather than
swapped in.

Four renames are unavoidable and cheap, and the file's header lists them all:
the three old-name branches (`feat/plugin-hooks`, `feat/moe-weight-contract-v1`,
`feat/plugin-topk-gate`, `gfx90a-rust-frontend`, `gfx90a-toolcall-reasoning`,
`dense-pathn-integration-v1`, `pathn-per-stream-workspace`,
`w4a8-fuse-chain-v1`, `w4a8-fuse-casts-v1`, `w4a8-bm1-integration-v1`) are
folded into the new names — the manifest's rule is that a branch is never
renamed to express order or status, but the *name scheme* is the manifest's
subject, and these ten never entered a release.

One dependency is declared that is **not** a feature branch and must be handled
before the file becomes true: `feat/build/rust-frontend` needs upstream
`937ab3837e` for its `qwen4` renderer (§1.1). The manifest has no way to name an
upstream commit as a dependency; that is Q1.

---

## 4. Recommended stack

`order` ascends. `depends_on` is what the gate must test as a pair; everything
else is independent enough to be measured alone.

```
--- the Qwen4 path, in integration order ---
 40  feat/moe/w4a8-hip-gfx90a
 50  feat/quant/w4a8-oracle
 60  feat/perf/dense-path-n
 70  feat/perf/hc-ar-fused-seam
 80  feat/perf/moe-triton-chain
 85  feat/ar/gfx90a-custom-ar
 90  feat/build/gfx90a-enablement
100  feat/build/rust-frontend
110  feat/build/prompt-progress
120  feat/build/qwen4-parser
130  feat/build/overload-retry-after
--- out of the Qwen4 release: dedicated plugins ---
140  feat/moe/plugin-hooks
150  feat/moe/mi210-config-tables
200  feat/perf/moe-megakernel
210  feat/perf/moe-finalize-ar
220  feat/quant/w8a8-inductor-fusions
230  feat/ar/ar-norm-quant-3way
240  feat/attn/triton-unified-int8
250  feat/attn/dsv41-indexer
260  feat/quant/dsv41-requant
```

Dependency edges inside M1: `w4a8-oracle → w4a8-hip-gfx90a` (the oracle names the experts class), `moe-triton-chain → w4a8-hip-gfx90a` (the chain dispatches into the modular kernel the experts class fills), `gfx90a-custom-ar → gfx90a-enablement` (both edit `vllm/platforms/rocm.py` and `_aiter_ops.py`/`quick_all_reduce.py`). Everything else merges on `v0.35.0` alone.

### 4.1 What is deliberately **not** in the Qwen4 release

Each of these is a **dedicated plugin**, not a release feature:

| feature | why it is not in the Qwen4 release |
|---|---|
| `feat/perf/moe-megakernel` | 72 commits, 15 code files, `moe_megakernel*.py` — `VLLM_MOE_MEGAKERNEL` default **off**; the prod arm never enables it (no `VLLM_MOE_MEGAKERNEL*` in `aragorn/helmfile/values/vllm-qwen4-w4a8.yaml` nor in the chart's two base layers). It is the DSV4.1/Qwen3.8 megakernel line. |
| `feat/perf/moe-finalize-ar` | fused routed+shared all-reduce finalize (`moe_finalize_ar*.py`); the prod step's AR is `cross_device_reduce_1stage` (SERVING-PROFILE §2), not this op. |
| `feat/quant/w8a8-inductor-fusions` | 54 commits of Inductor int8 norm→quant fusion + `triton_scaled_mm`; the Qwen4 dense linears are **bf16** (SERVING-PROFILE §3), and `VLLM_FUSE_INT8_QUANT` ships **off** (`985e8528ca`). |
| `feat/ar/ar-norm-quant-3way` | the int8 3-way AR+add-RMSNorm+per-token-quant kernel + the `VLLM_AR_*` probes. It is the *other* half of the measured `feat/ar/fused-ar-norm-quant`: the four gfx90a custom-AR commits of that feature are **in** the release as `feat/ar/gfx90a-custom-ar` — see §4.2. |
| `feat/attn/triton-unified-int8` | int8 KV / QK^T Triton attention for DSV4.1 (`triton_unified_attention.py`, `triton_attn.py`); Qwen4's sparse attention comes from AITER (`_qsa_sparse_paged_gqa_splitk`). |
| `feat/attn/dsv41-indexer` | DSV4.1/GLM5.2 sparse indexer (`indexer_prefill_topk`, `dsv41_int8_wo_a_bmm`, `rocm_aiter_mla_sparse`). |
| `feat/quant/dsv41-requant` | mxfp4→int4 / fp8→int8 load-time requantisation, `deepseek_v41/*` engram, `online/int8`. |

### 4.2 Two features that must be **split** before integration

1. **`feat/ar/fused-ar-norm-quant` is two features.** Its commits mix
   (a) *gfx90a enablement* — `f2879d92d1` custom/quick all-reduce allowlist
   (`vllm/distributed/device_communicators/quick_all_reduce.py`,
   `vllm/platforms/rocm.py`), `8f07fa188f` CDNA2 system-scope barriers
   (`csrc/custom_all_reduce.cuh`, `csrc/custom_collective_common.cuh`),
   `993756e112` and `e7ef0ee2a1` — which the prod step **needs** (SERVING-PROFILE
   §4: `--disable-custom-all-reduce` costs +5.7 % at c=1, +15.2 % at c=8), and
   (b) *the int8 3-way kernel*, which it does not. Recommended:
   `feat/ar/gfx90a-custom-ar` (a) + `feat/ar/ar-norm-quant-3way` (b).

   Measured for the split: the four commits of (a) cherry-pick onto `v0.35.0`
   **cleanly** — 3 applied, 1 became empty (`8f07fa188f` carries the same
   barrier change `993756e112` already applied), **0 conflicted files**, 6 code
   files +414/−20. It is the cheapest feature of the map and the only one where
   the risk is semantic (a barrier scope change), not textual.
2. **`feat/moe/aiter-gfx90a-paths` is not a MoE feature** (measured under that
   key; renamed below). `b28c96555b` "Enable
   safer ROCm AITER paths on gfx90a" touches `vllm/_aiter_ops.py`,
   `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`,
   `vllm/v1/attention/backends/triton_attn.py`,
   `vllm/v1/sample/ops/topk_topp_sampler.py` — GDN is Qwen4's linear-attention
   layer, so this is **boot-path enablement**, not MoE. Recommended name:
   `feat/build/gfx90a-enablement`, and the two `[ROCm] Enable INT8 W8A8 fused MoE
   on gfx90a` / `VLLM_ROCM_USE_AITER_NATIVE_MOE` commits (`99197bf031`,
   `16728b9b3f`) move to `feat/moe/w4a8-aiter-paths` (out of M1).

---

## 5. What is already upstream — do not port it

Verified file by file against `v0.35.0` (`git show`, `diff` of the two blobs):

| file | state on `v0.35.0` | consequence |
|---|---|---|
| `vllm/kernels/triton/fused_sigmoid_gate_mul.py` | **present and identical to `b624cae81f`** | the upstream `fused_sigmoid_gate_mul` kernel is not ours. What we port is the **rowgate** addition (+86: `_fused_rowgate_sigmoid_mul_kernel`, `fused_rowgate_sigmoid_mul`) — purely additive, **0 conflicts**. |
| `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py` | **present, identical to `b624cae81f`** | upstream already has the W4A8 int8 oracle and dispatch. We port `w4a8_weight_layout()` (+V5 padding) and the gfx90a kernel selection on top of it. |
| `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a8_int8.py` | present, **differs** from `b624cae81f` | this one is a real conflict source (upstream reworked it in the window). |
| `vllm/model_executor/layers/fused_moe/router/gate_linear.py` | present, **byte-identical to `gfx90a`** | nothing to port: candidate ① left the tree (documented in `docs/integration-protocol/gfx90a-plugin.md` §3). The plugin owns it. |
| `vllm/model_executor/layers/fused_moe/router/rocm_fp32_router_gemm.py` | same | same. |
| `feat/moe/qwen4-model-registration` | n/a | net zero, see §3.1. |

Unmodified-upstream files that the fork *modifies* are listed per feature in §6 —
these are the ports. **127 files are modifications of something `b624cae81f`
already had, 1 107 are new files** (most of them docs/tools and therefore not
release content; inside M1 the split is 67 modifications and 21 new files).

---

## 6. Conflicts, file by file

### `feat/moe/w4a8-hip-gfx90a` — 9 stopped pick(s) of 32, 10 conflicted code file(s)

* `CMakeLists.txt` *(also alone)*
* `csrc/rocm/ops.h` *(also alone)*
* `csrc/rocm/torch_bindings.cpp` *(also alone)*
* `pyproject.toml` *(also alone)*
* `vllm/_custom_ops.py` *(also alone)*
* `vllm/envs.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py` *(also alone)*
* `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a8_int8.py` *(also alone)*
* `vllm/model_executor/layers/utils.py` *(also alone)*

### `feat/quant/w4a8-oracle` — 1 stopped pick(s) of 3, 3 conflicted code file(s)

* `vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py`
* `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py` *(also alone)*
* `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a8_int8.py`

### `feat/perf/dense-path-n` — 5 stopped pick(s) of 13, 4 conflicted code file(s)

* `vllm/envs.py` *(also alone)*
* `vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py` *(also alone)*
* `vllm/model_executor/layers/utils.py` *(also alone)*
* `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py` *(also alone)*

### `feat/perf/hc-ar-fused-seam` — 5 stopped pick(s) of 14, 8 conflicted code file(s)

* `tests/kernels/mhc/test_mhc_kernels.py` *(also alone)*
* `vllm/envs.py` *(also alone)*
* `vllm/model_executor/kernels/mhc/__init__.py` *(also alone)*
* `vllm/model_executor/layers/mhc.py` *(also alone)*
* `vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py` *(also alone)*
* `vllm/model_executor/layers/utils.py` *(also alone)*
* `vllm/models/deepseek_v41/amd/model.py` *(also alone)*
* `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py` *(also alone)*

### `feat/perf/moe-triton-chain` — 6 stopped pick(s) of 7, 9 conflicted code file(s)

* `csrc/moe/topk_softmax_kernels.cu` *(also alone)*
* `tests/kernels/test_rocm_fp32_router_gemm.py` *(also alone)*
* `vllm/_aiter_ops.py` *(also alone)*
* `vllm/envs.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/router/fused_topk_router.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/router/gate_linear.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/router/rocm_fp32_router_gemm.py` *(also alone)*
* `vllm/model_executor/models/qwen3_moe.py` *(also alone)*

### `feat/build/gfx90a-enablement` — 1 stopped pick(s) of 6, 1 conflicted code file(s)

* `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` *(also alone)*

### `feat/build/rust-frontend` — 2 stopped pick(s) of 3, 5 conflicted code file(s)

* `rust/src/cmd/src/cli/unsupported.rs` *(also alone)*
* `rust/src/engine-core-client/src/protocol/output.rs` *(also alone)*
* `rust/src/engine-core-client/src/tests/client.rs` *(also alone)*
* `rust/src/engine-core-client/src/tests/python_compat.py` *(also alone)*
* `vllm/v1/engine/__init__.py` *(also alone)*

### `feat/build/prompt-progress` — 1 stopped pick(s) of 2, 2 conflicted code file(s)

* `vllm/v1/core/sched/scheduler.py` *(also alone)*
* `vllm/v1/engine/output_processor.py` *(also alone)*

### `feat/build/overload-retry-after` — 1 stopped pick(s) of 4, 3 conflicted code file(s)

* `tests/v1/engine/test_admission_control.py` *(also alone)*
* `vllm/v1/engine/async_llm.py` *(also alone)*
* `vllm/v1/engine/output_processor.py` *(also alone)*

### `feat/moe/plugin-hooks` — 4 stopped pick(s) of 8, 7 conflicted code file(s)

* `vllm/_aiter_ops.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/router/fused_topk_router.py` *(also alone)*
* `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a8_int8.py` *(also alone)*
* `vllm/v1/sample/ops/topk_topp_sampler.py` *(also alone)*

### `feat/moe/mi210-config-tables` — 4 stopped pick(s) of 14, 3 conflicted code file(s)

* `vllm/model_executor/layers/fused_moe/configs/E=256,N=256,device_name=AMD_Instinct_MI210,dtype=int8_w8a8.json` *(also alone)*
* `vllm/model_executor/layers/fused_moe/configs/E=256,N=256,device_name=AMD_Instinct_MI210.json` *(also alone)*
* `vllm/model_executor/layers/fused_moe/configs/E=256,N=512,device_name=AMD_Instinct_MI210,dtype=int8_w8a8.json` *(also alone)*

### `feat/perf/moe-megakernel` — 7 stopped pick(s) of 72, 13 conflicted code file(s)

* `tests/kernels/moe/test_mfma_dense_gemm.py` *(also alone)*
* `tests/kernels/moe/test_moe_megakernel.py` *(also alone)*
* `tests/kernels/moe/test_moe_mk_gdn.py` *(also alone)*
* `tests/kernels/moe/test_moe_mk_persistent.py` *(also alone)*
* `tests/kernels/triton/test_ar_norm_quant.py` *(also alone)*
* `vllm/compilation/passes/fusion/ar_norm_quant_fusion.py` *(also alone)*
* `vllm/envs.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/configs/E=256,N=256,device_name=AMD_Instinct_MI210,dtype=int8_w8a8,megakernel-tree.json` *(also alone)*
* `vllm/model_executor/layers/fused_moe/experts/triton_moe.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/moe_megakernel.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/moe_megakernel_dense.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/moe_megakernel_gdn.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/moe_megakernel_persistent.py` *(also alone)*

### `feat/perf/moe-finalize-ar` — 1 stopped pick(s) of 8, 2 conflicted code file(s)

* `vllm/config/kernel.py` *(also alone)*
* `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` *(also alone)*

### `feat/quant/w8a8-inductor-fusions` — 12 stopped pick(s) of 54, 12 conflicted code file(s)

* `csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu` *(also alone)*
* `tests/kernels/quantization/test_scaled_mm_fused_quant.py` *(also alone)*
* `vllm/compilation/passes/fusion/act_quant_fusion.py` *(also alone)*
* `vllm/compilation/passes/fusion/matcher_utils.py` *(also alone)*
* `vllm/compilation/passes/fusion/rms_quant_fusion.py` *(also alone)*
* `vllm/compilation/passes/utility/noop_elimination.py` *(also alone)*
* `vllm/compilation/passes/utility/normalize_auto_functionalized.py` *(also alone)*
* `vllm/compilation/passes/vllm_inductor_pass.py` *(also alone)*
* `vllm/envs.py`
* `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` *(also alone)*
* `vllm/model_executor/kernels/linear/scaled_mm/triton.py` *(also alone)*
* `vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py` *(also alone)*

### `feat/ar/ar-norm-quant-3way` — 12 stopped pick(s) of 43, 13 conflicted code file(s)

* `csrc/custom_all_reduce.cuh` *(also alone)*
* `csrc/custom_collective_common.cuh` *(also alone)*
* `csrc/libtorch_stable/ops.h` *(also alone)*
* `csrc/libtorch_stable/torch_bindings.cpp` *(also alone)*
* `tests/kernels/triton/test_ar_norm_quant.py` *(also alone)*
* `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` *(also alone)*
* `vllm/compilation/passes/fusion/ar_norm_quant_fusion.py` *(also alone)*
* `vllm/compilation/passes/fusion/rms_quant_fusion.py` *(also alone)*
* `vllm/config/compilation.py` *(also alone)*
* `vllm/distributed/device_communicators/custom_all_reduce.py` *(also alone)*
* `vllm/envs.py` *(also alone)*
* `vllm/kernels/triton/ar_norm_quant.py` *(also alone)*
* `vllm/v1/worker/gpu/async_utils.py` *(also alone)*

### `feat/attn/triton-unified-int8` — 4 stopped pick(s) of 20, 2 conflicted code file(s)

* `vllm/v1/attention/backends/triton_attn.py` *(also alone)*
* `vllm/v1/attention/ops/triton_unified_attention.py` *(also alone)*

### `feat/attn/dsv41-indexer` — 3 stopped pick(s) of 9, 8 conflicted code file(s)

* `vllm/_aiter_ops.py` *(also alone)*
* `vllm/envs.py`
* `vllm/model_executor/layers/sparse_attn_indexer.py` *(also alone)*
* `vllm/models/deepseek_v4/cpu/cpu_mla.py` *(also alone)*
* `vllm/models/glm5next/amd/sparse_indexer.py` *(also alone)*
* `vllm/v1/attention/backends/mla/indexer.py` *(also alone)*
* `vllm/v1/attention/backends/mla/rocm_paged_mxfp4_indexer.py` *(also alone)*
* `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` *(also alone)*

### `feat/quant/dsv41-requant` — 5 stopped pick(s) of 9, 6 conflicted code file(s)

* `vllm/config/quantization.py` *(also alone)*
* `vllm/envs.py` *(also alone)*
* `vllm/model_executor/layers/quantization/mxfp4.py` *(also alone)*
* `vllm/model_executor/layers/quantization/online/base.py` *(also alone)*
* `vllm/models/deepseek_v41/common/engram.py` *(also alone)*
* `vllm/models/deepseek_v41/quant_config.py` *(also alone)*

**84 distinct conflicted code files over the whole M1 stack.** Cells outside `vllm/`, `csrc/`, `rust/`, `tests/` and the build files (reports, `tools/`, session TOMLs) are not listed: they ride along inside mixed commits and are not release content.

---

## 7. What the numbers say

| quantity | value |
|---|---|
| fork's own commits on `gfx90a` vs `b624cae81f` (non-merge) | 431 |
| of which touch `vllm/`, `csrc/`, `rust/`, `tests/`, build files | 282 |
| candidate features | 20 (+1 parked) |
| **Qwen4 milestone-1 stack** | **11 features** (the 20 above, minus 9 plugins, plus the split of `fused-ar-norm-quant`) |
| code files in M1 | **88** (+17 062/−212): 21 new files, 67 modifications of files that exist in `v0.35.0` |
| … of those 67, **also** changed by upstream `v0.35.0..b624cae81f` | **40** — the conflict surface |
| kernel spine alone (`w4a8-hip-gfx90a` + `w4a8-oracle` + `dense-path-n` + `hc-ar-fused-seam` + `moe-triton-chain`) | **45 files**, +15 145/−149 |
| distinct conflicted code files over the whole M1 stack | **34** stacked, **36** standalone (list in §6); the two masked by stacking are `csrc/rocm/moe_w4a8_gfx90a.cu` and `tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py` |
| features that port with **zero** conflicts | `feat/build/qwen4-parser` (0 of 2 stopped), `feat/ar/gfx90a-custom-ar` (1 empty pick, 0 conflicts) |
| features where every pick stops | `feat/build/rust-frontend` (2 of 3 stopped, 0 clean); `feat/perf/moe-triton-chain` 6 of 7 |
| cheapest port | `feat/build/qwen4-parser` (2 commits, 3 files, +275/−1, clean) |
| most expensive port | `feat/moe/w4a8-hip-gfx90a` (32 commits, 16 files, +9 879/−64, 9 stopped) and `feat/perf/moe-megakernel` (72 commits, 15 files, +14 110, 7 stopped) |

### 7.1 What can go in parallel

Four lanes can run in parallel; the only code files they share are
`vllm/envs.py` (11 of the 20 features touch it), the pair
`vllm/model_executor/layers/utils.py` /
`vllm/third_party/flash_linear_attention/ops/fused_recurrent.py` (three of the
lanes) and `vllm/_aiter_ops.py` (`gfx90a-enablement` × `moe-triton-chain`).

* **kernel lane** — `feat/moe/w4a8-hip-gfx90a` → `feat/quant/w4a8-oracle` (35
  commits, 18 code files, +9 937/−67) is one lane and cannot be split further:
  the oracle needs the experts class, the experts class needs the C++ op.
* **dense lane** — `feat/perf/dense-path-n` (13 commits, 11 files, +3 578/−34):
  independent of the MoE lane.
* **seam lane** — `feat/perf/hc-ar-fused-seam` (14 commits, 14 files,
  +2 626/−40): `layers/mhc.py`, `models/qwen4_exp/amd/*`, its own kernels —
  independent.
* **serving lane** — `rust-frontend` + `prompt-progress` + `parser` +
  `overload-retry-after` (11 commits, 37 files, +1 516/−43): disjoint from the
  other three, and inside it only the first two touch the engine output contract
  (`vllm/v1/engine/output_processor.py`, `vllm/outputs.py`) → land them in that
  order.

The M1 features that do **not** conflict on `envs.py` are the four serving
features, `gfx90a-enablement`, `gfx90a-custom-ar` and `w4a8-oracle`.

`vllm/envs.py` is touched by **11 of the 20 features** (42 commits overall,
+248 lines) and **4 of the 11 M1 features' conflicts include it**
(`w4a8-hip-gfx90a`, `dense-path-n`, `hc-ar-fused-seam`, `moe-triton-chain`). It
is the predictable hot spot. A first-layer `feat/build/env-registry` that adds
*all* the `VLLM_*` names in one commit would remove that class of conflict from
every later feature — not done here, because it changes those features' diffs;
it is Q2.

---

## 8. Open questions

**Q1 — the Qwen4 MoE prerequisite (§1.1).** The release must take upstream
`937ab3837e` (or a 17-line adapter). Taking it brings the Rust `qwen4`
renderer/parsers with **5 `rust/` conflicts**. Which way: (a) cherry-pick
`937ab3837e` whole and resolve the Rust half, or (b) take only our Python
adapter (registry + `models/config.py` + `transformers_utils/config.py`) and
leave the Rust renderer to the frontend feature? (b) keeps the Python side clean
but leaves `--tool-call-parser qwen4` unimplemented in Rust.
Evidence: `git show v0.35.0:vllm/model_executor/models/registry.py` (no
`Qwen4MoeForConditionalGeneration`), `git show 45a3e865a5`,
`/srv/models/Qwen4-35B-A3B-W4A8/config.json`.

**Q2 — `vllm/envs.py`, one registry feature or per-feature hunks?** 11 of the 20
features add to the same file, and **4 of the 11 M1 features stop on it**
(`w4a8-hip-gfx90a`, `dense-path-n`, `hc-ar-fused-seam`, `moe-triton-chain`).
Per-feature hunks (status quo, those 4 conflicts) versus a first-layer
`feat/build/env-registry` (one commit, every later feature clean there). The
second is cheaper to integrate and harder to review per feature.

**Q3 — the `MI210` config tables.** The mission lists them in the Qwen4 path;
the evidence says otherwise: the prod arm resolves
`Gfx90aW4A8Int8Experts [w=int4, a=none]` on 40/40 layers
(`aragorn/QWEN4-W4A8-RELEASE.md` §2), i.e. the HIP kernel, which reads no Triton
config table — and none of the six tables added is a `w4a8` table (they are
`int8_w8a8` and bf16). `feat/moe/mi210-config-tables` is therefore **out of
M1** in this map. If the BF16 anchor arm (the A/B baseline) is part of the
release's evidence, it comes back in. Which?
Files: `vllm/model_executor/layers/fused_moe/configs/E=256,N=512,device_name=AMD_Instinct_MI210,dtype=int8_w8a8.json`,
`…E=256,N=256,…,int8_w8a8.json`, `…E=256,N=256….json`,
`…E=128,N=512…` (×2), `…megakernel-tree.json`.

**Q4 — the domain vocabulary has no `serve`.** Four M1 features are serving
plumbing (`rust-frontend`, `prompt-progress`, `qwen4-parser`,
`overload-retry-after`); `DOMAINS` is `("moe", "quant", "ar", "attn", "build",
"ci", "docs", "perf")` (`scripts/branch_manifest.py:20`). This map labels them
`build` with a note, which is honest about the artefact and wrong about the
intent. Add `serve` to `DOMAINS` (a change on `feat/ci/branches-manifest`, not
here) or keep the placeholder?

**Q5 — does the release ship `vllm-gfx90a-plugin` in the image?** `justai150`
predates the hooks (they landed 2026-12-14, `d6afcbdd64`), so **M1 needs no hook
at all**. But the plugin's own `main` (`58cdd14`) registers the router through
`PluggableLayer.register_oot` (upstream mechanism, in `v0.35.0`), the AITER
routing gate through `register_oot_aiter_gate` (ours, `vllm/_aiter_ops.py`), and
the MoE backend through `register_oot_moe_backend` (ours,
`vllm/platforms/interface.py`). Without the hooks it loads and is **inert** by
its own guard ("stay inert when the tree has no AITER routing gate"). So: M1
ships without it, and `feat/moe/plugin-hooks` is M1.5 — confirm, or is the
plugin in the image from day one (then the hooks become order 20 and 11
features)?

**Q6 — `moe_prep_decode` / `VLLM_MOE_OUTPUT_ALIAS` ownership.**
`056e421556` (`vllm/model_executor/layers/fused_moe/modular_kernel.py`, +19)
sits in `feat/moe/w4a8-hip-gfx90a` because that is where the commits that touch
`modular_kernel.py` landed. It is generic MoE plumbing, not the kernel; split it
into `feat/moe/output-alias` or keep it bundled?

---

## 9. Not verified here

* **Nothing was built, served or profiled.** The four gates (numerics, rocprofv3
  census, degenerescence, aiperf c=1/8/64 + prefill 16 k) are untouched by this
  document; they are the acceptance criteria of milestone 1 and they run on
  aragorn, which another worker holds.
* The **`--theirs`** resolution used to keep the probe going discards the
  `v0.35.0` side of a conflicted file. A real port resolves those 36 files by
  hand; their count is a lower bound on the work, not an upper one.
* The feature partitioning is heuristic (subject cue, then changed-line vote).
  Where it is visibly wrong, §4.2 and Q6 say so rather than smoothing it over;
  `hw/portmap/features.json` would be the machine-readable form if this map is
  ever automated.
