# MERGE-GFX90A-REPORT — prep branch into the gfx90a prod line

Worktree `~/Programing/Pro/vllm-meta/vllm-gfx90a-merge`, branch `gfx90a-qwen4-merge`,
started at `96a54cd00c` (tip of `gfx90a`). Merged `origin/rebase-prep-qwen4-20261208`
@ `5eb663e8a5` (fetched from `git@github.com:aviallon/vllm.git`; branch push already done).
Merge-base `e37e51dd24` `[Metrics] Expose cached prompt tokens by cache tier (#56318)`.
Our side: 120 commits. Their side: 4830 commits. Nothing pushed; no other branch or
worktree touched.

Glossary: AITER — AMD's ROCm inference kernel library (`aiter`); CDNA2 — the GPU
generation of gfx90a (MI200/MI210); MoE — mixture of experts; TP — tensor parallel;
W4A8 — 4-bit weights with 8-bit activations; CT — compressed-tensors (the checkpoint
quantization format).

---

## 1. What the merge brings

The prep branch carries the whole gfx90a campaign replayed onto current
`upstream/main` (`b624cae81f`, Strategy-B merge `a89afad9a6`), plus the W4A8-Int8 MoE
seam (seam merge `05ebd35c43`, CT scale-install landmine fix `33cffceb8e`) and the
Qwen4-35B-A3B W4A8 run tooling (`5eb663e8a5`). Merging it into the prod line replaces
our old upstream base with current upstream (8073 files, +1.6M/−314k) while keeping
every campaign feature.

## 2. Collision surface — 33 conflicts

Measured before merging with `git merge-tree --write-tree`; the real merge produced the
same 33. All 98 files our branch touched since the merge-base were also touched by the
prep branch — that wide overlap is why the count is bounded rather than in the hundreds.

| Kind | Count | Files |
|---|---|---|
| content (both sides edited) | 27 | listed below |
| added by both sides | 2 | `vllm/kernels/triton/ar_norm_quant.py`, `tests/kernels/triton/test_ar_norm_quant.py` |
| modified by us, deleted upstream | 4 | `csrc/libtorch_stable/ops.h`, `csrc/libtorch_stable/torch_bindings.cpp`, `kernels/linear/scaled_mm/{cutlass,triton}.py` |

By area: AR/norm/quant + int8 fusion (12: `ar_norm_quant*`, `allreduce_rms_fusion`,
`matcher_utils`, `act_quant_fusion`, `noop_elimination`, `config/compilation`,
`triton_unified_attention`, `triton_attn`, `triton_scaled_mm`, `fused_recurrent`),
MoE experts/routers/oracle (5), `vllm/_aiter_ops.py`, `vllm/envs.py`, scheduler +
v1 engine + sampling (6), csrc (4), tests (3), benchmarks (1), `scaled_mm` deletions (2).

## 3. Resolution rule, and the measurements that chose it

Policy: **take the prep branch's version**, after proving it subsumes ours. Three
independent measurements, all in this worktree:

1. **Subject match.** 116 of our 120 commit subjects already exist on the prep branch.
   The 4 that do not are merge commits only (`merge(gfx90a): MoE megakernel r14 …`,
   `merge(gfx90a): AR-vol-count increment 1 …`, and the two lineage/prod merges); their
   content comes from parents that do match.
2. **No newer commit on our side.** Comparing committer dates for every matched subject:
   **0 of our commits are newer** than its counterpart on the prep branch. The prep
   branch is the same work, further along (e.g. it carries `634d8aea0e`
   "carry the one-shot AR+norm+quant kernel to TP=4", which we do not have).
3. **Line-level coverage** (`tools/merge-gfx90a/delta_coverage.py`): for each conflicted
   file, the fraction of lines we added since the merge-base that already exist in their
   version. **16 of the 33** already contain every line we added; 4 are the
   modify/delete cases of §6; the remaining 13 are below 100 % only where upstream
   restructured the file and their version generalises our code (see §3.1).

Byte-identity of the newest work: the five `moe_megakernel*.py` production files, the
six megakernel tests and the six MI210 MoE config JSONs are **identical** in our tree and
theirs, before and after this merge.

### 3.1 Where our delta is not literally present, and why it is not lost

- `oracle/int8.py` — `AiterExperts` → `AiterInt8Experts` (upstream split the AITER
  experts per scheme; the prep merge ported the int8 arm).
- `topk_topp_sampler.py` — upstream removed the AITER sampler class outright; our gfx90a
  exclusion there is moot (verified: no `aiter` reference left in the file).
- `layers/utils.py` — our `n == 5` wvSplitK exclusion survives, re-expressed as
  `not (on_gfx90a() and n == 5)` after upstream's skinny-path restructure.
- `ar_norm_quant_fusion.py` — our `tp2 == 2` gate is subsumed by their
  `tp_world` gate.
- `test_ar_norm_quant.py` — our two-rank test is superseded by their
  `TestRingGeometry` + `peer0/1/2` form covering TP=2 and TP=4.
- `rocm_aiter_moe.py`, `fused_topk_router.py`, `triton_unified_attention.py`,
  `matcher_utils.py`, `output_processor.py` — comment rewording, plus the one real
  clash in §4.

**The only place our intent was genuinely absent from their tree is §4.**

## 4. The one genuine clash: AITER softmax top-k on gfx90a — re-expressed

Campaign commit `04f97ac884` "Enable safer ROCm AITER paths on gfx90a" did two things:
it admitted gfx90a to `is_aiter_found_and_supported()` (upstream: CDNA3+, i.e.
`get_cdna_version() > 2`; campaign: `on_gfx9()`), and it excluded four kernel paths that
are not safe on gfx90a — GDN Triton kernels, AITER softmax/sigmoid top-k, the AITER
top-k/top-p sampler, and the shared-routed router's fused-sigmoid branch.

State in the prep branch, read from its tree: the GDN exclusion is present
(`_aiter_ops.py:3198`), the shared-routed exclusion is present
(`aiter_shared_routed_fused_moe_router.py:92`), the sampler exclusion is moot (class
removed upstream) — but the softmax top-k exclusion is **gone**, while
`is_aiter_found_and_supported()` still returns `on_gfx9()`. The prep branch's own report
justified this as "upstream CDNA3/4 gate subsumes campaign gfx90a exclusion"; that holds
for `topk_gating` (`is_topk_gating_enabled()` is `get_cdna_version() in (3, 4)`) but **not
for `topk_softmax`**, which `dispatch_topk_softmax_func` still returns whenever
`use_rocm_aiter` is true. With `VLLM_ROCM_USE_AITER=1` (default `False`, but the way the
campaign is deployed) that silently moved gfx90a from vLLM's own Triton top-k to AITER's
HIP `topk_softmax` — on the production GPU, with no measurement behind it.

Resolution: upstream's structure kept, campaign intent re-expressed as a two-line guard
(`if on_gfx90a(): return vllm_topk_softmax`) plus the import, in
`vllm/model_executor/layers/fused_moe/router/fused_topk_router.py`. The sigmoid dispatch
needs no guard (it already falls through to `vllm_topk_sigmoid`). Call compatibility was
checked first: the only 7-argument call site sits inside the `not on_gfx90a()` branch, so
gfx90a only ever takes the 5-argument form that `vllm_topk_softmax` accepts.

The two upstream tests that encoded the opposite policy were made gfx90a-aware
(`tests/model_executor/test_enabled_custom_ops.py`: a `_legacy_topk_softmax()` helper).
This is not patching a test to hide a failure — the test now states this repository's
platform policy, which §4's guard implements.

**Mutation proof** (`tools/merge-gfx90a/run_cpu_suites.sh`, phase 3): remove the guard
from a copy of the package, prove the mutated module is the one imported and that its
dispatch source no longer contains the guard, then re-run — **23 tests fail, 19 pass**.
Restored: 42/42 pass.

## 5. A defect the auto-merge produced, and its fix

`vllm/entrypoints/generate/base/protocol.py` auto-merged into **two identical
`PromptProgress` class definitions** — our `bc20893694` (the campaign port of upstream PR
#40371) landed beside upstream's own copy of the same class. The second shadowed the
first. Byte-identical bodies, so the fix is to keep one: the file was reset to the prep
branch's version. This is exactly the "campaign duplicate upstream has since absorbed"
case, and it is invisible to a conflict count — it appears only in the post-merge audit.

## 6. The four upstream deletions

Upstream consolidated `csrc/libtorch_stable/*` into `csrc/*` and split `scaled_mm` into
`fp8/` + `int8/`. We modified all four deleted files, so each was a modify/delete
conflict. Deletion taken, **after** verifying the campaign's code lives in the new homes
on the merged tree:

| deleted | campaign content | verified home on the merged tree |
|---|---|---|
| `csrc/libtorch_stable/ops.h` | `gate0_ring_len`, `gate0_ar_stats` | `csrc/ops.h:665-666` |
| `csrc/libtorch_stable/torch_bindings.cpp` | the two gate-0 bindings | `csrc/torch_bindings.cpp:1244-1245, 1262-1263` |
| `scaled_mm/cutlass.py` | `input_quant_key` + `QuantizedActivation` consumption | `kernels/linear/int8/cutlass.py:40,65` |
| `scaled_mm/triton.py` | `fused_quant_eligible` + fused-quant path | `kernels/linear/int8/triton.py:38,101` |

The gate-0 *implementation* rode upstream's rename uncut:
`csrc/libtorch_stable/custom_all_reduce.cu` → `csrc/custom_all_reduce.cu:206,212`.

## 7. Verification

All commands in `tools/merge-gfx90a/evidence/`. CPU only — **no image was built and no
GPU ran in this session**.

| Gate | Result |
|---|---|
| conflict markers in the tree | 0 |
| `py_compile` over every tracked `.py` | **7143/7143, rc=0** (`evidence/pycompile.log`) |
| `ruff check` on every file this merge touched in `vllm/`, `tests/`, `tools/` | clean; `ruff format --check` clean |
| W4A8 seam CPU suite, merged source | **11/11 passed** (`evidence/cpu-suites.log`) |
| AITER top-k dispatch suite (phase 2) | **42/42 passed** |
| mutation proof for the §4 guard (phase 3) | **23 failed** as required, then restored |
| campaign survival census, 37 markers (`tools/merge-gfx90a/survival_census.py`) | **37/37 present** |
| megakernel files + tests + MI210 configs vs `96a54cd00c` | byte-identical (empty diff) |

Post-merge invariant, and the strongest single check here — the merged tree against the
prep branch, discounting this merge's own deliverables (`MERGE-GFX90A-REPORT.md`,
`tools/merge-gfx90a/`):

```
git diff --stat origin/rebase-prep-qwen4-20261208 HEAD -- . \
    ':!tools/merge-gfx90a' ':!MERGE-GFX90A-REPORT.md'
  tests/model_executor/test_enabled_custom_ops.py            | 14 ++++++++++----
  .../layers/fused_moe/router/fused_topk_router.py           | 10 +++++++---
  2 files changed, 17 insertions(+), 7 deletions(-)
```

So the production delta is **exactly the two files of §4** and nothing else. Every hunk of
ours that could have leaked or been lost would have shown up here; none did.

## 8. What the orchestrator must know before pushing `gfx90a`, and before measuring

1. **The merged tree is not byte-identical to the prep branch** — it differs by §4's
   guard (and its test). Consequence for the measurement the operator asked for: an image
   built from `gfx90a-qwen4-merge` routes gfx90a softmax top-k to vLLM's own kernel,
   whereas an image built from `rebase-prep-qwen4-20261208` routes it to AITER's
   `topk_softmax` when `VLLM_ROCM_USE_AITER=1`. Measuring the prep image and then
   shipping the merge would compare two different routing paths. Suggested A/B: same
   image, guard on/off, before quoting a decode number.
2. **The §4 decision is the only semantic judgement in this merge.** It restores the
   behaviour `gfx90a` has run for six months; it is not a claim that AITER's top-k is
   worse — that was never measured here. If someone wants to lift the guard, the test
   suite already discriminates (phase 3).
3. **No build, no GPU, no serving smoke in this session.** The seam suite proves the
   pure-Python seam; it does not prove the W4A8 HIP op, kernel numerics or end-to-end
   serving. Before a prod rollout: build the gfx90a image from this tree (workstation →
   registry; never on the node), then megakernel + int8-fusion + custom-AR unit tests, a
   DSv4.1 load+generation smoke, and a Qwen4-35B-A3B W4A8 load smoke.
4. **`transformers` pin moves to `>= 5.18.0, < 5.27.0`** (upstream's). The prep branch
   validated Qwen4-35B reachability on both 5.16.1 and this range; the merged tree has the
   upstream pin, so an env still holding 5.16.x is no longer supported by the pin.
5. The prep branch's §5.3 items (layer-aware online-int8 lm_head scheme, mHC seam
   dispatch order, indexer/insert-gate reconstructions, rocm_fp32_router_gemm arch split)
   all arrive with this merge and are unchanged by it; they remain the hardware items to
   confirm.
6. `git diff --stat` against `gfx90a` is large by nature (8073 files) — that is the
   upstream 4830-commit jump, not the campaign delta.

## 9. Reproduction

```sh
tools/merge-gfx90a/delta_coverage.py     # per-conflict evidence for "take theirs"
python3 tools/merge-gfx90a/survival_census.py   # 37/37 campaign markers
bash tools/merge-gfx90a/run_cpu_suites.sh       # phases 1-3, needs the local image
```

The suite runner overlays the merged pure-Python sources onto a throwaway copy of the
image's installed package, and stubs gfx90a device properties for vLLM's import-time
platform resolution (a ROCm build reports `cuda.is_available()` with no device, and
`get_device_properties` then raises). It prints the module actually imported, so the
tested source is never ambiguous.
