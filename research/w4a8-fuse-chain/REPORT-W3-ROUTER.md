# W3, the router: what the top-k kernel actually spends, and what the CUDA path buys on gfx90a

Relevé de faits. Worktree `vllm-w4a8-fuse-chain`, branch `w4a8-fuse-chain-v1`
(from `92bfab1f1b`, the W1+W2 serving repair). Model Qwen4-35B-A3B-W4A8
(256 experts, top-8, 40 layers), TP=2 on 2×MI210, gfx90a, Kueue `gpu-test`.
This answers §9 "W3 (the router) — not attempted" of
`research/w4a8-fuse-chain/REPORT-REPAIR.md`.

**Status: implementation done and compiled; the GPU measurements are queued
behind two other sessions' serving runs.** Everything below §2 is measured;
§5/§6 are marked where a number is still owed.

---

## 1. What the census already says, before a line of code

`REPORT-REPAIR.md` quotes `topkGating` at 31 842 calls and 16.73 µs "per call".
That average mixes the one-row decode launches with the thousands-of-rows
prefill ones. Bucketing the same trace by **grid shape** separates them
(`tools/w4a8-fuse-chain/topk_census.py`, trace `fix-4/prof-pc0`):

| grid (blocks) | rows/launch | workgroup | calls | mean µs/call |
|---:|---:|---|---:|---:|
| **64** | **512** | 64×4 | **30 041** | **16.593** |
| 128 | 1 024 | 64×4 | 1 000 | 18.274 |
| 256 | 2 048 | 64×4 | 42 | 18.625 |
| 1 024 | 8 192 | 64×4 | 120 | 18.149 |
| 32 768 | 262 144 | 64×4 | 120 | 26.307 |

Rows per launch follow from the instantiation: `topkGating<8,256,4,16,64,int,
__hip_bfloat16,…>` → `VPT=8`, `THREADS_PER_ROW = 256/8 = 32`,
`ROWS_PER_WARP = 64/32 = 2`, `WARPS_PER_TB = 4` → 8 rows/block, so grid 64 = 512
rows. At c=1 the engine feeds **512 rows per launch** (the decode batch padded to
the captured graph size, times the two ranks of the tensor-parallel group), 40
launches per step, one per layer.

Two facts that decide what W3 can be worth:

* **the cost is flat in rows.** 512 rows cost 16.6 µs, 262 144 rows cost 26.3 µs:
  the marginal price of a row is ~37 ps. The kernel is a *latency* chain, not a
  throughput one — with grid=64 there is exactly one block per CU on 104 CUs, so
  nothing hides the dependent butterfly rounds.
* **the ceiling is 6.5 % of a decode step.** 40 × 16.6 µs = 664 µs against the
  measured 10.19 ms per step (`justai130`, c=1). Making the whole router free
  would take 92.5 tok/s to ~98.5; sub-400's "~100.3 with W1+W2+W3" assumed the
  router could be made free, and this is the arithmetic that says how far W3 alone
  can go.

## 2. Why gfx90a takes the generic loop (checked, not assumed)

`csrc/moe/topk_softmax_kernels.cu:278` defines `VLLM_TOPK_HAS_WARP_REDUX` only
for `__CUDA_ARCH__ >= 800 && !USE_ROCM`, and the fast selection
(`selectTopkFullWarp`, `:302-360`) — one row per warp, k selections kept in
registers, one coalesced store per row — sat behind it. On ROCm the kernel ran
the float loop: per k-round, a local argmax plus **five shuffle rounds of three
shuffles** (`max_for_choice`, `max`, `expert`), then a dynamic-index clear of the
winning slot in an 8-entry register array.

`redux.sync` does not exist on AMD: `grep -r reduce_max_sync` over the image's
HIP headers returns nothing (ROCm 7.15 / `_rocm_sdk_devel`). So the port cannot
be "the same two instructions"; it has to be the same *algorithm* spelled with
butterflies. Spelled naively — a max butterfly, then a min butterfly among the
lanes that hold the max — it would take **ten dependent rounds per k-round where
the loop it replaces takes five**, which on a latency-bound kernel is a
pessimisation, not a port. The design therefore packs the tie-break into the
reduced value: `(key << 32) | (0xffffffff - expert)`, one 64-bit butterfly per
k-round (two `ds_bpermute` per round, issued together), where CUDA keeps its two
`redux.sync` ops. Both spellings select the same expert: max by key, then lowest
expert among equals.

The static evidence that the compile did what the paragraph says — same TU, the
wheel's own hipify + hipcc (image `justai130`, `-O3`, gfx90a), instantiation
`<VPT=8, E=256, 4 warps, 16 B/ldg, 64-lane wave, int32 ids, bf16>`:

| | generic loop | row-select | |
|---|---:|---:|---|
| static instructions | 611 | **464** | −24 % |
| `ds_bpermute` (whole kernel) | 25 | **20** | −20 % (in-loop 15 → 10 per k) |
| `s_waitcnt` (whole kernel) | 47 | **28** | −40 % |
| VGPRs | 37 | **32** | −5 registers |

(`tools/w4a8-fuse-chain/gpu-test/scripts/local-hipify-compile.sh` reproduces this
on the workstation, no GPU: it runs `cmake/hipify.py` and the image's hipcc and
keeps the `.s`.)

## 3. The port

* `selectTopkFullWarp` → `selectTopkRow`, templated on `LANES_PER_ROW` (the
  row's own lane group: the whole warp on CUDA, one half wave on a 64-lane
  wavefront). `COLS_PER_GROUP_LDG` moves off `WARP_SIZE_PARAM` onto
  `LANES_PER_ROW` — on ROCm those differ (32 vs 64) and using the wave size would
  compute the wrong expert index, which is the trap this port had to clear.
* Two switches instead of one: `VLLM_TOPK_HAS_WARP_REDUX` (redux.sync exists) and
  `VLLM_TOPK_HAS_ROW_SELECT` (the row-wise selection exists: SM80 **or** ROCm).
  The CUDA device code is unchanged.
* The launcher picks the instantiation on a lane-group condition rather than on
  "the row owns the whole warp": `ROW_SELECT_LANES = MIN(WARP_SIZE_PARAM, 32)`,
  plus `bias == nullptr` and `k <= ROW_SELECT_LANES`, and `!PADDED`. Every other
  shape (a correction bias, `k > 32`, masked rows, sub-warp rows, prefill's large
  grids) keeps the existing loop byte-for-byte.

Numeric contract, unchanged from the CUDA version: scores are `>= +0` after the
NaN/Inf clamp, so their bits order like their values; ties go to the lowest
expert; `selected_sum` accumulates in k order on every lane; the weight is
`score * (routed_scaling_factor / denom)` — the same expression, so the same
bits.

## 4. The gate: two selections, one binary, same inputs

A zero `e_score_correction_bias` is arithmetically inert (the output weight is the
*unbiased* score either way) but it is exactly what makes the launcher take the
generic loop. So `bias=zeros` versus `bias=None` is an A/B of the two selections
**inside one image, on the same inputs**, with no switch to forget to set and
nothing to rebuild. `payload/topk_bench.py` runs it over rows ∈ {1, 8, 512, 4096},
k ∈ {1, 8}, softmax/sigmoid, renormalize on/off, random logits and a coarse grid
that manufactures ties (128 configurations), compares weights and ids bit for bit,
and additionally checks the ids against an independent reference (iterated
argmax, ties → lowest expert) and the padded-row path (`-1`).

The A/B session refuses to serve if that comparison fails.

## 5. Measurements

@MEASUREMENTS@

## 6. What stays open

@OPEN@
