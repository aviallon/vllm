# W3, the router: what the top-k kernel actually spends, and what the CUDA path buys on gfx90a

Relevé de faits. Worktree `vllm-w4a8-fuse-chain`, branch `w4a8-fuse-chain-v1`
(from `92bfab1f1b`, the W1+W2 serving repair). Model Qwen4-35B-A3B-W4A8
(256 experts, top-8, 40 layers), TP=2 on 2×MI210, gfx90a, Kueue `gpu-test`.
This answers §9 "W3 (the router) — not attempted" of
`research/w4a8-fuse-chain/REPORT-REPAIR.md`.

**Status: implemented, measured, and it pays — +3.2 % at c = 1, bit-identical
through the served engine.** Session `w3-ab-1` (2 GPUs, image
`v0.31.1rc0-b8d9baa54d-justai120`, digest `sha256:6296e1da…7e75c`), clocks locked
(STABLE_PEAK, sclk 1700 / mclk 1600 MHz, sampled every 5 s).

---

**Verdict: W3 pays +3.2 % at c = 1** (92.5 → 95.5 tok/s), **the two selections
are bit-identical** (66 configurations in one binary; 1274/1274 prefill positions
through the served engine, Δlogprob 0), and the census attributes over half of it
to the router's own per-call time (16.593 → 11.217 µs, −32 %). The router is now
4.6 % of a decode step, so the wave plan's "~100 tok/s" needed the router to be
*free*, not faster; W1+W2+W3 together take the production anchor from 83.75 to
95.53 tok/s (+14.1 %).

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
rows. At c=1 the engine feeds **512 rows per launch** — the grid says 512, i.e.
the decode batch padded to the captured graph size times the two ranks *(a
reading of the shape, not measured as such)* — 40 launches per step, one per
layer.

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

`redux.sync` does not exist on AMD: searching the image's HIP headers for
`reduce_max_sync` returns nothing (ROCm 7.15, `_rocm_sdk_devel/include/hip`). So the port cannot
be "the same two instructions"; it has to be the same *algorithm* spelled with
butterflies. Spelled naively — a max butterfly, then a min butterfly among the
lanes that hold the max — it would take **ten dependent rounds per k-round where
the loop it replaces takes five**, which on a latency-bound kernel is a
pessimisation, not a port. The design therefore packs the tie-break into the
reduced value: `(key << 32) | (0xffffffff - expert)`, one 64-bit butterfly per
k-round (two `ds_bpermute` per round, issued together), where CUDA keeps its two
`redux.sync` ops. Both spellings select the same expert: max by key, then lowest
expert among equals.

The static evidence that the compile did what the paragraph says — the image's
own toolchain (its `hipify.py` and hipcc, so the same flags the wheel uses,
`-O3`, gfx90a), both instantiations of
`<VPT=8, E=256, 4 warps, 16 B/ldg, 64-lane wave, int32 ids, bf16>`. The generic
arm's device body is untouched by this port — only which instantiation the
launcher picks changed — so its column is the shipped code:

| | generic loop | row-select | |
|---|---:|---:|---|
| static instructions | 611 | **464** | −24 % |
| `ds_bpermute` (whole kernel) | 25 | **20** | −20 % (in-loop 15 → 10 per k) |
| `s_waitcnt` (whole kernel) | 47 | **28** | −40 % |
| VGPRs | 37 | **32** | −5 registers |
| **the k-loop body itself** | **147–219 instr, 15 `ds_bpermute`, 21–27 `s_waitcnt`** | **55 instr, 10, 10** | **−70 % instructions per k-round** |

The last row is the one that matters on a latency-bound kernel: the whole-kernel
totals understate it because the prologue (loads, softmax) is shared. The generic
loop is that large because the compiler unrolled the 8-slot local argmax, the
dynamic-index clear and the three-shuffle butterfly into one body; the row-select
one is five rounds of two shuffles and a per-lane rescan.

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

### 5.1 The numeric gate: the two selections agree, in one binary

`topk_bench.py` on the image with the port: **66 configurations** (rows ∈ {1, 8,
512, 4096} × k ∈ {1, 8} × softmax/sigmoid × renormalize on/off × random and
tie-grid logits, plus two masked-row cases) — **all 66 bitwise identical**
(weights compared as raw int32, ids as integers) between `bias=None` and
`bias=zeros`, i.e. between the row-select and the generic loop.

Against the independent reference (softmax/sigmoid in fp32, iterated argmax,
ties → lowest expert): ids agree everywhere except the 48 slots of the masked
cases, which is **the harness, not the kernel** — a padded row is handed index
`-1` by both selections (same expression in both arms, and the two arms are
bitwise identical over the whole tensor) while the reference does not model the
mask. The count says it is exactly that: 24 slots = 3 padded rows × 8, in each of
the two masked cases and nowhere else. Weights agree to **6e-8** (the kernel's
`__expf` against torch's exact exp).

The harness now masks those rows, but that correction is **unverified**: its
re-run (`w3-probe-2`, one GPU) was queued behind other agents' sessions for the
whole window and cancelled without starting, so the last word here is the count
above, not a green re-run.

Through the **served engine**, against the same-image control the repair report
used (`justai130`, arm `c0`):

```
prefill: identical top-k ids 1274/1274 positions   max |Δ logprob| 0.000e+00 over 7081 entries
```

### 5.2 The kernel: −32 % per decode call, and the census proves it

rocprofv3, same load (24 sequential completions of 32 tokens, c=1), same flags,
same buckets (`topk_census.py`):

| grid (rows) | band | `justai130` µs/call | `justai120` µs/call | |
|---:|---|---:|---:|---|
| **64 (512)** | **decode** | **16.593** (30 041 calls) | **11.217** (30 040 calls) | **−32.4 %** |
| 128 (1 024) | capture / small prefill | 18.274 | 12.186 | −33.3 % |
| 1 024 (8 192) | prefill | 18.149 | 12.029 | −33.7 % |
| 32 768 (262 144) | prefill | 26.307 | 17.572 | −33.2 % |

The call count, workgroup (64×4) and grid are unchanged in the decode band — the
same launch, 5.4 µs cheaper. p50 16.640 → 11.200 µs.

### 5.3 Serving, c = 1

Same protocol as the repair report (aiperf 0.14.0, isl 1024, osl 256, 4
requests, 2 warmup, two passes), same pod, one arm.

| | `justai130` (pass 1 / 2) | `justai120` = W3 (pass 1 / 2) | |
|---|---:|---:|---|
| out tok/s | 92.547 · 92.489 | **95.533 · 95.544** | **+3.2 %** |
| ITL avg ms | 10.209 · 10.201 | **9.789 · 9.792** | **−4.1 %** |
| ITL p99 ms | 10.241 · 10.211 | 9.800 · 9.798 | −4.2 % |
| TTFT ms | 159.2 · 163.6 | 180.2 · 179.2 | +16/+20 — see below |

Against the production anchor `justai127` (83.63 · 83.88 tok/s) the chain is now
**83.75 → 95.53 tok/s, +14.1 %**.

Two caveats, stated rather than smoothed:

* **TTFT moved the wrong way by 16-20 ms** and this session cannot attribute it.
  The router's prefill band got *faster* (§5.2, 40 layers × ~6 µs ≈ 0.25 ms), so
  the change is not the cause this measurement can see; the same image's TTFT
  spread across sessions of this campaign is 13-20 ms (the repair report quotes
  173.8 · 167.0 for `justai130`, the session's own JSON export says 159.2 ·
  163.6). Treat TTFT here as not resolved to better than ±20 ms.
* **A co-tenant appeared mid-session** (another agent's `degen-diag-4` was
  admitted at ~23:45, between this session's two aiperf passes). The two passes
  agree to **0.01 %** and p99 stayed at 9.80 ms, which is the argument that it did
  not perturb the number — the same argument the repair report could not make for
  its `chain 3` arm (whose p99 blew to 19.8 / 28.7 ms).

### 5.4 Attribution: half of the step goes with the census

40 launches a step × 5.376 µs = **215 µs/step** removed, against the measured
**415 µs/step** (10.205 → 9.790 ms) — **52 % attributed**. The residual is what a
cross-image comparison cannot exclude; the other kernels both images share did
not move (`gemv_up` 15.242 → 15.380 µs/call, `moe_gemm_w4a8` 108.8 → 107.9), so
there is no codegen windfall to hide in. The one family that is not comparable is
`cross_device_reduce` (226 µs/call here against 67-94 in the earlier traces of
the *same* earlier image), which is the all-reduce the repair report already
found unattributable in a profiled trace.

### 5.5 Where the goal stands

The router now costs **40 × 11.2 = 449 µs of a 9 790 µs step (4.6 %)**. Deleting
it entirely would give 9.34 ms/step and **99.6 tok/s**: the "~100 tok/s" target
of the wave plan was the *whole* router, not a faster one. The next 0.5 ms/step
is not in this kernel: the router is 4.6 % of the step and the rest of the seam
is the GEMV/GEMM launches and the all-reduce.

## 6. What stays open

* **The corrected reference comparison** — the harness now models the masked rows
  (`-1`, scores kept); `w3-probe-2` was cancelled before it started, so the 48
  masked slots rest on the count in §5.1 rather than on a re-run.
* **M = 8 wall clock** — the profiled load is c=1, so the router at 8 rows is
  covered by the bitwise gate at rows=8 and by the torch-launch timing (14.05 µs
  row-select against 18.67 µs generic, an instrument with ±20 % noise), not by a
  trace. Same limitation the repair report recorded.
* **Blast radius.** The launcher now selects the row-wise path for *every* ROCm
  MoE launch with `THREADS_PER_ROW == 32`, no bias, and k ≤ 32 — not only this
  model. Shapes that keep the old loop by construction: a correction bias
  (DeepSeek-style), k > 32, masked/padded rows, sub-warp rows (128-expert bf16
  rows are 8 lanes wide) and pre-SM80 CUDA. The bitwise gate covers 1/8/512/4096
  rows, k ∈ {1, 8}, both scorings and renormalization on this model's 256-expert
  shape; a 512-expert model would land on `THREADS_PER_ROW == 32` too
  (`VPT = 16`) and is **not** covered by a measurement here.
* **The `n >= 5` degeneracy** of `REPORT-REPAIR.md` §6 is untouched: the bracket
  probe still reports corruption at n = 5 and n = 8 on this image (`3 cases
  wrong`), exactly as on the anchor. It is not this change's to fix, and this
  change does not make it worse.
* **The residual 48 % of the ITL gain** (§5.4) has no same-image control: the
  router has no runtime switch by design (a switch is what the repair report's §5
  caught lying). A same-image control would need a second image with the
  selection forced back to the generic loop, i.e. the `bias=zeros` trick at the
  engine level, which is not reachable from the served path.


## 7. Integration

| | |
|---|---|
| image | `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-b8d9baa54d-justai120` |
| digest | `sha256:6296e1da25ad1d2ccc077e46b97b8e51b4889c343ada606cdd3d58fa49b7e75c` (both tags of the build resolve to it) |
| built from | `b8d9baa54d`; `git diff b8d9baa54d..dc6aede5ec -- csrc vllm` is **empty**, so the image carries the merged code |
| merge | `gfx90a` fast-forwarded `745d9f5c30 → dc6aede5ec` in the `vllm-gfx90a` worktree (no force, no rewrite) |
| push | `git push git@github.com:aviallon/vllm.git gfx90a:gfx90a` → `745d9f5c30..dc6aede5ec`, fast-forward |

The push carries the W1/W2 commits too (`aec0d0b555`, `0abf3aef31`, `9aed6f74ef`,
`7575dfc943`, `92bfab1f1b`): they were the branch's unpushed base, they are the
+10.5 % this wave starts from, and the W3 commits cannot be separated from them
without rewriting measured history.

**The six W3 commits are unsigned.** The signing agent's passphrase prompt went
unanswered at 22:50 and again at 23:10 (the operator was on the message surface,
not at a terminal), and re-signing rewrites the SHA10 the image tag cites
(`b8d9baa54d`), so it is the operator's call whether to re-sign and rebuild or
accept the unsigned six. Recorded here rather than silently.

Coherence on the shipped image, c=1, every request correct and on-topic:
`17*23 → 391`, capitals, the Python one-liner, the French translation, 8/8. The
concurrency bracket reproduces the **pre-existing** `n >= 5` degeneracy
(`2/5` at n=5, `1/8` at n=8) exactly as the anchor does — unchanged, not this
change's to fix.
