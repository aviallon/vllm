# c=8 — the launch/under-fill ceiling of the 441 dense GEMMs: +3 %, and the axis is dead

**Verdict, first.** The dense bucket's cost *is* mostly per-launch (55 % of its
5.489 ms/step is a fixed ~6.8 µs each call pays whatever it reads), and 240 of
its 441 calls launch fewer workgroups than the part has CUs. But that cost is
**not collectable by a grouped dispatch**, and the number that says so is the
dependency graph's, measured from the trace's own launch order: of the 440
consecutive dense pairs in a step, **320 have another kernel between them (73 %),
40 are already running concurrently (9 %), and only 80 are serialised but
independent — the entire poolable set.** Their second calls total 0.514 ms/step,
so merging all 80 perfectly removes at most that much, not 3.011 ms. The
served ceiling is **54.9–55.3 tok/s/user, i.e. +3.0 % over 53.40**, and the
single-family deliverable Phase B would have built lands at +1.5 %.

Two more numbers, both measured, close the question:

* **there is no launch-hole defect.** The step is 96.2 % GPU-busy; every hole on
  every queue together is **0.687 ms/step (3.8 %)**; the eight holes wider than
  100 µs carry 0.112 of that, one 2.2 ms stall in one of 34 steps is 0.065, and
  the p50 hole is 6.4 µs.
* **the funnel is the dependency chain, not the width.** `lm_head` — one call,
  508.6 MB, 1294 workgroups — reads at **922 GB/s** in the same step, against the
  bucket's 396. That is the proof that 2.3× is physically available for these
  bytes; it is also proof that no amount of width in a *serialised* chain
  reaches it. 73 % of the dense sequence is strictly ordered, and each ordered
  step is a 4–33 µs kernel whose duration is its own bytes plus one ramp.

Phase B was **not started**: the measured ceiling does not justify it, and the
brief says so explicitly ("si ce plafond ne mène pas significativement au-dessus
de 53,4, dis-le"). No GPU session, no image, no kernel. This is that verdict.

Anchor: Qwen4-35B-A3B-W4A8, TP=2 on 2×MI210, `gfx90a`, c=8 = **53.40 tok/s/user
at ITL 18.75 ms**, c=1 = 102. Dense bucket = 441 `dense_gemm_n_kernel` calls,
**5.489 ms/step**, 2.174 GB of bf16 weight per step per rank.

---

## 1. What was measured, and on what

No GPU was used. The trace already on disk is rank 0's whole-lifetime
`rocprofv3 --kernel-trace` of the c=8 profile session:

`~/.local/share/w4a8-c8-band-evidence/c8-prof-1/2317_kernel_trace.csv` — 884 595
rows, 198.3 s, image `justai120` (path N + W1, i.e. *before* the fused MoE prep),
the same session `research/w4a8-c8-band/REPORT.md` §2 decomposes. The client
recordings in `research/w4a8-c8-band/evidence-c8-prof-1/` cut the decode window.

Tool: `tools/w4a8-c8-dispatch/analyze_dispatch.py` (five modes: `gaps`, `occ`,
`all`, `pairs`, `ceiling`). Its outputs are the evidence files in this
directory; every table below is copied from them, not recomputed by hand.

**Steps are cut at `_gumbel_sample_kernel` (one per forward) and only complete
steps are averaged.** That check is what makes the numbers below exact: every
complete step in this window is **1646 dispatches / 441 dense calls / 80 MoE
gemms**, identically, 34 times. Averaging a clock-cut window over an assumed
step count does not give that (with `--keep` 30, 34 and 40 the dense figure is
5.489, 5.489 and 5.488 ms/step, and the step is 18.04–18.12 ms — so the
existing analyses were not biased; this one is simply integer-exact).

**The trace's grid columns are in threads, not workgroups.** All 884 595 rows
have `Grid_Size` divisible by `Workgroup_Size` on every axis, and
`dense_gemm_n_kernel<1,1,2>` on `hc.inject` reports `(4352, 4)` where its plan
is (17 row blocks, 4 k-splits) × 256 threads. That is the reconciliation
`REPORT.md` §8.9 recorded as open, and it is what makes the occupancy table in
§3 possible at all.

---

## 2. Q1 — the holes: 0.687 ms/step, and nothing to win

```
wall step median 17.743 ms over 34 steps; mean 18.078, p99 26.41, min 16.90
mean step 18.078 ms; sum of kernel durations   19.012 ms/step  (105.2 % — two queues overlap)
GPU busy (interval union)  17.391 ms/step  (96.2 %)
GPU idle                    0.687 ms/step  (3.8 %)
idle is 86 holes/step: 2202 us, 345 us, 336 us, 233 us, 206 us, 197 us ... p50 6.4 us
  the 8 holes >100 us carry 0.112 ms/step of the 0.687
```

Read it three ways, all of which agree:

1. **The step is 96.2 % GPU-busy.** There is no dispatch-bound behaviour to
   recover: a perfect zero-hole step would move 53.40 to **55.5 tok/s/user**
   (+3.9 %), and that is the ceiling of the entire "launch holes" idea.
2. **The idle is one outlier plus 78 bubbles of ~6 µs.** The 8 holes wider than
   100 µs contribute 0.112 ms/step; the widest (2.2 ms, at 503.8 ms into the
   window, in the one 26.41 ms step) is a stall between requests, not a launch
   defect. Even if every remaining bubble vanished, 0.575 ms/step is left.
3. **The per-queue gap sums are a trap, and this is why they must not be
   quoted.** Queue 6 shows 5.120 ms/step of holes, queue 2 shows 10.360, queue 8
   shows 17.432 — adding them to 33.8 ms/step would be 187 % of the step.
   Queue 2/4/8 are idle most of the time *because* queue 6 is running, so their
   "holes" are not launch bubbles. Only the interval union over all queues is
   the GPU's dead time, and it is 0.687 ms.

The dense family's own 305–440 holes per step are 11.809 ms/step of *other
work*: the MoE, attention and the hyper-connection run inside those windows, and
the GPU is idle in only 0.290 ms/step of it. **Removing a dense launch buys its
own duration and nothing else.**

---

## 3. Q2 — the occupation per launch geometry

Resident capacity: 104 CUs × 4 waves = **416 waves**, and a 256-thread workgroup
is 4 waves, so **104 workgroups fill the machine**. `bw@G` is the part's own
measured streaming curve (`kBw` in the vendored kernel: a 64 MB read with G
workgroups → 684 GB/s at 68, 1439 at 256, 1478 at 416).

| family | mt | wg | waves | fill | n/step | µs | ms/step | MB | GB/s | bw@G | % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hc.inject | 1 | **68** | 272 | **65 %** | 80.0 | 13.38 | **1.071** | 4.46 | 333 | 684 | 49 % |
| gdn.in_proj_qkvz | 2 | 192 | 768 | 185 % | 30.0 | 33.22 | 0.997 | 25.17 | 757 | 1366 | 55 % |
| gdn.out_proj | 2 | 256 | 1024 | 246 % | 40.0 | 21.57 | 0.863 | 8.39 | 389 | 1439 | 27 % |
| hc.up | 2 | 256 | 1024 | 246 % | 81.0 | 10.62 | 0.860 | 4.19 | 395 | 1439 | 27 % |
| mlp.shared_expert.gate_up | 2 | **64** | 256 | **62 %** | 40.0 | 9.52 | 0.381 | 2.10 | 220 | 645 | 34 % |
| mlp.gate | 1 | **64** | 256 | **62 %** | 40.0 | 8.68 | 0.347 | 1.05 | 121 | 645 | 19 % |
| qsa.qkv_proj | 2 | 288 | 1152 | 277 % | 10.0 | 27.99 | 0.280 | 18.87 | 674 | 1446 | 47 % |
| mlp.shared_expert_gate | 1 | **1** | 4 | **1 %** | 40.0 | 6.37 | 0.255 | 0.004 | 1 | 10 | 6 % |
| mlp.shared_expert.down | 1 | 128 | 512 | 123 % | 40.0 | 4.40 | 0.176 | 1.05 | 238 | 1125 | 21 % |
| gdn.in_proj_b_a | 1 | **16** | 64 | **15 %** | 30.0 | 5.72 | 0.172 | 0.13 | 23 | 158 | 14 % |
| qsa.index_qk_proj | 1 | **80** | 320 | **77 %** | 10.0 | 8.81 | 0.088 | 2.62 | 297 | 801 | 37 % |
| **TOTAL** | | | | | **441.0** | | **5.489** | **2173.6** | **396** | | |

* **240 calls/step — 2.313 ms/step, 42 % of the bucket — launch fewer
  workgroups than there are CUs.** 70 of them (0.426 ms) cannot fill half the
  machine's waves.
* `hc.inject` is the case the brief named: **68 workgroups for 416 resident
  waves (65 %), 80 dispatches a step, 1.071 ms/step = 19.5 % of the bucket**, at
  333 GB/s. The `bw@G` column says a 68-workgroup *pure read* reaches 684 GB/s —
  the kernel gets 49 % of that, and the campaign's own same-pattern probe got
  434 GB/s (10.27 µs vs the 13.38 measured here) at the same grid.
* The 5 families at 246–277 % fill (out_proj, hc.up, qkvz, qkv_proj) are the
  opposite case: plenty of workgroups, and **27–55 % of the rate a grid of that
  size reaches**. Their per-workgroup payload is 16–65 KB, i.e. one to four
  rounds of loads — a launch that begins and ends inside a memory round trip.
  `lm_head`'s workgroups read 393 KB each and it reaches 922 GB/s.
* Aggregate: **2.174 GB/step over 5.489 ms = 396 GB/s = 25 % of the part's
  1.6 TB/s.** (This number is reproducible against an independent measurement:
  the W8A8-fused gate's isolated loop, which re-runs each family back to back,
  reports 2.174 GB over 5.074 ms = 428 GB/s for the same 11 families at n = 8 —
  so cold-vs-warm costs only 8 %, and the 396 is **not** a cache artefact.)

The whole-step census (`all-c8.txt`) is the context: **901 of the step's 1646
launches are shorter than 8 µs and carry 3.955 ms/step (21 % of kernel time);
769 are shorter than 5 µs and carry 3.177 ms/step (17 %).** The dense bucket is
the largest such family, not the only one.

---

## 4. Q3 — the ceiling of a grouped dispatch

### 4.1 What the bucket pays per launch

Calls-weighted two-term fit over the 11 geometries, r² = 0.918:

```
t = 6.83 us + bytes / 877 GB/s
-> 3.011 ms/step of the 5.489 is paid per LAUNCH whatever the call reads (55 %)
   2.478 ms/step is the stream at the marginal rate the bucket itself reaches
```

The in-serving control, on the same step, in the same stream: **`lm_head`, ONE
call, 508.6 MB, 1294 workgroups → 0.551 ms/step → 922 GB/s.** So the part can
serve this bucket's bytes 2.3× faster than the bucket does, and it demonstrably
does so for the one call whose work per launch is large.

### 4.2 How many launches the dependency graph actually lets you pool

This is the measurement that decides the axis, and it is readable straight out
of the trace's launch order — no model source needed:

```
consecutive dense pairs: 440.0/step
  back-to-back:      80.0/step (18 %), the second call's duration  0.514 ms/step
      mlp.shared_expert.down -> mlp.shared_expert_gate   40.0/step  0.255 ms
      gdn.in_proj_qkvz       -> gdn.in_proj_b_a          30.0/step  0.172 ms
      qsa.qkv_proj           -> qsa.index_qk_proj        10.0/step  0.088 ms
  already parallel:  40.0/step ( 9 %), `gate_up -> mlp.gate`, 0.347 ms/step
  dependency:       320.0/step (73 %), the second call's duration  4.613 ms/step
      hc.inject -> hc.up (80/step), out_proj -> hc.inject (40), hc.up -> gate_up (40), ...
```

* **80 launches/step is the entire poolable set**, and their second calls total
  **0.514 ms/step** — that is the arithmetic upper bound on what merging them
  can remove, before paying for the bytes the merged launch still reads.
* **40 pairs are already concurrent** (`gate_up` on queue 2 while `mlp.gate` runs
  on queue 6): pooling those would *lengthen* the step.
* **320 pairs have a kernel between them** — a dependency (the hyper-connection's
  `_hc_silu`, the all-reduce, `topkGating`, the shared-expert `silu`) that a
  grouped launch is not allowed to skip.

### 4.3 The ceiling, priced

Per-launch term 6.83 µs from the fit; stream 2.174 GB. Columns are the rate the
pooled launches would have to reach: the fit's own marginal (877 GB/s),
`lm_head`'s in-serving 922, and the probe's 1426/1478 (a hard upper bound that
needs a wide grid).

| launches left | fit marginal | lm_head 922 | probe 1426 | probe 1478 |
|---|---:|---:|---:|---:|
| 441 (today) | 5.489 ms | 5.367 | 4.534 | 4.481 |
| **361 — the 80 legal merges** | **4.942** | **4.821** | 3.988 | 3.935 |
| ~240 — a per-layer regrouping | 4.116 | 3.995 | 3.162 | 3.109 |
| 40 — one per layer (**megakernel**) | 2.751 | 2.629 | 1.797 | 1.744 |
| 1 — one per step (**megakernel**) | 2.485 | 2.363 | 1.530 | 1.477 |

as served ITL / tok per user, baseline ITL 18.75 ms = 53.40:

| launches left | fit marginal | lm_head 922 | probe 1426 | probe 1478 |
|---|---:|---:|---:|---:|
| 441 (today) | 18.75 / 53.3 | 18.63 / 53.7 | 17.80 / 56.2 | 17.74 / 56.4 |
| **361 — the 80 legal merges** | **18.20 / 54.9** | **18.08 / 55.3** | 17.25 / 58.0 | 17.20 / 58.2 |
| ~240 — a per-layer regrouping | 17.38 / 57.5 | 17.26 / 57.9 | 16.42 / 60.9 | 16.37 / 61.1 |
| 40 — one per layer | 16.01 / 62.5 | 15.89 / 62.9 | 15.06 / 66.4 | 15.00 / 66.6 |
| 1 — one per step | 15.75 / 63.5 | 15.62 / 64.0 | 14.79 / 67.6 | 14.74 / 67.8 |

Two rows of that table are fiction and are marked as such: the `441` row's
probe columns describe launches that each get a rate no 68-workgroup launch can
reach, and every `probe` cell in the `361`/`240` rows assumes the merged launch
recovers the *whole* per-launch term and *also* jumps to a 208-workgroup rate.
The honest band for the only implementable row (361) is **54.9–55.3 tok/s/user**.

**The verdict.** +0.55 to +0.78 ms/step, i.e. 53.40 → **54.9–55.3 tok/s/user,
+3.0 %**, with the whole bucket's ideal 2.3× available only to a design that
collapses the chain to a handful of launches. Two levers in the same bucket have
already been measured at +1.7 ms (W8A16) and +1.5 ms (LDS staging), both
*negative*; the neutral one (W8A8) was −0.8 %. A +3 % ceiling with new-kernel,
numeric, degeneracy and census work behind it is not a campaign — and Phase B's
single family (one merge per layer, 40 launches) is **+0.27 ms/step, +1.3-1.5 %**,
below the run-to-run spread of the A/B that would judge it (both passes of one
arm agreed to 0.4–1.1 % on 10 % arms, `REPORT.md` §5.1, but a 1.5 % arm is
inside that noise).

### 4.4 What would actually pay, and why it is out of scope

The 3.011 ms/step per-launch term is real; the only design that collects it is a
**persistent kernel that consumes the whole step's dense task list in dependency
order** (rows `40` and `1` above: 62–68 tok/s/user). That is a megakernel with a
dependency counter per task, replacing the cudagraph's per-kernel launches — a
framework, which the brief excludes ("pas un framework"), and which would also
have to absorb attention (3.36 ms), the MoE gemms (3.20 ms) and the all-reduce
(1.00 ms, 82 launches at **4 workgroups**) to be worth its risk, because those
run *between* the dense stages and any dense-only megakernel would still have to
wait for them.

If someone does want to attack the *rate* rather than the launch count, the
trace points at only one place where the two coincide: the 4 families at 246–277 %
fill that reach 27–55 % of `bw@G` (out_proj, hc.up, qkvz, qkv_proj — 2.999 ms/step
together). Their workgroup payload is 16–65 KB. That is a tiling/pipelining
question inside one kernel, not a dispatch question, and the three levers already
measured in this campaign (`REPORT-PATHL-SERVING`, `REPORT-PATHI-FINAL`,
`REPORT-PATHL-INT8`) all attacked exactly that and lost.

---

## 5. Findings, and method defects I did not paper over

1. **`REPORT.md` §8.9's open reconciliation is resolved: the trace's grid columns
   are threads.** The proof is in §1 (100.00 % of 884 595 rows divisible, plus the
   `hc.inject` cross-check). Everything in §3 depends on it.
2. **The brief's "roccprofv3 inflate le step 1.72×" is a misreading of a measured
   `+1.72 ms`.** `REPORT-PATHI-FINAL.md` §2 reports W8A16 costing "+1.72 ms per
   step (18.4 → 20.1 ms)" — a step *cost*, not an inflation factor. The profiler's
   real cost here is **+3.3 % on the ITL p50** (17.208 unprofiled vs 17.772 traced)
   and **+2.2 % on the mean** (18.942 → 19.357), and this trace's step (18.08 ms)
   is consistent with both. Quoting 1.72× would have made every µs in this report
   70 % too small.
3. **The bucket is 441 calls/step; `REPORT.md` §0 says 428.** The signature check
   is exact: every complete step has 441 `dense_gemm_n_kernel` dispatches,
   1646 total. The family table sums to 441 (80 + 80 + 40 + 40 + 40 + 40 + 40 +
   30 + 30 + 40 + 10 + 10, minus the one 40/step family that stays on
   hipBLASLt — `mixer.down`, whose geometry is indistinguishable from `mlp.gate`'s,
   so both are drawn here as `mlp.gate`'s 1.05 MB). 2.174 GB/step agrees with the
   W8A8 gate's independent 2.174 GB, which is the check that the family set is
   right. The 428 in `REPORT.md` is not reproducible from this trace.
4. **`REPORT.md` §2's "6.613 ms dense bucket" is a bucket definition, not a
   discrepancy**: it counts the whole `linear` bucket including `lm_head`'s
   hipBLASLt call. Measured here: 5.489 (routed `dense_gemm_n`) + 0.551
   (`lm_head`) = 6.040, and the extra in `REPORT.md` is the remaining hipBLASLt
   calls. The per-step normalisation I feared (`REPORT.md` §1.1) is **not** in
   error: with the fixed window that trace has 30 complete steps out of 32 cuts, so its
   30-step normalisation was right.
5. **A 2.2 ms stall sits inside one of the 34 decode steps** (step 26.41 ms,
   at 503.8 ms into the window) and it is not a launch bubble — it is a gap with
   no kernels at all on any queue. It is 1.2 % of the step's mean and it is the
   single largest contiguous idle interval in the whole window. Not investigated
   (a request-boundary stall is another workstream's), but nobody should quote
   "the c=8 step is 17.75 ms" as a tail-free fact.
6. **`_grouped_gemma_rmsnorm_kernel` and the `_hc_*` seam run at 4.2–4.5 µs on
   32 workgroups, 241.8 dispatches/step, 1.045 ms/step.** They are the same
   defect class as `hc.inject` and they are *not* in the dense bucket, so a
   grouped-dispatch design scoped to dense would not touch them.

---

## 6. Evidence

* `tools/w4a8-c8-dispatch/analyze_dispatch.py` — the five modes.
* `research/w4a8-c8-dispatch/{gaps,occ,pairs,ceiling,all}-c8.txt` — the outputs
  every table above is copied from.
* `~/.local/share/w4a8-c8-band-evidence/c8-prof-1/2317_kernel_trace.csv` (242 MB,
  rank 0, whole lifetime) — the input; regenerable from
  `tools/w4a8-c8-profile/specs/c8-prof-1.toml`, too big for git.
* `research/w4a8-c8-band/REPORT.md` §2 / §6 — the profile this one corrects and
  extends; `REPORT-PATHI-FINAL.md`, `REPORT-PATHL-SERVING.md` — the two dead
  width levers; `vllm-w8a8-fused/research/w4a8-w8a8-fused/REPORT.md` §4 — the two
  probes (8-byte-per-lane reads reaching 881–899 GB/s at 288–1152 workgroups,
  and the 16×16×16 int8 MFMA at 94 % of bf16) that bound the same axis from the
  other side.
