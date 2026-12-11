# DENSE-LINEAR-GATE — phase 2, step 0: the gate

Status: **measurement, one dispatcher change implemented and validated, no
kernel written.** This file is the gate `DENSE-LINEAR-PROPOSAL.md` §6 asks for:
it re-measures the shipped dense-linear path outside the profiler, says which
shapes already have a better implementation available than the dispatcher
chooses, and fixes the target a new kernel must beat.

Everything below is measured on aragorn's MI210 (gfx90a, 104 CUs, clocks
locked at STABLE_PEAK 1700 MHz / 1600 MHz HBM) in `gpu-test` sessions, image
`v0.31.1rc0-987685cbd8-justai124` — the same image the dense bucket was
profiled on. No model weights: the 16 shape families of the proposal's §1 are
benchmarked as synthetic bf16 GEMMs, which is what the dispatcher sees.

Sessions (all finished and `done`, logs under
`~/.local/share/w4a8-dense-gate/evidence-gate{2,3,5,7}/`):

| session | what it ran |
|---|---|
| `w4a8-dense-gate1` | first harness, died on a shadowed variable name (no result) |
| `w4a8-dense-gate2` | protocol A (per-rep events + write flush), full sweep |
| `w4a8-dense-gate3` | protocol B (graph replay + read flush), full sweep — **the numbers quoted here** |
| `w4a8-dense-gate4` | fix validation attempt, died on `importlib.reload` (no result) |
| `w4a8-dense-gate5` | fix A/B through the dispatcher + head numerics |
| `w4a8-dense-gate6` | diagnosis of a stale bytecode cache in the pod |
| `w4a8-dense-gate7` | guard tests against the patched tree |

---

## 0. Short answer

1. **The shipped path is not leaving a generic win on the table.** At n = 1,
   `wvSplitK` (the shipped choice for all 443 non-`lm_head` modules) is the
   fastest of the implementations present in the image on 11 of the 14 distinct
   (M, K) pairs, at 33-1403 GB/s over the thirteen with a meaningful byte
   count (`shared_expert_gate` reads 4 kB and wins at 1 GB/s by construction).
   `F.linear` never wins at n = 1 (1.1× to 11.6× slower, and 1.2-4.8× on
   everything between the head and the 4 kB weight), and aiter's `tuned_gemm`
   is 2× slower again where it runs at all.
2. **The one exception is `lm_head`, and it is worth fixing without a kernel.**
   A single row against a weight over the skinny weight cap streams at
   1028 GB/s on `wvSplitK` and **1295 GB/s on `LLMM1`** — a kernel that already
   exists in this tree but that the dispatcher can never reach, because the
   `wvSplitK` branch above it matches first. Cost at c=1: 494.9 µs → 392.6 µs.
   Implemented as a branch-order change gated on the weight cap; measured
   through the dispatcher it is **494.4 → 365.0 µs, −129 µs/step**, −3.1 % of
   the dense bucket and −0.96 % of the c=1 step.
3. **Preferring LLMM1 everywhere at n = 1 would be a net loss** (+0.200 ms per
   step): it is 0.74-0.98× `wvSplitK` on the ten smaller families that have a
   number. The narrow, cap-scoped rule is the whole win.
4. **At n ≥ 6 the cliff is real and nothing in the image fixes it.** The
   families lose 2× to 8× of their n = 1 streaming rate: `mlp.gate` 275 → 67
   GB/s, `shared_expert.gate_up` 422 → 121, `qsa.qkv_proj` 1403 → 578. Of the
   9.08 → 7.81 ms a best-of-everything replay claims (−14 %), **98 % is one
   family**: `mlp.shared_expert_gate` (M = 1) going through the fork's
   unit-output fp32 reduction, which is a flag (`VLLM_ROCM_UNIT_OUTPUT_GEMM_
   REDUCTION=1`) and not a kernel. `aiter.tuned_gemm` contributes 1-5 % and
   never touches the floor. **The L1 kernel is necessary**, and its target is
   the n = 1 per-family rate of §2, not the 1.6 TB/s roofline (which only the
   four largest weights approach even at n = 1).
5. **The per-dispatch floor is GPU-side and survives.** A 4 kB weight costs
   3.75-3.99 µs on `wvSplitK` with the weight cold and the host out of the way,
   so the "45 % of the bucket is a floor" claim is a kernel property, not a
   launch artifact. A new kernel's fixed cost has to get under ~2 µs to matter,
   and that is worth 1.7 ms/step at c=1 on its own.
6. **The gfx90a `n == 5` exclusion is right as a blanket rule** — dropping it
   costs +6.95 ms/step with the weight cap still in force (+8.56 ms if the cap
   goes too), the largest single term being `hc.up`/`mixer.up` at +4.54 ms
   because n = 5 means five passes over a 4.19 MB weight — **but wrong for the
   four small families**, where `wvSplitK` at n = 5 is 1.3-4.8× faster than the
   `F.linear` the exclusion forces: −2.20 ms/step at c = 5, unclaimed.

---

## 1. The protocol, and why the first one was wrong

The bucket is weight-streamed, so every timed call has to start with the weight
cold — but a weight is read *once* per step, and the MI210's 8 MB L2 holds
`mlp.gate`'s 1 MB whole. A back-to-back loop therefore measures the L2, not the
step.

Protocol A timed each call between two HIP events with a 64 MB *write* flush in
front of the pair. It reproduced `lm_head` (505.8 µs against the trace's
494-502) and was wrong by a constant ~10 µs everywhere else: `mlp.gate` 14.24 µs
against 4.0-4.2 in the trace, `shared_expert_gate` 13.44 against 4.0-4.8. Two
causes, and both are visible in the data: the 64 MB write leaves the L2 full of
dirty lines whose write-back is charged to the call that evicts them, and a
per-rep event pair leaves the host's dispatch inside the timed interval.

Protocol B (the one quoted here) removes both. It captures a CUDA graph of
`[read-flush; call] × R` and replays it, then subtracts a captured graph of
`[read-flush] × R`. A read leaves clean lines, so eviction costs nothing; the
graph takes the host out of the loop; and R calls amortise the surface
a graph adds per node. The check is against the c=1 trace of the proposal's
§3.1 — a cold, independent, differently-instrumented reference:

| family (n = 1) | gate cold | c=1 trace | delta | protocol A |
|---|---:|---:|---:|---:|
| `lm_head` | 496.12 | 494.0-502.0 | −1.88 | 505.85 |
| `ple.kv_proj` | 31.82 | 34.4 | −2.57 | 54.16 |
| `gdn.in_proj_qkvz` | 17.54 | 21.1-22.4 | −4.21 | 40.24 |
| `qsa.qkv_proj` | 13.39 | 16.6 | −3.21 | 38.24 |
| `gdn.out_proj`/`qsa.o_proj` | 9.73 | 9.4-10.1 | −0.02 | 46.08 |
| `hc.inject` | 7.75 | 6.4-8.5 | +0.30 | 41.52 |
| `hc.up`/`mixer.up` | 9.29 | 8.6-9.8 | +0.10 | 41.28 |
| `qsa.indexer.index_qk_proj` | 5.41 | 4.6 | +0.81 | 40.96 |
| `mlp.shared_expert.gate_up` | 5.20 | 4.5-4.8 | +0.55 | 38.96 |
| `mlp.shared_expert.down` | 5.07 | 4.0-4.2 | +0.97 | 38.56 |
| `mlp.gate` | 3.85 | 4.0-4.2 | −0.24 | 64.16 |
| `gdn.in_proj_ba` | 2.77 | 4.5-4.6 | −1.78 | 41.84 |
| `mlp.shared_expert_gate` | 3.25 | 4.0-4.8 | −1.15 | 39.76 |

Mean absolute deviation: **1.37 µs for protocol B against 31.4 µs for protocol
A.** The four largest families land 2-4 µs *below* the trace, which is the
expected direction: the trace's dispatch duration includes a dispatch gap that
a graph replay does not. Protocol A is kept in the tooling and in the CSV so
the delta is measured, not asserted.

The end-to-end check is the replay itself: 444 dispatches at the measured n = 1
costs give **3.696 ms**, against the trace's 3.986 ms (−7 %). That residual is
the same dispatch-gap effect plus the fact that a serving step interleaves other
kernels between these GEMMs.

---

## 2. n = 1: who is fastest, per shape (the c=1 regime)

Times are per-call GPU µs (protocol B). For the ten families under 16 MB of
weight that is the cold number; the four above it (`in_proj_qkvz`,
`qkv_proj`, `ple.kv_proj`, `lm_head`) report the L2-warm one, because 16 MB is
already twice the L2 and flushing in front of them would measure the flush.
`GB/s` counts the weight bytes read per call. `best` is over the
implementations that ran, excluding the dispatcher itself (which is the shipped
decision, not an alternative).

| family | /step | shipped | us | GB/s | LLMM1 | F.linear | aiter_tgemm | best |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `hc.inject` | 80 | wvSplitK | 7.39 | 603 | 7.73 | 17.16 | 17.00 | wvSplitK (7.39) |
| `hc.up/mixer.up` | 81 | wvSplitK | 8.25 | 509 | 8.12 | 10.20 | 10.52 | LLMM1 (8.12) |
| `mixer.down` | 1 | wvSplitK | 7.55 | 555 | 7.72 | 12.40 | 12.56 | wvSplitK (7.55) |
| `mlp.gate` | 40 | wvSplitK | 3.82 | 275 | 4.08 | 18.12 | 17.56 | wvSplitK (3.82) |
| `mlp.shared_expert_gate` | 40 | wvSplitK | 3.75 | 1 | nan | 43.31 | nan | wvSplitK (3.75) |
| `mlp.shared_expert.gate_up` | 40 | wvSplitK | 4.96 | 422 | 5.68 | 18.16 | 18.64 | wvSplitK (4.96) |
| `mlp.shared_expert.down` | 40 | wvSplitK | 5.17 | 203 | 6.04 | 6.75 | 7.36 | wvSplitK (5.17) |
| `gdn.in_proj_qkvz` | 30 | wvSplitK | 18.09 | 1391 | 21.66 | 33.71 | 38.04 | wvSplitK (18.09) |
| `gdn.in_proj_ba` | 30 | wvSplitK | 3.99 | 33 | 3.48 | 18.88 | nan | LLMM1 (3.48) |
| `gdn.out_proj/qsa.o_proj` | 40 | wvSplitK | 8.51 | 985 | 10.17 | 17.17 | 19.20 | wvSplitK (8.51) |
| `qsa.qkv_proj` | 10 | wvSplitK | 13.46 | 1403 | 16.64 | 28.38 | 32.32 | wvSplitK (13.46) |
| `qsa.indexer.index_qk_proj` | 10 | wvSplitK | 5.66 | 464 | 7.69 | 15.21 | 18.36 | wvSplitK (5.66) |
| `ple.kv_proj` | 1 | wvSplitK | 31.87 | 1316 | 33.23 | 54.32 | 54.68 | wvSplitK (31.87) |
| `lm_head` | 1 | wvSplitK | 494.88 | 1028 | 392.64 | 541.52 | 540.73 | LLMM1 (392.64) |

Verdicts that matter:

* **`wvSplitK` is right 11 times out of 14.** No generic substitution exists.
* **`lm_head` at n = 1 is the exception** — 494.9 µs on `wvSplitK`, 392.6 on
  `LLMM1` (1.26×, 1028 → 1295 GB/s). See §4.
* `gdn.in_proj_ba` (M=32, K=2048) and `hc.up` (M=8192, K=256) are the other two
  places `LLMM1` is marginally ahead (1.14× and 1.02×), on 0.13 MB and 4.19 MB
  of weight. Both are inside a 40-dispatch family: **+15 µs and +10 µs per
  step, i.e. noise-level, and not worth a second rule** — `LLMM1` is 0.74-0.98×
  on the ten other families that have a number (`shared_expert_gate` has m = 1,
  which LLMM1 cannot take).
* **The floor is visible in that table** as `mlp.shared_expert_gate`
  (4 kB of weight, 3.75 µs), `mlp.gate` (1 MB, 3.82 µs) and
  `gdn.in_proj_ba` (0.13 MB, 3.99 µs). Those three are 110 of the 444
  dispatches (24.8 %) and cost ~3.9 µs each — 0.43 ms, 11.6 % of the bucket's
  time — while streaming 46 MB/step of 2.73 GB (1.7 %). Their unique weights
  total 1.2 MB.

---

## 3. n ≥ 6: the cliff, and the target

| family | /step | shipped | us | GB/s | best available | us | GB/s | n=1 GB/s |
|---|---:|---|---:|---:|---|---:|---:|---:|
| `hc.inject` | 80 | F.linear | 15.88 | 281 | F.linear | 15.88 | 281 | 603 |
| `hc.up/mixer.up` | 81 | F.linear | 10.80 | 388 | F.linear | 10.80 | 388 | 517 |
| `mixer.down` | 1 | F.linear | 12.24 | 343 | F.linear | 12.24 | 343 | 555 |
| `mlp.gate` | 40 | F.linear | 15.69 | 67 | F.linear | 15.69 | 67 | 275 |
| `mlp.shared_expert_gate` | 40 | F.linear | 44.16 | 0 | unitout_reduce | 12.76 | 0 | 1 |
| `mlp.shared_expert.gate_up` | 40 | F.linear | 17.28 | 121 | F.linear | 17.28 | 121 | 422 |
| `mlp.shared_expert.down` | 40 | F.linear | 7.24 | 145 | aiter_tgemm | 6.90 | 152 | 203 |
| `gdn.in_proj_qkvz` | 30 | F.linear | 38.64 | 651 | aiter_tgemm | 38.60 | 652 | 1391 |
| `gdn.in_proj_ba` | 30 | F.linear | 18.91 | 7 | F.linear | 18.91 | 7 | 38 |
| `gdn.out_proj/qsa.o_proj` | 40 | F.linear | 18.28 | 459 | aiter_tgemm | 18.20 | 461 | 985 |
| `qsa.qkv_proj` | 10 | F.linear | 32.64 | 578 | F.linear | 32.64 | 578 | 1403 |
| `qsa.indexer.index_qk_proj` | 10 | F.linear | 15.62 | 168 | F.linear | 15.62 | 168 | 464 |
| `ple.kv_proj` | 1 | F.linear | 55.80 | 752 | aiter_tgemm | 55.00 | 763 | 1316 |
| `lm_head` | 1 | F.linear | 553.97 | 918 | F.linear | 553.97 | 918 | 1295 |

* **Shipped at n = 8**: 9.082 ms on a 444-dispatch replay (the serving trace
  says 12.258 ms for ~524 dispatches and a colder cache — the two bracket the
  truth; the per-family GB/s is the comparable quantity).
* **Best of what the image has**: 7.807 ms (−14 %), and it is not what it
  looks like. `mlp.shared_expert_gate` going from 44.16 to 12.76 µs is
  40 × 31.4 µs = **−1.256 ms of that −1.275 ms**; the rest is
  `aiter.tuned_gemm` at 0.1-5 % on four families. The first is a flag the fork
  already has (`VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`, the m = 1 fp32 dot,
  off by default and placed after the skinny block on purpose — see the
  comment at `utils.py:620`); the second is not a lever on this part (§5).
* **The last column is the target.** A kernel that streams each family at its
  own n = 1 rate would take the 444-dispatch replay from 9.08 ms to
  **3.57 ms**. That is the number to hold the L1 kernel to, per family, not a
  global GB/s figure: `qsa.qkv_proj` already reaches 1403 GB/s at n = 1 while
  `mlp.gate` reaches 275 and `shared_expert.down` 203, and at n = 8 they fall to
  578, 67 and 145.

A second, unlooked-for target: `wvSplitK`'s n-vector spreads are not monotone.
`hc.up` (M=8192, K=256) costs 8.25 µs at n = 1, **51.27 µs at n = 3**, 14.73 at
n = 4; `gdn.in_proj_qkvz` costs 18.09 / 37.27 / **93.20** / 23.80 µs at
n = 1/2/3/4. The `N_p2` tile choice makes n = 3 the worst point of the decode
range — worse than n = 8 on some shapes — so a kernel aimed only at n ≥ 6 would
leave that behind. A kernel that covers n = 1…8 and is monotone in n is worth
more than one that only fixes the tail.

---

## 4. The one dispatcher change, implemented and validated

**What.** In `rocm_unquantized_gemm_impl`, a single row against a weight above
`_skinny_gemm_max_weight_bytes()` now takes `LLMM1` instead of `wvSplitK`:
`use_llmm1` gains `weight.nbytes > _skinny_gemm_max_weight_bytes()` and its
call site moves above the `wvSplitK` one. The cap is not a new number — it is
the quantity the `lm_head` guard already keys on, so there is still exactly one
place that decides "too big for the skinny path".

**Why the ordering had to be qualified.** Putting `LLMM1` first unconditionally
costs **+0.200 ms** per step (it is 0.74-1.14× on the other thirteen:
worse on ten, ahead on `gdn.in_proj_ba`, `hc.up` and — the whole point — the
head).
Restricted to the over-cap weight it is the reverse: **−102 µs** from the
per-family table, **−129 µs** measured end to end through the dispatcher.

**The A/B, through the dispatcher, same protocol.** Shipped
`rocm_unquantized_gemm_impl` versus the patched decision, one row, cold:

| family | /step | shipped µs | patched µs | delta | µs/step |
|---|---:|---:|---:|---:|---:|
| `hc.inject` | 80 | 8.85 | 8.20 | −0.65 | −52 |
| `hc.up` | 80 | 9.85 | 9.97 | +0.12 | +9 |
| `mlp.gate` | 40 | 4.95 | 4.39 | −0.57 | −23 |
| `gdn.in_proj_qkvz` | 30 | 19.74 | 20.49 | +0.75 | +22 |
| `gdn.in_proj_ba` | 30 | 4.23 | 3.48 | −0.75 | −22 |
| `qsa.qkv_proj` | 10 | 16.25 | 15.46 | −0.79 | −8 |
| `ple.kv_proj` | 1 | 36.24 | 34.97 | −1.26 | −1 |
| `lm_head` | 1 | **494.37** | **364.99** | **−129.38** | **−129** |
| *(other 8 families)* | 172 | — | — | ±0.8 | ±30 |
| **bucket at c=1** | **444** | **4.201 ms** | **4.016 ms** | | **−0.186 ms** |

Every row except `lm_head` moves by less than the run-to-run spread (± 0.8 µs;
the same families differ by 10-15 % between two sessions). The bucket total
therefore carries −56 µs of movement on families the change does not touch, and
only **−129 µs** of the −0.186 ms is attributable: **−3.1 % of this bucket,
−0.96 % of the 13.40 ms c=1 step.** The absolute bucket figure (4.201 ms) is
above the gate's (3.696 ms) because the two runs were separate; the per-shape
delta is what is worth reading, and only `lm_head`'s is outside the noise.

**Numerics of the swap**, on `lm_head`'s real shape ([124160, 2048], one row),
against a chunked fp32 reference:

| kernel | max abs err | mean abs err | of max\|y\| | cosine |
|---|---:|---:|---:|---:|
| `LLMM1` | 7.49e-2 | 1.12e-2 | 3.4e-3 | 0.99999523 |
| `wvSplitK` | 6.25e-2 | 5.11e-3 | 2.9e-3 | 0.99999863 |
| `F.linear` | 6.25e-2 | 5.11e-3 | 2.9e-3 | 0.99999875 |

LLMM1's worst-case error is the same class (3.4e-3 of the output's magnitude
against 2.9e-3) and its mean error is 2.2× larger. That is a bf16 GEMM
summation-order difference on the head's logits — the doctrine accepts it and
the performance case is measured — but it is the head, so it is stated rather
than buried.

**Tests.** `tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py`
gains `test_n1_over_cap_takes_llmm1`, which asserts the new branch is taken for
an over-cap single row, is *not* taken under the cap, is *not* taken when
`m % 4 != 0`, and never at n = 4 — and that the output is within 1e-2 of
max|y| of `F.linear`. It passes against the patched tree (verified in-pod, with
the pod's own bytecode cache cleared — without that the pod keeps importing the
stock module and the test passes for the wrong reason).

The file has **two pre-existing failures on gfx90a**, reproduced on the stock
image before the patch was installed:
`test_n5_big_weight_dispatch[1-True]` and
`test_guard_no_op_where_it_must_be[shape1-5-True]` both assert that a raised
weight cap makes n = 5 take the skinny path, which `not (on_gfx90a() and
n == 5)` forbids unconditionally on this part. They are not caused by this
change and are **not** touched here — a failing test that encodes a MI355X
assumption is a finding, not something to edit green.

---

## 5. Measured answers to the proposal's open questions

**Q2/Q4 — the `n == 5` exclusion.** `wvSplitK`'s n = 5 cost is n passes over
the weight, so it depends entirely on the weight size:

| family | /step | `wvSplitK` @5 | `F.linear` @5 | delta/step |
|---|---:|---:|---:|---:|
| `lm_head` | 1 | 2159.46 | 550.92 | +1609 |
| `gdn.in_proj_qkvz` | 30 | 111.24 | 38.44 | +2184 |
| `gdn.out_proj`/`qsa.o_proj` | 40 | 36.73 | 19.56 | +687 |
| `hc.inject` | 80 | 24.60 | 15.98 | +690 |
| `hc.up`/`mixer.up` | 81 | 65.54 | 9.47 | +4541 |
| `qsa.qkv_proj` | 10 | 74.69 | 32.72 | +420 |
| `mlp.shared_expert.down` | 40 | 19.56 | 7.12 | +498 |
| `ple.kv_proj` | 1 | 169.92 | 49.68 | +120 |
| `mlp.gate` | 40 | 9.93 | 18.04 | **−324** |
| `mlp.shared_expert_gate` | 40 | 9.12 | 43.51 | **−1375** |
| `gdn.in_proj_ba` | 30 | 9.88 | 20.24 | **−311** |
| `mlp.shared_expert.gate_up` | 40 | 15.30 | 20.04 | **−190** |
| `qsa.indexer.index_qk_proj` | 10 | 17.59 | 17.72 | −1 |
| **all 444** | | | | **+8557** |

`lm_head`'s +1.61 ms row would not actually be incurred by dropping the
exclusion alone: at 508.6 MB the weight cap already refuses `wvSplitK` from
n = 2, so removing the n == 5 clause changes nothing for it — the +8.56 ms total
is the "drop the exclusion *and* the cap" figure, "+6.95 ms" the exclusion
alone. It is quoted both ways for that reason.

So the blanket exclusion is correct, and the four small families
(`mlp.gate`, `shared_expert_gate`, `in_proj_ba`, `shared_expert.gate_up`) are
leaving **−2.20 ms/step** on the table at c = 5, where today the *whole* bucket
falls off the skinny path. The rule that separates them is not "n == 5" but
"n passes over this weight are cheaper than the fall-through's floor", which is
a shape table, not a one-liner — and the L1 kernel makes it moot by being good
at n = 5. Recorded, not implemented.

**Q on aiter.** `aiter.ops.triton.gemm_a16w16` **cannot run on gfx90a at all**:
it asserts `Required config file doesn't exist: …/configs/gfx90a/triton/gemm/
gemm_a16w16/DEFAULT.json`. `aiter.tuned_gemm` does run, at 50-90 µs at n ≤ 4
(2-10× worse than `wvSplitK`) and 0-2 % better above. **aiter is not a lever on
this part.**

**A win at c ≥ 6 that is one environment variable.** `mlp.shared_expert_gate`
is 40 dispatches of a `[1, 2048]` weight — 4 kB, 0.13 % of the bucket's bytes,
9 % of its dispatches. At n ≤ 5 the skinny block takes it (and is right to);
at n ≥ 6 it falls to `F.linear`, which spends 43.5 µs on a 2048-wide dot
because the solution pads the output tile to 64 and runs 2 workgroups on 104
CUs. The fork's `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1` path — an fp32 dot,
already written and already placed after the skinny block so it cannot touch
n ≤ 5 — does it in **12.76 µs**, and is off by default. That is
40 × 31 µs = **−1.26 ms/step at c ≥ 6** for a deployment flag and no code.
Measured at n = 6, 8, 16 and 32 (12.80 / 12.76 / 16.44 / 13.96 µs): it is the
only family in the bucket where the fix already exists.

**Q2 — `lm_head` in scope.** Yes, and it is the one place where a change pays
without a kernel: 19 % of the bucket's bytes, 13.4 % of its time in this replay (12.4 %
of the trace's 3.986 ms), and the only shape that reaches 1295 GB/s. §4.

---

## 6. The target the L1 kernel must beat

Per family, from §2 and §3: the time to beat at n = 1 is the *best measured*
one (for three families that is LLMM1, for the head it is LLMM1 after a kernel
that does not exist yet would be unfair — it is what is reachable today); the
GB/s to beat is the same family's n = 1 rate, which a weight-streamed kernel
already reaches there, so it is a demonstrated rate and not a wish.

| family | M | K | MB | n=1 target | n≥6 target (GB/s) | now at n=8 |
|---|---:|---:|---:|---:|---:|---:|
| `hc.inject` | 272 | 8192 | 4.46 | 7.39 µs / 603 GB/s | ≥ 603 | 281 |
| `hc.up`/`mixer.up` | 8192 | 256 | 4.19 | 8.12 µs / 517 GB/s | ≥ 517 | 388 |
| `mixer.down` | 256 | 8192 | 4.19 | 7.55 µs / 555 GB/s | ≥ 555 | 343 |
| `mlp.gate` | 256 | 2048 | 1.05 | 3.82 µs / 275 GB/s | ≥ 275 | 67 |
| `mlp.shared_expert_gate` | 1 | 2048 | 0.004 | 3.75 µs | ≥ 3.75 µs floor | 44.16 µs |
| `mlp.shared_expert.gate_up` | 512 | 2048 | 2.10 | 4.96 µs / 422 GB/s | ≥ 422 | 121 |
| `mlp.shared_expert.down` | 2048 | 256 | 1.05 | 5.17 µs / 203 GB/s | ≥ 203 | 145 |
| `gdn.in_proj_qkvz` | 6144 | 2048 | 25.17 | 18.09 µs / 1391 GB/s | ≥ 1391 | 651 |
| `gdn.in_proj_ba` | 32 | 2048 | 0.13 | 3.48 µs | ≥ 3.48 µs floor | 18.91 µs |
| `gdn.out_proj`/`qsa.o_proj` | 2048 | 2048 | 8.39 | 8.51 µs / 985 GB/s | ≥ 985 | 459 |
| `qsa.qkv_proj` | 4608 | 2048 | 18.87 | 13.46 µs / 1403 GB/s | ≥ 1403 | 578 |
| `qsa.indexer.index_qk_proj` | 640 | 2048 | 2.62 | 5.66 µs / 464 GB/s | ≥ 464 | 168 |
| `ple.kv_proj` | 10240 | 2048 | 41.94 | 31.87 µs / 1316 GB/s | ≥ 1316 | 752 |
| `lm_head` | 124160 | 2048 | 508.56 | **392.64 µs / 1295 GB/s** | ≥ 1295 | 918 |

Two constraints that follow from the measurements and are worth stating as
design requirements rather than numbers:

* **the fixed cost has to be a kernel property below ~2 µs**, because
  `mlp.shared_expert_gate` and `gdn.in_proj_ba` (70 dispatches/step, 0.9 % of
  the bytes) are pure floor, and 444 × 1.8 µs is 0.80 ms of the 3.70 ms;
* **the n-vector has to be monotone over 1…8**: today `hc.up` costs 51 µs at
  n = 3 against 8 µs at n = 1, and `in_proj_qkvz` 93 µs at n = 3 against 18 at
  n = 1. That pathology is in the `N_p2` tile choice and is worth more than the
  n ≥ 6 tail on those two families.

---

## 7. What this does not establish

* **Synthetic weights.** All 2.7 GB are `randn` bf16, not the checkpoint's, and
  no shape is run with a bias (`bias=None` everywhere; the model's linears are
  bias-free per §1's module list, but that is taken from the proposal, not
  re-derived here).
* **The c = 8 replay is over 444 dispatches**, where the serving trace counts
  ~524 and runs a colder cache. The per-family GB/s is comparable; the step
  total is not, and §3 says so where it quotes 9.08 against 12.258 ms.
* **The A/B of §4 arrives at the patched branch by reordering the two existing
  call sites in a wrapper**, not by building a wheel: the code change is a
  branch move plus one predicate, the tests do run against the real patched
  file in the pod, but the end-to-end serve was not rebuilt.
* **The dispatcher's host cost** measured 19-38 µs per call (`cpu` column of
  the CSV) against 4-9 µs of GPU work. That cannot be what serving pays (the
  profile shows 96 % GPU occupancy at 0.54 ms/step of non-kernel time), so it
  is recorded as an observation about the eager path and **not** used in any
  conclusion here.
* **`n == 5` and the n = 2/3 pathologies are measured but not fixed**, by
  intent: they need a shape rule or a kernel, and this phase was a measurement.

---

## 8. Repro

```sh
# the sweep (protocol B, the numbers quoted here)
python3 tools/w4a8-dense-gate/make_gate_session.py s.toml bench_dense_gate_graph.py
gfx90a-kernels/tools/gpu-test-session-16443.sh submit s.toml
# the tables
python3 tools/w4a8-dense-gate/analyze_gate.py   results/dense-gate-graph.csv
python3 tools/w4a8-dense-gate/report_tables.py  results/dense-gate-graph.csv
# the fix's A/B + head numerics + the guard's tests
python3 tools/w4a8-dense-gate/make_fix_session.py f.toml
gfx90a-kernels/tools/gpu-test-session-16443.sh submit f.toml
```

The gate CSV's header carries a `gbs_cold` column the writer never fills, so
its `rel_err` values sit under that name (`report_tables.py` recomputes GB/s
from `weight_MB` and never reads either). The header is fixed in the tool; the
evidence file from the run keeps it.

Evidence: `~/.local/share/w4a8-dense-gate/evidence-gate3/dense-gate-graph.csv`
(883 rows: 14 shapes × 9 n-values × every implementation, with the protocol-A
column alongside), `…/evidence-gate5/validate-fix.csv`, and the session logs in
the same directories.
