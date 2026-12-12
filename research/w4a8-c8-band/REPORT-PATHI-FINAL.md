# Path I after the wiring fix — the kernel is on the wire, and W8A16 is a loss at c=8

Session `c8-ab-6` (2 GPUs, clocks locked, TP=2), image
`…/vllm-gfx90a:v0.31.1rc0-4f679a383f-justai135` (commit `4f679a383f`). Arms:
`a1` = path N, `ai8` = path I (`VLLM_ROCM_DENSE_GEMM_I8=4`). Path L is not in
this session — it is a settled negative (`REPORT-PATHL-SERVING.md`).

---

## 1. The wiring defect is fixed, and the census proves the arm is real

The first version keyed its int8 copy on `weight.data_ptr()`; in the engine the
lookup missed on every shape and the arm measured path N while claiming int8. The
pair now lives on the module (`layer._dense_i8`), the dispatcher resolves it where
the module is in hand, and it crosses into the kernel through its own opaque op
(`rocm_unquantized_gemm_i8`) because a custom op cannot take a Python tuple.

Census of the traced path-I arm, both ranks, `--kernel-trace`:

| kernel | calls | ms |
|---|---:|---:|
| `gfx90a_dense_l::dense_gemm_i_kernel<1, 4>` | **1323** | 25.0 |
| `dense_gemm_n_kernel<…>` | **0** | — |

**Every routed dense call in that arm went through the int8 kernel, and path N is
absent from the trace.** The arm is what it says it is. (The load also logs
`dense GEMM path I ARMED` once per shape, so the next time the census has a number
to be checked against.)

## 2. The verdict: int8 W8A16 is 8.7 % SLOWER served

| arm | c=8 pass 1 | c=8 pass 2 | c=1 |
|---|---:|---:|---:|
| `a1` path N (bf16) | 53.40 | **54.47** | 101.79 |
| `ai8` path I (int8 W8A16) | 49.10 | 49.72 | 102.09 |

−4.75 tok/s/user, i.e. **+1.72 ms per step** (18.4 → 20.1 ms). Numerical
correctness was never in question (`REPORT-PATHL.md` §2: 0.84-0.96 % against fp32,
reproducing its own int8 product to 1.8e-3).

## 3. Why — the n-sweep, interleaved and repeated

The gate's earlier "967 GB/s at n=1 → 739 at n=8" walked n in order per family, so
a sequence effect could not be excluded. This sweep interleaves the two arms and
prints the median of three passes (`results/nsweep.log`):

| family | n | path N | path I | int8 gain |
|---|---:|---:|---:|---:|
| hc.inject [272,8192] | 1 | 15.84 µs (281 GB/s bf16) | 15.93 (140 GB/s int8) | 0.99x |
| | 8 | 15.44 µs (289) | **21.02 (106)** | **0.73x** |
| gdn.in_proj_qkvz [6144,2048] | 1 | 36.61 (687) | 25.65 (491) | 1.43x |
| | 8 | 33.06 (761) | 32.07 (392) | **1.03x** |
| qsa.qkv_proj [4608,2048] | 1 | 36.85 (512) | 19.28 (489) | **1.91x** |
| | 8 | 28.73 (657) | 24.92 (379) | **1.15x** |
| out_proj [2048,2048] | 1 | 16.33 (514) | 16.83 (249) | 0.97x |
| | 8 | 16.08 (522) | 17.00 (247) | 0.95x |

Two things this settles:

1. **The int8 kernel's own byte rate FALLS as n rises** (qkv_proj 489 → 379 GB/s of
   int8 bytes; qkvz 491 → 392) while **path N's rises** (512 → 657, 687 → 761).
   The two cross: what was a 1.9x win at n=1 is a 1.15x win at n=8.
2. **It was never byte-bound at n=8.** Halving the bytes only pays while the kernel
   is waiting on them. Path N is already reaching 657-761 GB/s at n = 8, so half the
   bytes is worth at most ~1.9x *if the int8 kernel also held that rate* — and it
   holds 379-490 instead. The dequantisation is paid **per weight element**, i.e.
   once per byte regardless of width, so it is exactly the term that a halved
   stream cannot amortise: at n=1 the latency-bound call hides it, at n=8 it is the
   critical path. (This is the mirror image of the LDS lesson: a kernel is only as
   fast as the thing that did not get cheaper.)

So the honest ceiling is **not 73**. `REPORT.md` §6 priced int8 at −3.3 ms by
"halving 2.728 GB at the measured 412-449 GB/s"; the arithmetic is right and the
premise is wrong — the kernel that halves the bytes does not hold the rate.

## 4. What that means for 70

| lever | predicted | measured |
|---|---:|---:|
| LDS staging (path L) | −1.3 ms | **+1.5 ms** (slower) |
| int8 weights, W8A16 (path I) | −3.3 ms | **+1.7 ms** (slower) |
| both | → 73 | → ~49 |

The two in-tree dense levers this campaign identified are both spent, and both lose.
70 tok/s/user at c=8 is not reachable by changing how the dense bucket reads its
weights. What remains, unfunded and unpriced here: the MoE gemms (3.20 ms of gemms
at M=8), attention (3.36 ms), and the all-reduce (1.00 ms) — each a campaign of its
own, and none of them a weight-width change.

## 5. Where the int8 idea *would* still pay

The measurement says where, precisely: **a kernel that keeps path N's rate on
half the bytes.** Two ways, both out of scope here and both named rather than
speculated:

* make the int8 kernel byte-bound again — the dequantisation has to leave the
  inner loop. That means either a W8A8 kernel with the activation quantisation
  *fused into the producer* (not a separate launch: at c=8 a launch costs ~8 µs and
  428 of them is 3.4 ms), or an int8 MAC (`v_mfma_i32_16x16x16i8`) fed by int8
  activations that some other kernel already produces;
* or accept that the dense bucket is not byte-bound at n = 8 at all, in which case
  no width change helps and the bytes argument in `REPORT.md` §6 should be read as
  the n = 1 argument it is.

## 6. Evidence

* `results/nsweep.log` (on the node) — the interleaved per-n sweep, 3 passes.
* `results/degen-ai8.log`, `results/degen-a1.log` — the degeneracy battery.
* `/srv/gpu-test-sessions/gpu-test-c8-ab-6/` — aiperf exports per arm/pass, the two
  rocprofv3 traces, and the serve logs with the `dense GEMM path I ARMED` lines.
* `tools/w4a8-c8-band/specs/c8-ab-6.toml` — the session.

## 7. Degeneracy, for the record

`a1` at n=8: 0/24. `ai8` at n=8: 1/24, n=6 6/18. Int8 does not repair the n ≥ 6
collapse either — it changes the rounding, not the cliff.
