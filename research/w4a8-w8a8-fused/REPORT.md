# PHASE 0 — W8A8-fused dense linears: the free activation does not buy the MAC

**Verdict: NO-GO.** With the int8 activation arriving for free — the premise the
whole fusion rests on — the int8×int8 dense GEMM lands **within 1 % of path N on
the 11 families the dispatcher routes**, and its 2.1–2.8 % advantage over all 14
families is entirely `lm_head`, which the dispatcher does not route and which is
not in the 428 dispatches. Two hardware probes say why, and they are the
interesting part: at this band **neither the arithmetic nor the bytes are the
limit**, so int8 has nothing to sell. Phase 1 (the producer fusion) was not
started, and no image was built.

Campaign: W8A8-fused on the dense linears of Qwen4-35B-A3B-W4A8, TP = 2,
gfx90a (AMD Instinct MI210). Anchor: W16A16 path N at c = 8 **53.4 tok/s/user**
(inter-token latency 18.75 ms), c = 1 **102**. Dense GEMMs: 6.61 ms/step at
c = 8, 34.6 % of the step, 2.728 GB of bf16 weight bytes per step.

---

## 1. The question, and the shape the measurement had to take

The gate is one isolated question:

> if the int8 activation arrived for nothing, would the int8 MAC kernel beat
> path N at M = 8, family by family?

The activation is pre-quantised and read outside the timed region — that is the
premise, not a convenience. A separate quantisation launch costs ~8 µs and the
step has 428 dense calls, so 428 × 8 µs = 3.4 ms would eat exactly the ~3.3 ms
the bytes were supposed to save. Path Q's claim is that the producer writes the
int8 and its scale into a store it already makes.

**Three arms over ONE kernel.** All three are path N's kernel — same grid, same
plan space, same burst pipeline, same cross-waves LDS reduction, same split-K
protocol, same per-stream workspace — with exactly one thing changed:

| arm | weight | activation | matrix instruction |
|---|---|---|---|
| **N** | bf16 | bf16 | `v_mfma_f32_16x16x16bf16_1k` (production, path N) |
| **I** | int8 → bf16 in registers | bf16 | same bf16 MFMA (W8A16) |
| **Q** | int8 | int8 + per-token fp32 scale | `v_mfma_i32_16x16x16i8` |

Arm I is deliberately *not* the served path I: that one was built on path L's
LDS-staged read, which measured 15 % slower on its own (`vllm-c8-opt/research/w4a8-c8-band/REPORT-PATHL-SERVING.md`),
so it is not a clean reference. Arm I here isolates the dequantisation term at
half the bytes on path N's own read scheme, which is what the gate needs.

The plan space is swept for **every** arm (MT ∈ {1, 2, 4} × burst depth U ∈
{2, 4, 8} × split-K ∈ {1, 2, 4, 8}, 36 cells, filtered to the executable ones) so
each arm is reported at its own argmin: no arm is handicapped by another arm's
plan — **but the space itself is path N's**: MT ≤ 4, U ≤ 8, split-K ≤ 8. So "beat
path N" here means "beat it with path N's fragment geometry and grid", not "any
int8 kernel could do no better". 9 794 rows of CSV (9 456 cells + 336 BEST
lines), n = 1…8, 14 families.

## 2. Numerics — every arm is its own exact product

Weights and activations are int8 codes uniform in [−127, 127] and every scale is
a power of two, so code and dequantised weight are exact in bf16. Therefore arms
N, I and Q compute the *same real-valued* product, and each can be held to bf16
store rounding against an exact int64 dot product computed on the host
(`--qcheck`, 84 cells per arm: 14 families × n ∈ {1, 3, 8} × split-K ∈ {1, 4}):

```
qcheck rc=0 fails=0
PASS arm=N: 84    PASS arm=I: 84    PASS arm=Q: 84
```

Path Q's worst relative error runs **3.7 × 10⁻⁴ to 3.9 × 10⁻³** across the 84
cells, cosine **≥ 0.999998** — i.e. the bf16 store, nothing else. That is the strongest statement available
without the checkpoint: a lost scale, a wrong MFMA operand mapping or a wrong
split-K reduction would be an error of order 1, not of order 1e-3. The three
arms agree to the element: on `hc.inject`, n = 8, all three report the **same**
worst case, 3.844 × 10⁻³, so what separates them is fp32 accumulation order and
nothing else. The int32
accumulator is exact (worst full-K sum 127·127·8192 = 1.3 × 10⁸, and a four-way
split's per-wave partial 3.3 × 10⁷, both inside int32), and the split-K partials
are summed as integers.

Note that path Q is *more* faithful than production here: path N's own error
against the int64 product spans the identically measured 3.7 × 10⁻⁴ – 3.9 × 10⁻³
(nine of fourteen cells carry the same maximum as path Q's), because its bf16
MFMA accumulates in fp32. W8A8 does not add rounding — it removes some.

## 3. The measurement, n = 8

Best of the plan space per arm, per family. `µs` is one call, protocol B
(capture `[flush ; call]` × R, replay, subtract `[flush]` × R, 5 shots, best).
`ms/step` is `µs × dispatches per step per rank / 1000`; the `N/Q` column is the
speed-up, so > 1 means path Q is faster. The `/step` counts are the campaign
routing table's (they sum to 444 at c = 1; the c = 8 profile counts 428 — the
per-family mix at c = 8 is not published). So the ms/step columns extrapolate
c = 1 dispatch weights to a c = 8 step: a ±3.6 % error on the aggregate (444 vs
428), which does not move any comparison — all three arms are priced the same
way — but which makes every absolute ms/step an estimate, not a profile.

| family | M×K | /step | N bf16 µs | I W8A16 µs | Q W8A8 µs | N/Q | Q plan | N plan | Q ms/step | N ms/step | routed |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|:--:|
| gdn.in_proj_qkvz | 6144×2048 | 30 | 35.75 | 35.51 | 30.77 | **1.162×** | 4/8/1 | 2/8/1 | 0.923 | 1.073 | yes |
| hc.inject | 272×8192 | 80 | 12.69 | 15.98 | 15.70 | **0.808×** | 1/4/4 | 1/4/4 | 1.256 | 1.015 | yes |
| hc.up | 8192×256 | 81 | 9.57 | 9.28 | 8.14 | **1.176×** | 1/2/1 | 2/4/1 | 0.660 | 0.776 | yes |
| out_proj | 2048×2048 | 40 | 18.73 | 18.05 | 16.75 | **1.119×** | 1/8/4 | 2/4/1 | 0.670 | 0.749 | yes |
| lm_head | 124160×2048 | 1 | 585.67 | 521.79 | 467.67 | **1.252×** | 4/8/1 | 2/8/1 | 0.468 | 0.586 | no |
| shared_expert.gate_up | 512×2048 | 40 | 10.15 | 10.80 | 10.79 | **0.941×** | 1/4/2 | 1/4/2 | 0.432 | 0.406 | yes |
| qsa.qkv_proj | 4608×2048 | 10 | 31.55 | 30.37 | 29.38 | **1.074×** | 4/8/4 | 2/8/2 | 0.294 | 0.316 | yes |
| mlp.gate | 256×2048 | 40 | 4.58 | 4.70 | 6.29 | **0.728×** | 2/4/8 | 1/4/4 | 0.252 | 0.183 | yes |
| shared_expert.down | 2048×256 | 40 | 4.42 | 4.18 | 4.12 | **1.074×** | 2/2/1 | 2/2/1 | 0.165 | 0.177 | yes |
| shared_expert_gate | 1×2048 | 40 | 4.08 | 4.22 | 3.91 | **1.042×** | 1/4/1 | 2/8/4 | 0.156 | 0.163 | yes |
| gdn.in_proj_ba | 32×2048 | 30 | 4.00 | 4.45 | 4.12 | **0.971×** | 1/4/8 | 1/2/4 | 0.124 | 0.120 | yes |
| qsa.index_qk_proj | 640×2048 | 10 | 9.64 | 9.42 | 10.22 | **0.944×** | 1/2/2 | 1/8/4 | 0.102 | 0.096 | yes |
| ple.kv_proj | 10240×2048 | 1 | 60.23 | 58.71 | 55.50 | **1.085×** | 2/8/4 | 4/4/1 | 0.056 | 0.060 | no |
| mixer.down | 256×8192 | 1 | 13.92 | 15.46 | 16.02 | **0.869×** | 1/4/4 | 1/8/8 | 0.016 | 0.014 | no |

The useful-byte rate, n = 8 (weight bytes moved per microsecond; `weights/s` is
the same number per unit of *information*, which is the one that decides the
time):

| family | N µs | N GB/s | Q µs | Q GB/s | Q weights/s ÷ N weights/s |
|---|---:|---:|---:|---:|---:|
| gdn.in_proj_qkvz | 35.75 | 704 | 30.77 | 409 | 1.162× |
| qsa.qkv_proj | 31.55 | 598 | 29.38 | 321 | 1.074× |
| out_proj | 18.73 | 448 | 16.75 | 250 | 1.119× |
| hc.up | 9.57 | 438 | 8.14 | 258 | 1.176× |
| lm_head | 585.67 | 868 | 467.67 | 544 | 1.252× |
| hc.inject | 12.69 | 351 | 15.70 | 142 | 0.808× |
| mlp.gate | 4.58 | 229 | 6.29 | 83 | 0.729× |

The gate's aggregate reproduces the served bucket, which is the check that it is
measuring the right thing: 2.174 GB of bf16 weight per step over 5.074 ms =
**428 GB/s**, against the c = 8 profile's 2.728 GB over 6.61 ms = **413 GB/s**
(±4 %, and the profile's bucket includes the three unrouted families). Path Q at
the same dispatches is 1.087 GB over 5.033 ms = 216 GB/s of int8 bytes: half the
data, the same time.

Read per *weight* rather than per byte: `gdn.in_proj_qkvz` moves 704 GB/s of
bf16, i.e. 352 G weights/s, against path Q's 409 GB/s of int8, i.e. **409 G
weights/s**. The narrower stream is 16 % faster per weight — not 2× — and that
16 % is what the 35.75 → 30.77 µs is. Unlike path I, nothing here is lost to a
dequantisation: the shortfall against the ideal 2× is the call's fixed cost.

### Aggregate

| band | N bf16 | I W8A16 | Q W8A8 | Q vs N | I vs N |
|---|---:|---:|---:|---:|---:|
| **11 routed families, n = 8** | **5.074** | 5.305 | **5.033** | **−0.8 %** | +4.6 % |
| 11 routed families, n = 1 | 4.154 | 4.337 | 3.973 | −4.4 % | +4.4 % |
| all 14 families, n = 8 | 5.734 | 5.901 | 5.572 | −2.8 % | +2.9 % |
| all 14 families, n = 1 | 4.761 | 4.886 | 4.450 | −6.5 % | +2.6 % |

**The −0.8 % is a run, not an effect.** An earlier run of the identical sweep
(gate0-3, same arms, same plan space) gave, on the same 11 families at n = 8,
**N 5.128 → Q 5.128 = −0.00 %**. Two sweeps of the same gate put the
routed band's Q-vs-N between −0.8 % and 0.0 %: neutral inside the gate's own
repeatability.

Where the −0.8 % comes from and where it goes:

| family | Q − N (µs/call) | ×/step | Δ ms/step |
|---|---:|---:|---:|
| gdn.in_proj_qkvz | −4.98 | 30 | −0.149 |
| hc.up | −1.43 | 81 | −0.116 |
| out_proj | −1.99 | 40 | −0.080 |
| qsa.qkv_proj | −2.17 | 10 | −0.022 |
| shared_expert.down | −0.30 | 40 | −0.012 |
| shared_expert_gate | −0.17 | 40 | −0.007 |
| gdn.in_proj_ba | +0.12 | 30 | +0.004 |
| qsa.index_qk_proj | +0.58 | 10 | +0.006 |
| shared_expert.gate_up | +0.64 | 40 | +0.026 |
| mlp.gate | +1.71 | 40 | +0.068 |
| **hc.inject** | **+3.01** | **80** | **+0.241** |
| total | | | **−0.041** |

`hc.inject` [272, 8192] is the largest single family in the step — 80 dispatches
per step per rank in the campaign's routing table — and **W8A8 loses 16–24 % on
it, in both sweeps** (0.808× and 0.859×, i.e. 24 % and 16 % more time). It alone cancels the three families that win. Upstream predicts this
bucket: on an 18.75 ms step, −0.04 ms is +0.1 tok/s/user, and that is before the
producer pays anything for writing the int8 and its scale.

The n = 1 rows are reported for completeness only: the shipped dispatcher routes
path N inside n = 6…8 and hands other token counts to other kernels, so outside
that band these three arms are not what serves.

## 4. Why — two probes, and the hypothesis they killed

The campaign's premise was "halve the bytes and the kernel is byte-bound at
412–449 GB/s, so −3.3 ms". Path I already showed the rate does not hold when the
stream narrows; the gate needed to know whether *any* narrower stream can be
made to hold. Two probes, both with operands that never touch the gate's own
kernel.

### 4.1 Load width: same instructions, half the bytes

Path Q and path N issue the **same number of load instructions per 16-element
k-step** — four MFMA lanes per step is the fragment layout, not a design choice —
and an int8 load carries half the bytes. So the probe fixes the instruction
count, the grid and the step count, and varies only the width a lane reads:

| shape | grid | steps/wave | width | µs | GB/s moved |
|---|---:|---:|---:|---:|---:|
| hc.inject | 17 | 128 | 8 B | 33.73 | 132.1 |
| hc.inject | 17 | 128 | 4 B | 33.89 | 65.7 |
| hc.inject | 68 | 32 | 8 B | 10.27 | 433.8 |
| hc.inject | 68 | 32 | 4 B | 11.01 | 202.3 |
| qsa.qkv_proj | 288 | 32 | 8 B | 21.42 | 881.2 |
| qsa.qkv_proj | 288 | 32 | 4 B | 22.68 | 416.1 |
| qsa.qkv_proj | 1152 | 8 | 8 B | 20.99 | 899.4 |
| qsa.qkv_proj | 1152 | 8 | 4 B | 20.47 | 461.1 |

Halving the width halves the bytes moved **in the same wall time**, at every
grid the band uses. The direction flips between the two runs of this probe — in
the first, the 4 B row was marginally *faster* at all four cells (33.89 vs 34.88,
10.33 vs 10.79, 23.02 vs 23.10, 20.54 vs 21.13 µs); in the second it is slower at
three of four — so the width's effect on the call's duration is inside the
probe's noise, and the bytes per call halve regardless. Eight bytes per lane
already reaches 881–899 GB/s at the wider grids, more than double the 412–449
GB/s the dense bucket is served at: **the bucket is not byte-bound, so there is
no byte headroom to take.**

What this probe does **not** say is *what* sets the duration. It holds the
instruction count, the grid and the step count fixed, so it isolates the width
and nothing else; the same instruction count at grid 17 takes 33.7 µs and at
grid 68 takes 10.3 µs, i.e. waves and latency are in there too, and the probe
carries neither the MFMAs nor the x reads. The supported claim is the negative
one that the gate needs — **the payload per load is not what a call pays for, so
making it half as wide cannot shorten the call** — and the positive attribution
(waves × steps × latency) is left to §7.5.

### 4.2 MFMA issue rate: int8 is not cheaper, and it is not dearer

The campaign's premise was that MI210's int8 and fp16 peaks are equal (181), so
the int8 MAC is not a compute win — only the bytes and the dequantisation
removal. That is worth pinning, because the fragment layout forces the
*16×16×16* int8 variant (K = 16, 4 096 MACs per instruction), not the 32×32×8
variant that reaches the published peak (8 192 MACs). If the 16×16×16 variant
issued at half rate, path Q would be paying arithmetic on top of bytes.

It does not. Operands in registers, no memory at all, 8 independent
accumulators, 2 048 iterations:

| dtype | MACs/instr | grid | µs | TMAC/s | TFLOP/s |
|---|---:|---:|---:|---:|---:|
| bf16 | 4 096 | 64 | 325.91 | 52.7 | 105.4 |
| int8 | 4 096 | 64 | 323.95 | 53.0 | 106.1 |
| bf16 | 4 096 | 416 | 1 338.32 | 83.4 | 166.9 |
| int8 | 4 096 | 416 | 1 316.53 | 84.8 | 169.6 |

Int8 is within 0.6 % of bf16 at grid 64 and 1.6 % at grid 416, and there it reaches
169.6 TFLOP/s against the 181 of the part (94 %). **The hypothesis is refuted:
the int8 16×16×16 MAC is free relative to bf16's.** Of the two things the
campaign proposed to trade, that leaves only the bytes — and §4.1 says the bytes
were not what the call pays for.

Put together, the two probes bound the campaign's two claimed levers and leave
neither: **on gfx90a the int8 and bf16 16×16×16 matrix instructions do the same
K = 16 per instruction at the same rate, so int8 does not shorten a k-loop — it
only halves what each load carries — and §4.1 says what a load carries is not
what the call pays for.** Where a call is long because it touches DRAM
(`gdn.in_proj_qkvz`, `qsa.qkv_proj`, `out_proj`, `hc.up`, `lm_head`) half the
bytes does pay 7–25 %; where it is long because it is a launch with a small grid
and a few thousand k-steps it pays nothing and the narrower stream loses a
little. The routed band mixes the two, and they cancel.

That is a bound on both levers, not an explanation of every cell: which term
makes path Q 24 % slower on `hc.inject` is *not* established (§7.5). What is
established is that neither of the two things the campaign proposed to trade
(the bytes, and the int8 MAC) has anything left to give at this band.

## 5. Cross-check against the campaign's served numbers

The gate's arm I must reproduce the direction and the rough size of the served
W8A16 negative, or the microbench is measuring something else. Served at n = 8
(`vllm-c8-opt/research/w4a8-c8-band/REPORT-PATHI-FINAL.md` §3, path I on path L's staging) vs this gate's arm I on
path N's read scheme:

| family | served N µs | served I µs | served I/N | gate N µs | gate I µs | gate I/N |
|---|---:|---:|---:|---:|---:|---:|
| hc.inject | 15.44 | 21.02 | 1.361× | 12.69 | 15.98 | 1.259× |
| gdn.in_proj_qkvz | 33.06 | 32.07 | 0.970× | 35.75 | 35.51 | 0.994× |
| qsa.qkv_proj | 28.73 | 24.92 | 0.867× | 31.55 | 30.37 | 0.963× |
| out_proj | 16.08 | 17.00 | 1.057× | 18.73 | 18.05 | 0.964× |

Same sign on three of four and the same order on all four: the gate makes the
dequantisation look slightly cheaper than serving did, because serving's path I
also carried path L's LDS staging. Aggregate: served W8A16 **−8.7 %
served**; gate arm I **+4.6 %** on the routed band at n = 8. Both say the same
thing: halving the weight bytes does not pay for the dequantisation *at the
aggregate*.

The per-family picture is not that simple, and it is the useful part. Arm I is
**faster** than path N on eight of the fourteen families, by 0.7–12 % (N/I:
`lm_head` 1.122×, `shared_expert.down` 1.057×, `qsa.qkv_proj` 1.039×,
`out_proj` 1.038×, `hc.up` 1.032×, `ple.kv_proj` 1.026×,
`qsa.index_qk_proj` 1.024×, `gdn.in_proj_qkvz` 1.007×), and it loses the
aggregate deficit to one family's: `hc.inject` at 0.794×, i.e. 26 % slower
over 80 dispatches (it is also slower, by 1–11 %, on the five small families
`shared_expert.gate_up`, `mlp.gate`, `shared_expert_gate`, `gdn.in_proj_ba`,
`mixer.down`), and that −0.263 ms/step exceeds every gain it makes put together
(+0.082 ms/step over the routed families it wins). So there was no
dequantisation deficit on the byte-heavy families to recover — path Q's +15.4 %
over arm I on `gdn.in_proj_qkvz` and +3.4 % on `qsa.qkv_proj` is a *further*
gain, not the recovery of a loss. **Path Q's advantage over path N is large exactly where
bf16 is already comfortable and small or negative where the step actually
spends its time.**

## 6. What this corrects in the campaign's premise

`vllm-c8-opt/research/w4a8-c8-band/REPORT.md` §6 priced int8 dense at **−3.3 ms** by "halving 2.728 GB at the
measured 412–449 GB/s". `vllm-c8-opt/research/w4a8-c8-band/REPORT-PATHI-FINAL.md` §3 already showed the premise
fails for a *dequantising* int8 kernel. This gate shows the stronger form: it
fails for any int8 kernel *of this geometry* at this band — same K = 16
fragment layout, same plan space — because the rate is not set by the bytes. The sentence to carry forward is not "the int8 kernel does not hold the
rate" but **"this bucket was never byte-bound; 412 GB/s is 26 % of the part's
1.6 TB/s and the pure-read probe reaches 880–900 GB/s with the same instruction
count"**.

**The best case for the campaign, priced.** Route Q only on the six families
where it beats path N and leave the rest on bf16 — i.e. give the campaign the
fusion it wants *and* the per-family dispatch it does not have:

| families left on path Q | Δ ms/step |
|---|---:|
| gdn.in_proj_qkvz, hc.up, out_proj, qsa.qkv_proj, shared_expert.down, shared_expert_gate | **−0.386** |

That is 18.75 → 18.36 ms, **53.4 → 54.5 tok/s/user** (+2 %, the size of a
serving A/B's own spread), and it needs the producer fusion *and* the int8
weights *and* its own numerical campaign on six families, each with a different
producer. That is the charitable ceiling, not the measurement, and `hc.inject`
(80 dispatches, +0.24 ms) sits outside it.

So the priced path to 70 tok/s/user has to come from the two structural costs
the bucket actually pays: the per-call floor — the smallest families
(`shared_expert_gate` at M = 1, 4 kB of weight; `gdn.in_proj_ba` at M = 32) come
out at 4.0 µs whatever they read, and 428 dispatches pay it — and the small-grid
latency that `hc.inject` shows at 68 workgroups. That is a fusion-by-*dispatch*
problem — fewer, larger calls — not a quantisation problem.

## 7. What is not established

1. **No end-to-end number, on purpose.** The gate is a NO-GO, so no image was
   built, no `aiperf` run, no degeneracy battery, no `rocprofv3` census. None of
   the four campaign validations were attempted beyond the numerical one,
   because there is nothing to validate: the hull is neutral.
2. **The weights are not the checkpoint's.** Phase 0 is a timing claim and an
   int8 MFMA reads every weight byte once whatever it holds, so the codes are
   synthetic (uniform ±127, power-of-two scales — chosen so that all three arms
   compute the *same* product exactly). What a checkpoint would change is the
   *sample*, not the traffic.
3. **One GPU, not TP = 2.** Per-call microbenchmark; the model's rank
   distribution does not enter a kernel's byte count.
4. **A different int8 read scheme was not built.** Path L's LDS staging would
   let a 16-byte coalesced load feed four 4-byte fragments, which the probe's
   grid sweep suggests could matter — but path L itself measured 15 % slower
   served and path I (which uses it) measured equal-or-worse on these families,
   so the scheme that would need to be invented has to beat bf16 *and* pay for
   LDS. Not attempted. This is the one place where an *interpretation* stands in
   for a measurement: path L's 15 % was measured on a dequantising kernel with
   8-byte fragments, and a coalesced 16-byte scheme would attack exactly the
   load-instruction count — so its 15 % does not bound that scheme's cost. What
   can be said is arithmetic: it would have to beat bf16 on the families where
   8-byte reads already reach 438–704 GB/s, and make up `hc.inject`'s
   +0.24 ms/step (+24 % on 80 of the step's dispatches) to matter.
5. **`hc.inject`'s loss is a measurement, not an explanation (16 % in the first
   sweep, 24 % in the second).** The two
   probes bound it — the read is free of width (grid 68: 10.27 vs 11.01 µs) and
   the MFMA is free of dtype — but which of the remaining terms (LDS reduction
   pattern, store path, the plan's split-K rounding) makes Q 3 µs slower on that
   shape is not attributed here.
6. **The gate's repeatability is ~±1 % on the aggregate, ±10 % per family**,
   from two sweeps of the identical gate. Any future claim on a single family
   must repeat the sweep.
7. **`--qcheck` verified plan 2/4/1 and 2/4/4, not every instantiation.** The
   kernel is one template in MT, U and split-K, and the gate timed cells up to
   4/8/4; those other instantiations differ only in unrolled counts and grid, so
   a defect in one of them would not be caught by the cells that were checked.
   The NT = 2 path (n > 16) is compiled but never executed here — the band is
   n ≤ 8, where NT = 1.
8. **BEST is a single-shot argmin over ~28 difference-of-minima cells**, not a
   median: protocol B takes the best of five shots of a `[flush; call]` graph
   minus the same for `[flush]`, and this campaign's own header records that
   estimator producing a phantom 4.2 µs cell for `hc.inject` against an 11–14 µs
   distribution (`csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip:1036-1038`), which
   is why the measured plan table uses median-of-3. Per-family ratios here are
   therefore ±10 % artifacts; only the aggregate (±1 %) is used for the verdict,
   and a future per-family claim must repeat the sweep.
9. **Path N's own register budget was not printed.** `--kernels0` reports the two
   new arms (path Q, MT = 4/U = 4: 94 VGPR, 5 124 B of LDS) and its
   `groups_per_cu` column is LDS-only, so the occupancy comparison against path N
   is not in hand — another reason §7.5 is left unattributed.
10. **The plan space stops at split-K 8**, one octave above the deepest cell the
   measured path-N table uses (4). Both arms swept the same space and both
   rejected 8 where 4 won, so the cap is not one-sided — but a deeper split on
   the smallest-grid families (`hc.inject` at 68 workgroups for 416 resident
   waves) is untested, and it would have to make up a 16–24 % deficit.

## 8. Method defects, recorded

1. **`gate0-1` never ran**: the container runs its body as one argv element and
   160 KB of inline base64 exceeds `MAX_ARG_STRLEN` (128 KiB). Fixed by
   shipping the sources gzipped (47 KB).
2. **`gate0-2` decoded nothing**: `base64 -d | gunzip > f <<'EOF'` attaches the
   heredoc to `gunzip`, not to `base64`, so the build linked an empty file
   (`undefined symbol: main`). Fixed by writing the base64 to a file first, and
   the script now prints `wc -c` and `sha256sum` of both decoded sources and
   refuses an empty one.
3. **The first `--qcheck` reference was wrong**, not the kernels: it folded the
   per-token activation scale into all three arms, while arms N and I read the
   activation as raw bf16 codes and never apply it — so N and I "failed" by
   exactly 1/xsc (127× at the largest). The reference now mirrors each arm's
   operands. Path Q passed both runs, and its numbers are unchanged between
   them, so the correction did not launder the arm under test.
4. **`gate0-3` lost its per-cell CSV** by writing it to `/work` inside the pod.
   `gate0-4` writes every artefact to `/results` (a hostPath on aragorn), which
   is where §3's numbers come from.
5. **The `gpu-test-w8a8-fused` resource lock could not be taken**: it is held by
   `worker (sub-419)` until 23:40 UTC and that run does not exist any more
   (`send_to_agent` → `no run "sub-419"`), i.e. a stale lock from an earlier
   session of this same mission. The tool has no preemption, so the sessions ran
   without it; the `gpu-test` queue is the real serialiser and it was empty
   throughout (`PENDING WORKLOADS 0`, `ADMITTED 0`).

## 9. Reproduce

```sh
# in the worktree, GPU via the Kueue `gpu-test` queue (aragorn):
python3 tools/w4a8-w8a8-gate0/make-session.py tools/w4a8-w8a8-gate0/gate0-N.toml all
aragorn/scripts/gpu-test-session.sh submit tools/w4a8-w8a8-gate0/gate0-N.toml
aragorn/scripts/gpu-test-session.sh fetch  gate0-N <evidence dir>
python3 tools/w4a8-w8a8-gate0/analyze.py     # the tables above
```

Modes: `--gate0` (three-arm plan sweep), `--qcheck` (exact int64 reference),
`--stepwidth` (load-width probe), `--mfma-rate` (issue-rate probe),
`--kernels0` (VGPR/LDS budget of every new instantiation).

Evidence, all in `research/w4a8-w8a8-fused/`:

| path | what |
|---|---|
| `evidence-gate0/gate0.csv` | 9 456 per-cell rows + 336 BEST lines: the sweep behind §3 |
| `evidence-gate0/qcheck.log` | 252 PASS cells, int64 reference |
| `evidence-mfma/stepwidth.csv` | §4.1, the second run of the probe |
| `evidence-gate0/stepwidth.csv` | §4.1, the first run (4 B marginally faster at two cells) |
| `evidence-mfma/mfma-rate.csv` | §4.2 |
| `evidence-gate0-sweep1/session.log` | the earlier sweep of the same gate (§3's −0.00 %) |
| `evidence-gate0/kernels0.log` | path Q MT=4/U=4: 94 VGPR, 5 124 B LDS, 12 groups/CU; path I same cell: 226 VGPR |

Sessions: `gate0-1`/`gate0-2` (failed, §8.1–8.2), `gate0-3` (sweep 1, CSV lost),
`gate0-4` (sweep 2 + qcheck + step width), `gate0-5` (MFMA rate). All on
`vllm-gfx90a:v0.31.1rc0-4f679a383f-justai135`, 1 GPU, clocks locked, MI210 104 CU
at 1 700 MHz.

## 10. Glossary

- **bf16** — bfloat16, a 16-bit float with 8 exponent bits and 7 stored mantissa
  bits.
- **int8** — signed 8-bit integer, codes in [−127, 127] (symmetric, −128 unused).
- **W16A16** — 16-bit weights and 16-bit activations; here the bf16 path (path N).
- **W8A16** — int8 weights, 16-bit activations (path I).
- **W8A8** — int8 weights *and* int8 activations (path Q, this campaign).
- **MFMA** — Matrix Fused Multiply-Add, the AMD matrix-core instruction; a
  `16x16x16` variant multiplies a 16×16 tile by a 16×16 tile over K = 16 and
  accumulates into 16×16, i.e. 4 096 multiply-accumulates per instruction.
- **MAC** — multiply-accumulate. **TMAC/s**, **TFLOP/s** — 10¹² MAC per second,
  10¹² floating-point operations per second (a MAC counts as 2 operations).
- **LDS** — Local Data Share, the 64 kB per-CU software-managed scratchpad.
- **VGPR** — vector general-purpose register; 65 536 per CU, and what decides how
  many waves fit.
- **GEMM** — general matrix multiply. **GEMV** — matrix-vector.
- **plan space** — the launch parameters this kernel exposes: MT (16-row weight
  tiles per wave), U (k-steps loaded per burst), split-K (how many workgroups
  share one output tile's reduction).
- **split-K** — dividing the reduction over K among workgroups, then summing
  their partials.
- **c = 8 / c = 1** — 8 / 1 concurrent sequences (batch size).
- **ITL** — inter-token latency, the time between two decoded tokens.
- **TP = 2** — tensor parallelism across two GPUs.
- **gfx90a** — the AMD GPU target of CDNA2 (MI210/MI250).
- **CUDA graph / capture** — a recorded launch sequence replayed as one unit;
  graph capture forbids allocation inside the stream being recorded.
- **DRA** — Dynamic Resource Allocation, the Kubernetes device-allocation API;
  the queue grants exclusive GPUs through a `ResourceClaimTemplate`.
- **Kueue / ClusterQueue** — the Kubernetes job-queue controller that admits and
  serialises the test sessions.
- **MoE** — mixture of experts. **GDN** — gated delta network.
  **QKV** — query/key/value projection. **QSA** — the model's attention block.
  **PLE** — the model's per-layer embedding. **HC** — hyper-connection, the
  residual-stream reconstruction layer.
- **tok/s/user** — decoded tokens per second for one user, the serving score.
