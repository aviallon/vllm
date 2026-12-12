# The LDS-staged dense kernel (path L) and the int8 one (path I) — built, gated, measured

Base `7cc5422727`, worktree `vllm-c8-opt`, branch `c8-throughput-v1`. The two
commits are `00b8af24c4` (path L) and `a060728ea8` (path I + the split-K bound).
Image `…/vllm-gfx90a:v0.31.1rc0-a060728ea8-justai134`.

This file reports what was built and what it measured. The int8 *format* research
(the "int8 convrot" question, the conversion routes, the precision) is in
`REPORT-PATHL-INT8.md`; `REPORT.md` is the c=8 profile this work answers.

---

## 1. What was built

Two kernels, both in `csrc/rocm/dense_gemm_bf16_gfx90a.cu` (same TU as path N,
which is untouched — its sha256 gate still passes).

**Path L — the weight read coalesced through a padded LDS stage.** Path N builds
its MFMA operand straight from global with 8 bytes per lane, so one instruction
touches 16 distinct 128-byte lines and uses 32 bytes of each (`DENSE-MFMA-NOPAD-REPORT.md`
§5.2: 703 GB/s of the 1100 the pure-load pattern reaches). Path L keeps the grid,
the split-K scratch, the MFMA and its operand mapping, and changes only the load:
32 contiguous bytes per lane into an LDS panel padded by 8 elements, which puts
row r at bank 4r mod 32 — 16 distinct banks for the 16 rows one MFMA reads, and
the same pad leaves the 16-byte store balanced. The workgroup is four 16-row tiles
wide and each wave owns one, so path L needs no cross-wave reduction at all.

**Path I — the same stage with the weight in int8.** It is *not* W8A8 and does not
use `v_mfma_i32_16x16x16i8`, and that is a measured decision, not a preference:

* the integer MFMA takes int8 on both sides, so W8A8 needs the activations
  quantised — one more launch per Linear, 428 of them in a c=8 step, and a launch
  in this graph costs ~8 µs (removing six from the MoE prep bought 2.0 ms over 40
  layers, `REPORT.md` §5.1). 428 × 8 µs = **3.4 ms**, which cancels the 3.3 ms the
  bytes are worth.
* quantising inside this kernel cannot work either: split-K gives each workgroup a
  quarter of K, so every workgroup would re-read and re-quantise all of x — 42 MB
  per Linear against 2.2 MB of weight.

So the weight is int8 and the activation stays bf16. int8 → bf16 is **exact**
(every int8 is an integer of magnitude ≤ 127 and bf16 carries 8 mantissa bits), the
MFMA is the one path L runs, and the per-output-channel scale is applied to the
**accumulator** on the store — four multiplies per lane per tile, nothing in the
inner loop but a load and a convert.

The int8 copy is built at weight-load time (`UnquantizedLinearMethod.
process_weights_after_loading` → `dense_i8_quantise`) from the bf16 weight and
keyed by it, so the bf16 weight stays for prefill and **no checkpoint is created**
(the storage decision `REPORT-PATHL-INT8.md` §4 leaves to the operator). Cost:
+1.36 GB of VRAM over the model.

Three arms of one route, one variable each:
`VLLM_ROCM_DENSE_GEMM_PATH_L=<stage>` (path L), `VLLM_ROCM_DENSE_GEMM_I8=<stage>`
(path I), both unset → path N.

## 2. Numerics — path L is path N, bit for bit; path I is what int8 costs and nothing else

Session `c8-gate-5` (1 GPU, clocks locked), fp32 oracle per family at n = 1, 4, 8,
11 path-N families, `evidence-c8-gate-5/gate_l.json`:

| arm | worst rel. Frobenius vs fp32 | worst rel. vs path N | verdict |
|---|---:|---:|---|
| path N | 2.75e-03 | — | reference |
| path L (stage 4) | 2.75e-03 | **3.2e-05** (0.0 on most cells) | **identical to path N** |
| path L (stage 8) | 2.75e-03 | 3.2e-05 | identical |
| path I (stage 4) | 9.6e-03 | 8.7e-03 | int8 weight quantisation, and only that |
| path I (stage 8) | 9.6e-03 | 8.7e-03 | same |

Two things this establishes:

1. **The LDS stage changes nothing numerically.** The MFMA operand is the same
   data, only fetched through shared memory; 8 of 11 families come out *bitwise*
   identical and the rest differ by ≤ 3e-5, which is the split-K reduction order.
   This matters beyond tidiness: sub-411 root-caused the n ≥ 6 collapse to path N's
   ULP changing the top-8-of-256 routing, so a kernel that is bit-identical to path
   N carries exactly path N's behaviour and none of its own.
2. **Path I's error is the int8 weight quantisation and nothing else.** Against
   *its own* dequantised product the kernel is 1.5-1.8e-3 — the same class as path
   N's 1.65e-3 against fp32, i.e. pure bf16 accumulation noise. The 0.84-0.96 %
   against fp32 is exactly the per-channel int8 weight error the probe predicted
   (0.82-0.90 %), cosine 0.99996.

*(The gate's own thresholds had to be corrected once: it compared an M = 1 weight
— `shared_expert_gate` — on a single dot product, where "relative error" is the
ratio of two independent Gaussians and reached 8.7 % by chance. The fp32 bound now
applies over M ≥ 16, where the quantisation actually averages. Recorded because a
gate that fails for the wrong reason is a gate that will be widened for the wrong
reason later.)*

## 3. The split-K heuristic was the first defect, and it was mine

The first measurement (`c8-gate-5`, before the fix) had path L **25 % slower** than
path N in total and 2.2× slower on `hc.inject`. The cause was the k-split: it
chased a 208-workgroup grid on every family, so a 2.2 MB weight was cut 64 ways,
each of 320 workgroups did two stages, and the partials published to the split-K
scratch were **29 % of the weight itself**. The split now also stops when the
split-K traffic reaches an eighth of the weight (`l_split`, `kLScratchInv`), which
is the bound that matters: the scratch is a round trip through DRAM for data that
was already read once.

## 4. Serving

See `REPORT-PATHL-SERVING.md` for the three-arm session (`c8-ab-5`): aiperf F2a at
c=8 twice per arm, F1 at c=1, the greedy battery, and — because sub-411's finding
makes it mandatory for any kernel that changes a dense reduction order — the
`decprobe --mode stats` degeneracy battery at n = 1..8 in service, TP=2.
