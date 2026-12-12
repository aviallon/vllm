# The 1-ULP explanation is refuted: path N races its split-K workspace across streams

Relevé de faits. Worktree `vllm-degen-1ulp`, branch `degen-1ulp-analysis`.
Model Qwen4-35B-A3B-W4A8, TP=2 on 2x MI210, image
`vllm-gfx90a:v0.31.1rc0-42b3d6bea7-justai127@sha256:b82e2254…`, Kueue
`gpu-test`. This continues `REPORT-TP2-PATHN.md` (`sub-411`). The image's HIP
source and this worktree's `dense_gemm_bf16_gfx90a_kernel.hip` have the same
SHA-256 (`e7b39c00…`).

## 1. Verdict

**The observed degeneracy is not explained by MoE routing amplifying an
ordinary 1-bf16-ULP reduction-order difference.** On the real router, that
small difference flips only 1 of 30,040 top-8 decisions in the principal
single-stream census. A synthetic ±1-ULP perturbation applied to every routed
dense output remains coherent. The actual path-N failure is instead a
**cross-stream race on its process-global split-K scratch and counters**, which
produces O(1) corruption of the router itself.

The evidence for the race is convergent and causal: the source states the
violated invariant; the exact two-stream experiment corrupts the router only
when launches overlap; the served unthrottled instrument records O(1) router
corruption; and disabling the shared-expert stream repairs the 6..8-row band
while path N remains active. `sub-411` found the right dispatch and band, but
its serialized GEMM checks measured the wrong property: reduction order, not
concurrent workspace safety.

This is a verdict about this incident, not a claim that a 1-ULP change can
never alter a generated token.

## 2. Direct observations

### 2.1 Single-stream router census: 1 flip in 30,040 decisions

`degen-1ulp-measure-streamoff-2` runs the real TP=2 model eagerly with path N
enabled and `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`. Every path-N call is also
computed by the exact dispatcher fall-through on the same inputs. The serve
log proves one stream pointer per rank for **all** routed shapes, including
`[256,2048]` (router) and `[512,2048]` (shared `gate_up`). Each rank records:

| quantity | measured |
|---|---:|
| router calls | 4,160 |
| router elements | 7,690,240 |
| differing router elements | 373 (0.00485 %) |
| maximum router bit-index distance | 1 |
| token routing decisions | 30,040 |
| top-8 **set** flips | **1 (0.00333 %)** |
| mean 8th-vs-9th logit margin | 0.03795 |
| correct products, n=6 / n=8 | **16/18 / 23/24** |

At n=8, 320 routing decisions occur per decode step (8 tokens x 40 layers):
the measured rate is 0.01065 flip per step, or one flip per 94 steps. It does
not explain nearly every request becoming incoherent within a few tokens.
The recorded failures are the model's known arithmetic floor, not token soup.

An independent eager run (`degen-1ulp-measure-2`) reproduces the scale:
337/7,188,480 differing router elements, maximum bit distance 1, **2/28,080
flips**, and 16/18, 23/24 correct products. A shorter run
(`degen-1ulp-measure-4`, throttled `measure` arm) has 52/829,440 differing
router elements and **0/3,240 flips**. These are local router comparisons;
no ≤1-ULP claim is generalized here to every dense family.

Host reads in `measure` synchronize the stream being read, not both streams
by themselves. The target pair is serialized by host program order: the
shared-expert wrapper performs all its reads before `maybe_forward_async`
returns, and only then can host execution enqueue the main-stream router.
The stream-off arm additionally removes the auxiliary stream.

### 2.2 Synthetic ±1-ULP noise stays coherent

The `synth` arms never launch path N. They compute the dispatcher reference,
then flip the raw bf16 bit pattern by ±1 at a deterministic 1/8192 elements.
That density is 2.60x the measured router difference density of
`degen-1ulp-measure-2`. The perturbation is applied to every routed dense
output, or only the router/shared families, under the production
`FULL_DECODE_ONLY` graph mode.

| arm | n=5 | n=8 | n=16 |
|---|---:|---:|---:|
| real path N (`base`) | 7/15 | **1/24** | 44/48 |
| `synth`, all dense outputs | 9/15 | **23/24** | 45/48 |
| `synthrouter` | 9/15 | **21/24** | 43/48 |
| `synthshared` | 7/15 | **21/24** | 45/48 |

The synthetic outputs contain ordinary alternative answers and arithmetic
mistakes, not the base arm's token soup. Thus a controlled 1-ULP perturbation
of equal or greater density does not reproduce the observed degeneracy.

### 2.3 The served unthrottled router is O(1)-corrupted

The `measure_race` arm leaves every non-router path-N call unthrottled and
keeps the router census. This changes timing and is not a production-rate
measurement; it is a controlled in-situ concurrency experiment. Against the
same-input dispatcher reference, its router records are:

| rank | differing router elements | maximum absolute error | top-8 flips |
|---|---:|---:|---:|
| 0 | **101,354 / 911,360** | **15.875** | **521 / 3,560 (14.63 %)** |
| 1 | **166,406 / 911,360** | **15.3125** | **919 / 3,560 (25.81 %)** |

Every differing element in this table has absolute error >0.01. The throttled
arm of the same session instead has 52 differing router elements, maximum
bit distance 1 and zero flips. The unthrottled arm also degrades the short
battery from 5/6, 7/8 to 4/6, 4/8. This is direct evidence that path N in the
served multi-stream engine is not bounded to the isolated kernel's 1-ULP
reduction-order difference.

### 2.4 Exact two-stream reproduction, with overlap timed

`gemmrace.py` compares the real TP=2 shapes against the dispatcher reference.
GPU-side delays queue both calls before either starts; timing events measure
actual overlap. Serialized controls stay at zero or 1-ULP differences.

| experiment | overlap | observed output difference |
|---|---:|---|
| `race-6`, router `[256,2048]` + shared `gate_up [512,2048]`, iteration 55 | **18.081 us** | **1,631/2,048 router elements; max abs 3.59375** |
| `race-5`, same pair | 16.960 us | **1,758/2,048; max abs 3.6171875** |
| `race-5`, two router calls with different inputs | 15.200 us | **1,023/2,048 and 768/2,048; max abs 3.414/3.477** |
| `race-5`, router + shared down `[2048,256]` | 15.040 us | 0 elements |
| `race-6`, two routers | 0.800 us | 0 elements |

The shared down projection needs no split-K scratch. The last two rows also
show that overlap is an opportunity, not a deterministic corruption proof.
The 1/200 overlap count in this microbenchmark is schedule-specific and is
not an estimate of production overlap frequency. `race-6` supplies the
same-iteration overlap/corruption link; `race-5` independently reproduces the
large corruption but did not record per-iteration anomalies.

### 2.5 The source states exactly the violated invariant

The source chain is direct:

* `shared_experts.py:130-160` selects `MULTI_STREAM_OVERLAPPED` at or below
  the token threshold and enqueues the shared expert on the auxiliary stream.
  `envs.py:2534-2535` sets that threshold to 256, covering 6..8-row decode.
* `moe_runner.py:1010-1027` launches the shared expert first, then the router
  on the main stream.
* `dense_gemm_bf16_gfx90a_kernel.hip:666-670` states: one launch at a time on
  one stream; process-global `cnt` and `scratch`; overlapping launches
  interleave `atomicAdd`s and the last workgroup can read unwritten partials.
  The static allocations are at lines 804-807.
* Prewarm logs show split-K scratch for both `[512,2048]` (69,632 B) and
  `[256,2048]` (36,864 B). Shared down `[2048,256]` and shared gate
  `[1,2048]` need none.

The base serve log records different pointers: on rank 1, shared `gate_up`
uses `0x8c26f230` while the router uses `0x8d1d2ee0`; rank 0 likewise has
`0x3e1d39a0` and `0x5b36f3d0`. With the shared stream disabled,
`degen-1ulp-measure-streamoff-2` has one pointer per rank for every shape.
These are stream-identity observations, not a temporal production profile.

### 2.6 Served A/B: path N stays on, overlap goes off

All these graph arms compute an extra, sometimes unused dispatcher reference,
so their timing is not identical to an untouched production engine. Within
that instrumented protocol, `base` and `streamoff` differ only by
`VLLM_DISABLE_SHARED_EXPERTS_STREAM`; path N remains active in both.

| arm | n=5 | n=8 | n=16 |
|---|---:|---:|---:|
| `base`, real path N | 7/15 | **1/24** | 44/48 |
| `streamoff`, real path N | **12/15** | **21/24** | 44/48 |
| `ref`, return fall-through | 6/15 | **23/24** | 45/48 |
| `onlyrouter`, return path N only at router | 7/15 | **2/24** | 43/48 |
| `norouter`, return fall-through only at router | 11/15 | **21/24** | 45/48 |
| `roll1` / `neg` | 0/15 / 0/15 | **0/24 / 0/24** | 46/48 / 45/48 |

The base texts include the established token soup; streamoff and `ref` are
coherent. The n=16 control is unchanged. `onlyrouter`/`norouter` select which
result is returned; they do **not** suppress path-N launches on other shapes.
Likewise `roll1` and `neg` reuse deltas from potentially raced outputs, so
they are not certified 1-ULP arms. Their repeated `ar` output is consistent
with relocating/negating real corruption, not clean numerical noise.

## 3. What is inferred about uninstrumented production

The inferred production mechanism is:

1. at TP=2, shared `gate_up [512,2048]` and router `[256,2048]` both execute
   split-K path N on different streams;
2. their atomic sequences overlap, so a workgroup is mistaken for the last
   one and reduces incomplete or unrelated scratch;
3. the router receives O(1)-wrong logits, producing broad route corruption
   and then the observed wrong tokens, repetition and token soup;
4. `PATH_N=0` repairs the model by removing both racing launches, while
   disabling the shared stream preserves path N but serializes them.

This also explains TP=1 without a perturbation-density hypothesis: TP=1 does
not route shared `gate_up` through path N; its only shared-expert path-N
candidate is the one-output gate, which needs no split-K workspace. TP=2 adds
exactly the auxiliary `[512,2048]` split-K launch.

The inference is strong but explicitly distinguished from direct observation:
no artifact traces the exact corrupting launch pair in an untouched
production graph replay, and production overlap frequency is unknown. The
served arms add reference GEMMs and change timing; the microbenchmark proves
existence of the defect, not its rate. The matching band, TP-specific shapes,
source invariant, in-situ corruption and stream-off recovery are what make
this the causal explanation rather than another correlation.

## 4. Method and validity boundaries

* `reference(x,w)` temporarily disables path N and calls the same
  `rocm_unquantized_gemm_impl`, preserving the image's actual fall-through.
* `measure` computes real path N and records router top-8 **sets**, not merely
  ordering. `measure_race` leaves non-router calls unthrottled.
* `synth*` skips the original path-N call and injects controlled raw-bit
  perturbations into the reference. It tests sensitivity to 1-ULP noise, not
  race presence.
* `decprobe.py --mode stats` uses temperature 0 and scores each request
  against its own arithmetic product. Full texts were inspected because the
  score alone does not distinguish coherent mistakes from degeneration.
* Signed-int16 subtraction is not a generally valid cross-sign ULP metric.
  Large-corruption claims above therefore use absolute errors and differing
  element counts; the 1-ULP census is restricted to the router, whose values
  have also been checked by the earlier isolated bitwise harness.
* No `rocprofv3` census was obtained. Path-N execution is established here by
  direct calls through `vllm._custom_ops`, the wrapper's stream/shape lines,
  prewarm plans and output differences. The earlier profiler-startup failure
  is documented in `REPORT-TP2-PATHN.md` §9.

## 5. Not established

* The exact interleaving and frequency of overlaps in untouched production.
* A ≤1-ULP bound for every dense family on real served tensors. The numerical
  refutation uses the router census and the independent synthetic control;
  other families are not assigned such a bound here.
* The throughput cost of disabling the shared-expert stream, or the
  performance of a per-stream-workspace implementation.
* Any claim that one route flip cannot change a token, or that reduction-order
  noise can never produce coherent alternatives. The measured result is that
  it is not the primary cause of **this** near-universal collapse.

## 6. Evidence

| what | where |
|---|---|
| principal single-stream router census and coherent battery | `~/.local/share/w4a8-degen-evidence/1ulp/measure-streamoff-2/` |
| independent throttled router census | `~/.local/share/w4a8-degen-evidence/1ulp/measure-2/` |
| short throttled census | `~/.local/share/w4a8-degen-evidence/1ulp/measure-4/serialized/` |
| unthrottled in-situ router corruption | `~/.local/share/w4a8-degen-evidence/1ulp/measure-4/full/` |
| controlled two-stream race and timing events | `~/.local/share/w4a8-degen-evidence/1ulp/race-{5,6}/` |
| base/ref/router-selection controls and stream identities | `~/.local/share/w4a8-degen-evidence/1ulp/controls-1/` |
| path-N-on, stream-off coherent graph battery | `~/.local/share/w4a8-degen-evidence/1ulp/1ulp-2/` |
| synthetic ±1-ULP graph batteries | `~/.local/share/w4a8-degen-evidence/1ulp/synth-1/` |
| self-contained session specs | `tools/w4a8-degen/gpu-test/specs/` and `…/sessions/done/` |
| node-side originals | `aragorn:/srv/gpu-test-sessions/gpu-test-degen-1ulp-*` |

Instruments are `payload/sitecustomize.py` (reference, census, synthetic
noise and stream identity) and `payload/gemmrace.py` (two-stream bitwise and
timing test). All cited sessions completed and were cleaned up with
`gpu-test-session.sh done`; results remain on disk.

## 7. Glossary

- **bf16 ULP**: unit in the last place of bfloat16; its absolute size depends
  on the value's exponent.
- **MoE**: mixture of experts; this model selects 8 of 256 experts per token.
- **path N**: the fork's dense bf16 MFMA GEMM used for 6..8 rows on gfx90a.
- **split-K**: decomposition of the reduction dimension across workgroups,
  followed by a scratch-buffer reduction.
- **TP**: tensor parallelism.
- **W4A8**: 4-bit weights / 8-bit activations for the routed-expert seam.
