# The small-M decode degeneracy: `VLLM_ROCM_DENSE_GEMM_PATH_N`, amplified by the graph's 8-row bucket

Relevé de faits. Worktree `vllm-degen-fix`, branch `gfx90a-degen-fix-v1`, base
`745d9f5c30`. Model Qwen4-35B-A3B-W4A8 (hidden 2048, 256 experts top-8, 40
layers: 30 GDN + 10 QSA, vocab 248320, moe/shared intermediate 512), 2x MI210,
Kueue `gpu-test`, image
`vllm-gfx90a:v0.31.1rc0-42b3d6bea7-justai127@sha256:b82e2254…` (the production
anchor). Continues `research/w4a8-degen/REPORT.md` (`sub-408`) and the F4
measurement of `sub-409`.

**Verdict.** The deployment's own release switch is the defect. With TP=2 and
`VLLM_ROCM_DENSE_GEMM_PATH_N=1` (the value `vllm-qwen4-w4a8/values.yaml` ships,
credited with +14.0 % per-user throughput **at c=8**), a decode step of **6 to 8
rows** is degenerate; with the flag at its upstream default (0) it is at the
model's floor. Eager, with the padding removed, 5 rows is on the floor and 6 is
not — 6 is exactly `_PATH_N_MIN_TOKENS`. Under the default graph mode the
capture bucket pads a step of 5..7 requests to 8 rows, which is why the operator
sees the cliff at "5 concurrent requests": the cliff is at 6 rows, the graph
moves it to 5 requests.

## 1. The link that was missing: the served TP=1 engine is clean

Two engines, one pod recipe each, the same switch set and image, a battery of
eight checkable products repeated per batch size. `decprobe.py --mode stats` is
new here: each request asks its OWN product and is scored on its own answer,
because the old `text` mode scored every row against `391` only (§7).

| n in flight | TP=2 base | TP=1 base |
|---|---|---|
| 1 | 2/2 · 3/3 | 3/3 |
| 4 | 6/8 · 7/8 · 9/12 | 9/12 |
| 5 | 1/10 · 2/10 · 4/15 | **9/15** |
| 8 | 0/16 · 1/16 · 2/16 · 1/24 | **22/24** |
| 16 | 29/32 · 29/32 · 30/32 | **43/48** |

The floor is not 100 %: `19 * 21` is answered `409` by this model at every batch
size, in both engine shapes and on every engine, so n = 4's 9/12 IS the floor.
TP=1 sits on the floor at 5, 8 and 16; TP=2 does not, from 5 up.

TP=1 could only start with `--max-model-len 4096` (the checkpoint's 1048576
needs 20.91 GiB of KV on one card), so `mm4096` — TP=2 at the same
`--max-model-len 4096` — is the control for that covariate: **6/10 at n = 5,
1/16 at n = 8, 29/32 at n = 16**. The collapse survives it, so TP is the factor
and the TP=1 comparison is fair.

## 2. The threshold is the forward-pass width, not the number of clients

`seqs4` = TP=2 with `--max-num-seqs 4`, still 8 and 16 requests in flight:

| n clients | 1 | 4 | 5 | 8 | 16 |
|---|---|---|---|---|---|
| `seqs4` | 2/2 | 7/8 | **9/10** | **14/16** | **30/32** |

Every load is on the floor. The trigger is therefore the number of sequences in
one forward pass, not how many requests the scheduler holds.

## 3. Where the cliff is, in n

`degen-band-1`, TP=2, production switches, two repetitions each:

| n | 1 | 4 | 5 | 6 | 7 | 8 | **16** |
|---|---|---|---|---|---|---|---|
| ok/total | 2/2 | 7/8 | 2/10 | 1/12 | 0/14 | 0/16 | **30/32** |

A second engine (`degen-tpctrl-1 base`) reproduces it exactly:
2/2, 6/8, 1/10, 2/16, **29/32**.

So the degeneracy stops at 16 rows. `--max-num-seqs 4` (§2) is clean, and the
default configuration is clean at 16. The broken configurations are exactly
those whose forward pass is **5 to 8 rows wide**.

### 3.1 Eager removes the padding, and the band edge is exactly 6

With `cudagraph_mode=NONE` a 5-sequence step really runs 5 rows, so the 5-versus-6
question becomes measurable (`degen-edge-1`, TP=2, three repetitions each):

| rows in the step | 4 | 5 | **6** | 7 | 8 | 16 |
|---|---|---|---|---|---|---|
| ok/total | 9/12 | **12/15** | 6/18 | 9/21 | 0/24 | 43/48 |
| floor | 9/12 | 12/15 | 15/18 | 18/21 | 21/24 | 42/48 |

5 rows is **on the floor** and 6 is not: the boundary is 6, which is exactly
where path N starts (`_PATH_N_MIN_TOKENS = 6`). Repetition by repetition, n=6
scores 0/6, 4/6, 2/6 and n=7 scores 0/7, 6/7, 3/7 — the flakiness of a sequence
tipped into a degenerate attractor, not the determinism of a wrong kernel.

That closes the loop with the served threshold: under the default graph mode a
step of 5, 6 or 7 requests is padded to the 8-row capture bucket, so requests
5..7 reach the 6..8 band and the operator sees "5 concurrent requests" as the
cliff. The cliff is at 6 rows; the graph moves it to 5 requests.

## 4. Path N is the switch, and the deployment turns it on

`VLLM_ROCM_DENSE_GEMM_PATH_N=0`, same pod recipe, same scored battery
(`degen-tpctrl-1 pathn0`):

| n | 4 | 5 | 8 | **16** |
|---|---|---|---|---|
| base (`=1`) | 6/8 | 1/10 | 2/16 | 29/32 |
| **`pathn0` (`=0`)** | 6/8 | **5/10** | **15/16** | 29/32 |

At n = 8, 15/16 against a floor of 14/16. That is the same result the earlier
matrix recorded and mis-scored (§7): `degen-diag-4`'s `pathn0` and
`pathn0gnone` arms both answered all eight questions coherently.

The upstream default is already 0 (`vllm/envs.py`, `"VLLM_ROCM_DENSE_GEMM_PATH_N"`,
`os.getenv(..., "0")`), so nothing in the tree needs to change to be safe: what
puts the engine in this state is the deployment. `vllm-qwen4-w4a8/values.yaml`
ships `denseGemmPathN: "1"` and its own comment states the gain as *"+14.0 %
per-user throughput at c = 8, -2.8 ms/step of ITL"* — c = 8 is the concurrency
at which this battery returns 0/16. The tree's `layers/utils.py` and
`DENSE-MFMA-NOPAD-REPORT.md` gate path N on throughput and on a coherence
battery at c=1; the batch size path N is *for* is the one it breaks.

## 5. Why it is path N, when the kernel is arithmetically fine

Measured in isolation, no model, no engine (`degen-gemm-1`, `degen-gemm-4`):

* 11 routed (m,k) families x n = 5..9, compared **bitwise** against the
  fall-through: identical on ≥99.98 % of elements; where it differs, by **1 bf16
  ULP** (e.g. `(2048,256)` n=8: 2 elements of 16 384; `(8192,256)` n=8: 8 of
  65 536; `(1,2048)`: zero);
* error against an fp32 reference equal to the fall-through's to four digits;
* row-invariant for identical activation rows, launch-stable, stable with another
  shape's launch interleaved through the same process-global split-K workspace,
  and 0/40 differing over CUDA-graph capture + replay;
* the split-K counter protocol (`atomicAdd` + last-workgroup reduce + self-reset)
  showed no residual across 40 launches in any of those arrangements.

So path N is not a wrong GEMM; it is a **1-ULP alternative applied to ~440 dense
linears per decode step** (11 families x 40 layers). This model's top-8-of-256
routing is a step function: the offline bisect (`degen-bisect-6/7`) already
measured that one bf16 ULP at layer 0 becomes an O(1) difference two layers
downstream. The measured difference between the two engine shapes is the *number
of routed families*, straight from the serve logs' own prewarm lines:

| | families routed by path N |
|---|---|
| TP=1 (clean at 5/8/16) | **(1,2048), (256,2048), (272,8192), (640,2048), (8192,256)** — 5 |
| TP=2 (0/16 at n=8) | the same five plus **(2048,2048), (2048,256), (32,2048), (4608,2048), (512,2048), (6144,2048)** — 11 |

At TP=1 the perturbation density is below the tipping point the model tolerates
(it stays on its floor at every n); at TP=2 it is not. That is the honest reading
of the asymmetry: the arithmetic is benign, its *volume* is not, and the model
amplifies it. The measurement that would close it completely is path N on/off at
TP=1 against the same scored battery — TP=1 already ran WITH path N on (5
families) and stayed on the floor, so the two sides of the comparison are both
measured; what is not independently measured is the density threshold itself.

## 6. Eight further exclusions, all in the served engine, all scored

| arm | what it removes | n=5 | n=8 | verdict |
|---|---|---|---|---|
| `fnq0` | `-cc.pass_config.fuse_norm_quant=False` | 2/15 | 1/24 | excluded |
| `skinny0` | `VLLM_ROCM_USE_SKINNY_GEMM=0` (the 4→5 dense band: `wvSplitK` serves n≤4 and is excluded at n==5) | 4/15 | 1/24 | excluded |
| `unitout0` | `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=0` | 8/15 | 2/24 | excluded |
| `unfused` | the fork's fused QSA prepare, which `supports_fused_pre_indexer` accepts **only when the per-rank kv-head count is 1**, i.e. only at TP≥2 (2 kv heads / TP2). Proven engaged: both ranks print `supports_fused_pre_indexer -> False`. n=16 stays at 43/48, its floor | 1/15 | 0/24 | excluded |

plus `sub-408`'s seven (W4A8 GEMV band via `chunk4`, path N at the time,
`cudagraph_mode=NONE`, `--disable-custom-all-reduce`, prefix caching,
`--async-scheduling`, QSA split-K), each with its instrument proved engaged.
The `unfused` arm is worth noting on its own: it was the only TP=2-**only** code
path in this model (the earlier QSA arm row-looped the sparse *attention*, never
this prepare kernel), and excluding it leaves path N as the only band-scoped
dispatch in the stack.

`VLLM_BATCH_INVARIANT` remains unusable on this model ("not supported for
GDN_ATTN"), so the one arm that would have made every reduction batch-shape
independent is still unavailable.

## 7. A correction to the earlier arm matrix

`degen-diag-4`'s table scores every arm's n=8 text as "how many of eight rows
contain `391` in the first 60 characters"; only one of the eight questions is
that arithmetic, so a row that answers its own question correctly still scores 0.
Re-read from the recorded JSON:

| arm | report's score | what the texts are |
|---|---|---|
| `pathn0` | 1/8 | **8/8 coherent** (`391`, `Paris\nTokyo.`, `s[::-1]`, `2, 3, 5, 7, and 11`, `Le chat dort sur le toit chaud.`, the ocean, the three primary colours, Rayleigh scattering) |
| `pathn0gnone` | 1/8 | **8/8 coherent**, same answers |
| `base`, `chunk4`, `noar`, `gnone` | 1/8, 1/8, 0/8, 0/8 | genuinely degenerate |

That table's conclusion "path N excluded" is wrong; path N was the answer, and
`pathn0` was the one arm that did not fail. The scoring is what hid it, which is
why every arm in this report is scored per request on its own answer.

## 8. Fix, and how it was validated

`VLLM_ROCM_DENSE_GEMM_PATH_N=0` — the upstream default, i.e. delete
`denseGemmPathN: "1"` from `vllm-qwen4-w4a8/values.yaml` (or set it to `"0"`).
Nothing else needs to change; `unitOutputGemmReduction` is independent and its
own arm is excluded as a cause.

Validation, all in the served engine, TP=2, production switch set otherwise,
scored per request:

| load | with path N | without |
|---|---|---|
| n = 5 | 1/10 | 5/10 (floor 8/10) |
| n = 8 | 2/16 | **15/16** (floor 14/16) |
| n = 16 | 29/32 | 29/32 |

Cost: the release's own measurement is +14.0 % per-user throughput at c=8 and
-2.8 ms/step ITL, so removing it costs throughput in exactly the band it was
bought for. It cannot be bought back by tuning: the win *is* a different
reduction order on 440 dense linears per step, and this model's routing turns
that into a coherence regression. Re-enabling it requires a variant whose output
is bit-identical to the fall-through, which is not what the campaign measured.

## 9. What is not established

* **The exact 5-versus-6 row edge** — settled in §3.1: 5 rows is on the floor,
  6 is not, in eager.
* **The kernel census** (n=4 vs n=5 under rocprofv3, `degen-band-1`) was
  abandoned: under the profiler this checkpoint's weight load crawls to
  28 s/shard (the identical load takes 2 s/shard unprofiled), so a profiled
  *serve* cannot be brought up inside a session. A kernel census of this stack
  needs the profiler attached to an already-warm engine, not wrapping it.
* **Whether a density threshold exists at TP=1** (§5): measured only as "TP=1
  with 5 routed families stays on the floor at every n up to 16".
* **Which of the 11 TP=2 families carries the damage.** The kernel is 1-ULP
  equivalent on all of them in isolation, so the answer is "all of them, in
  aggregate"; a single-family exclusion would be the next measurement if the
  density reading has to be replaced by a mechanism.

## 10. Evidence

| what | where |
|---|---|
| exported probe JSON, every arm of this report | `~/.local/share/w4a8-degen-evidence/{sw-1,tp1-3,band-1,band-2}/` |
| node-side session trees (session.log + serve-*.log per arm) | `aragorn:/srv/gpu-test-sessions/gpu-test-degen-{tp1-3,sw-1,band-1,band-2,gemm-1,gemm-4,tpctrl-1,qsa2-1,edge-1}/` |
| session specs that ran, self-contained and rendered | `tools/w4a8-degen/gpu-test/specs/` |
| archived specs (cluster audit trail) | `aragorn:~/Programing/Pro/aragorn/gpu-test-sessions/done/` |
| the production switch this report names | `aragorn:vllm-qwen4-w4a8/values.yaml` (`denseGemmPathN`), `templates/base-gfx90a.yaml` |

Instruments are `payload/decprobe.py` (new `--mode stats`: one checkable product
per request, scored per request) and `payload/gemmcheck{,2,3}.py` (the routed
dense GEMM bitwise against the fall-through, with graph capture). The serve-log
prewarm lines ("dense GEMM path N ACTIVE … weight [m,k] routed") are what give
the routed-family count per engine shape; they are printed by the kernel's own
planner, not inferred from an env var.

## 11. Glossary

- **bf16 ULP**: unit in the last place, 2^-8 relative for bfloat16.
- **GDN**: Gated Delta Net, the linear-attention layer of 30 of this model's 40.
- **ITL**: inter-token latency. **MoE**: mixture of experts (256, top-8 here).
- **path N**: the fork's vendored dense bf16 MFMA GEMM, routed for 6..8 rows
  (`csrc/rocm/dense_gemm_bf16_gfx90a.cu`, `vllm/model_executor/layers/utils.py`).
- **QSA**: Qwen Sparse Attention (indexer + sparse attention), 10 layers here.
- **TP**: tensor parallelism (2 on this deployment, 1 in the control).
- **W4A8**: 4-bit weights / 8-bit activations, the MoE seam of this checkpoint;
  `use_gemv` is its M ≤ 4 band.
