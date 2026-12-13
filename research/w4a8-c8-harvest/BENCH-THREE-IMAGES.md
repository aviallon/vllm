# Three images, three forms: what the fork bought on Qwen4-35B-A3B

Measured 2026-12-13 on `aragorn`, one node, 8×MI210 `gfx90a`, Kueue queue
`gpu-test`, TP=2 per arm, GPU clocks locked by each session's own sidecar, the
production service running beside every measurement. Every number is read from
the pod's own `aiperf` export (summary JSON + per-request records), never from a
parsed log line. `--enforce-eager` nowhere.

## 1. Verdict

Two passes per (arm × form), each (arm × form) its own Kueue job. `median` is
the median of the passes, `±` the spread between them (max − min). The values in
this table are the ones measured **alone** on their NUMA; §3 explains why the
first batch's numbers were not used as-is.

| form | arm | tok/s/user (median ± spread) | aggregated tok/s | ITL p50 / p99 (ms) | TTFT p50 (ms) | `prompt_tokens/TTFT` |
|---|---|---:|---:|---|---:|---:|
| **c=16** | `bf16-upstream` | 32.52 ± 0.04 | 515 | 30.75 / 31.07 | 582 | — |
| | `first-prod` | **36.84 ± 0.14** | **582** | 27.10 / 27.59 | 577 | — |
| | `latest` | 36.45 ± 0.01 | 575 | 27.39 / 27.86 | 577 | — |
| **c=64** | `bf16-upstream` | 20.20 ± 0.05 | 1280 | 49.55 / 49.84 | 883 | — |
| | `first-prod` | 25.78 ± 0.06 | 1628 | 38.78 / 39.15 | 896-1049 | — |
| | `latest` | **25.96 ± 0.05** | **1639** | 38.52 / 38.90 | 893 | — |
| **prefill** | `bf16-upstream` | (86.41 ± 0.21) | — | 11.56 / 11.60 | 1506 | **10 894** |
| (16 384-token | `first-prod` | (86.80 ± 0.01) | — | 11.52 / 11.56 | 1651 | **9 937** |
| cold prompt) | `latest` | (98.74 ± 0.25) | — | **10.12 / 10.15** | 1639 | **10 007** |

The parenthesised `tok/s/user` in the prefill row is the *decode* rate of the 64
output tokens that follow the long prompt — not a prefill figure. It is kept
because it is the only cell measured at c=1, and it is where `latest` diverges
most: ITL 10.12 ms against 11.52 ms, −12 %.

## 2. The genealogy

| form | metric | `first-prod` vs `bf16-upstream`<br/>(what W4A8 costs/buys) | `latest` vs `first-prod`<br/>(what the fork added since) | `latest` vs `bf16-upstream`<br/>(net) |
|---|---|---:|---:|---:|
| c=16 | tok/s/user | +13.3 % | **−1.1 %** | +12.1 % |
| c=64 | tok/s/user | +27.6 % | **+0.7 %** | +28.5 % |
| prefill | prompt tok/s | −8.8 % | **+0.7 %** | −8.1 % |

How far each of those can be leaned on, in the instrument's own terms:

* **c=16, −1.1 %** is the only fork-vs-fork difference that survives both
  batches, and it survives as an *ordering*, not as a magnitude: `latest`'s four
  passes are 36.49, 36.43, 36.45, 36.44 and `first-prod`'s are 37.09, 37.25,
  36.77, 36.91, so every pass of `latest` is below every pass of `first-prod`
  while the same image reproduces itself only to ~0.9 % between batches. It is
  *opposite in sign* to the kernel census — the fused seam removes 41 launches
  and 2.56 µs of kernel time a step and was neutral in the A/B that shipped it —
  so what it measures is more likely the 47 other commits between the two
  images than the seam, at a batch size where launch count still shows.
* **c=64, +0.7 %** is small but survives isolation: both arms now have passes
  agreeing to 0.06, and the two images are 0.17 tok/s apart. Read as "neutral at
  64 streams" rather than as a gain.
* **prefill, +0.7 %** is the firmest of the three: both arms ran alone, the
  passes agree to 0.01 and 0.25 tok/s, and every request of pass 2 lands within
  0.5 % of the same TTFT (§5.1 — the metric is `p50` because the first request
  of a first pass pays the cold code path).

**What the fork bought since the first production image is therefore: nothing
measurable on decode throughput at 16 and 64 streams (−1.1 % and +0.7 %), +0.7 %
on a 16 K prefill, and −12 % per decode step at c=1 after a long prompt — plus
the correctness the first image never had (§5).** That is consistent with what
the campaign measured item by item: the micro-wins were worth a few percent at
c=8, and at c=16/c=64 the same work is overlapped or amortised.

## 3. The interference the run itself measured

Two jobs of mine shared NUMA 1 for most of the first batch (2 cards each of the
4 on that hive). Comparing the two batches cell by cell isolates its effect:

| cell | first batch (co-tenant on the same NUMA) | alone | what the co-tenant cost |
|---|---|---|---|
| `first-prod` c=64 | 24.44 / 26.01 (median 25.23) | 25.75 / 25.81 (25.78) | **−3.4 % on pass 1**, pass 2 unaffected |
| `bf16-upstream` c=64 | 18.80 / 20.33 (19.56) | 20.18 / 20.23 (20.20) | **−6.8 % on pass 1**, pass 2 unaffected |
| `latest` c=64 | 25.94 / 25.93 | 25.93 / 25.98 | none |
| `latest` c=16 | 36.49 / 36.43 | 36.45 / 36.44 | none |
| `first-prod` c=16 | 37.09 / 37.25 (37.17) | 36.77 / 36.91 (36.84) | **+0.9 % in the first batch** — the opposite sign |

The last row is the harness's own resolution limit, not interference: `first-prod`
c=16 was faster in the batch (37.17) than alone (36.84), so the same image
reproduces itself to about **0.9 %** between batches while `latest` reproduces
to 0.03 %. That is why §2's c=16 delta is reported as a *1 % effect whose sign
is stable* rather than as a 1.9 % regression.

So the cost is not a uniform slowdown: it lands on **the first pass after the
model load**, and only in some jobs — the two whose load overlapped another
job's heavy decode. A first pass is 322-442 s long, so a few percent there is a
page-cache-and-host-memory effect, not GPU contention (clocks were locked, and
the cards are exclusive per claim). The lesson for the next campaign: two
Kueue sessions on the same NUMA hive do interfere, on the load-to-first-pass
transition, and the median of two passes does not protect against it — the
first re-run alone is what proves it.

## 4. The three arms, and how each identity was proved

| arm | image (tag @ manifest digest) | checkpoint | what it is |
|---|---|---|---|
| `bf16-upstream` | `docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce…a3e93` | `/srv/models/Qwen4-35B-A3B` | stock vLLM, no fork |
| `first-prod` | `…/brio/vllm-gfx90a:v0.31.1rc0-42b3d6bea7-justai127@sha256:b82e2254…f265c` | `/srv/models/Qwen4-35B-A3B-W4A8` | first image served for this model |
| `latest` | `…/brio/vllm-gfx90a:v0.31.1rc0-75ab820b7c-justai149@sha256:003c3e1a…c4e8` | `/srv/models/Qwen4-35B-A3B-W4A8` | + the fused AR seam, default 1 |

`justai127` and `justai149` both report `vllm 0.31.1rc0+6842863e69` — they are
thin overlays and keep their base's version string, so the release is identified
by the **files**, not by the version. Every session printed the sha256 of the
seven files an overlay can touch, from inside the running image:

| file in the package | `first-prod` | `latest` |
|---|---|---|
| `envs.py`, `kernels/triton/fused_sigmoid_gate_mul.py`, `model_executor/models/qwen3_moe.py`, `model_executor/layers/fused_moe/modular_kernel.py`, `models/qwen4_exp/amd/model.py`, `models/qwen4_exp/amd/hyperconnection.py` | present | present |
| `models/qwen4_exp/amd/ops/hc_ar.py` | **absent** | **present** |

The branch proof is the fused seam's own line at graph capture in `latest`
(`hc_combine_norm_ar path ACTIVE (one-shot; shape=(2, 2048))`, both ranks), plus
its out-of-regime fallback once (`two-launch chain above the fused regime
(one-shot; shape=(16384, 2048))`); `first-prod` prints neither, because the file
is not in that image.

### 4.1 Why the reference is a *newer* upstream image than the Dockerfile's base

Every campaign Dockerfile starts from
`docker.io/vllm/vllm-openai-rocm@sha256:94e39a6e8237…` (built 2026-10-12).
**That image cannot serve this model at all**: its package has no `qwen4_exp`
directory and `grep -c Qwen4Moe …/model_executor/models/registry.py` returns 0 —
checked by listing the image's own files, not by starting it. Qwen4 MoE landed
upstream in `937ab3837e "[Model] Add Qwen4 MoE (#71659)"` on **2026-12-05**,
seven weeks after that base.

"vLLM nu" here is therefore the same upstream image family at the nearest
published build that carries the model: the **2026-12-13 nightly**
(`…@sha256:9a3186ce…`, `vllm 0.35.0rc1.dev892+g5a571ad7f`). Its upstream commit
`5a571ad7f7cb…` has `937ab3837e` as an ancestor
(`git merge-base --is-ancestor` → yes), it contains `models/qwen4_exp/`,
`Qwen4MoeForConditionalGeneration` in the registry and the `qwen4` tool parser,
and it accepts the whole production flag set (`optimization-level`,
`fuse_norm_quant`, `async-scheduling`, `max-cudagraph-capture-size` all present).

This is a finding about the **Dockerfile's pin**, not about the model: the base
the campaign builds from is older than the model's upstream support, so "stock
vLLM" can never be that same digest, and a from-scratch rebuild on it would not
serve Qwen4 either.

## 5. Coherence — a number on a degenerate model is not a number

Each session ran, on its own serve, the campaign's battery (`decprobe --mode
stats`: n = 1, 4, 8, 16, 2 reps, greedy, 12 tokens, eight checkable products with
every answer printed) plus a 700-token prose generation (`longgen`: repeated
tail, distinct 4-grams per 150-word window, and a synthetic loop made from the
model's own text as the discrimination proof).

| arm | n=1 | n=4 | n=8 | n=16 | longgen |
|---|---|---|---|---|---|
| `bf16-upstream` | 2/2 | 8/8 | 16/16 | 32/32 | `COHERENT` (distinct 1.0 per window, no repeated tail; a synthetic loop of that same text flags at 0.252) |
| `latest` | 2/2 | 6/8 · 7/8 | 14/16 · 15/16 | 28/32 · 30/32 | `COHERENT` |
| `first-prod` | 2/2 | 6/8 · 7/8 | **1/16 · 3/16** | 28/32 · 29/32 | `COHERENT` (single stream) |

Three sessions per arm (c=16, c=64, prefill), each with its own pod; the figures
are those sessions', not a pooled figure. Two things stand out beside the
collapse below: **stock vLLM is perfect in all three sessions**, and **both
W4A8 images miss the same single product** (`19*21 → 409`) at n=4 and n=16 — a
quantisation-level numeric difference against bf16, deterministic, not a batch
bug.

**`first-prod` collapses at n=8 and nowhere else**, in all three of its sessions:
the answers stop being words —

```
want=144 '\n\n124  1\n inform\n\n\n'
want=391 '\n\n\n\n  1,\n3/ /\n.'
want=221 '\n\n2 is-able- 11  1'
```

— and 13 to 15 of 16 requests are wrong. That is the split-K workspace race the
per-stream-workspace commit (`c439f2398b`, "give path N's split-K workspace one
region per stream") fixes, and it is confined to n = 6..8 because that is the
band path N's windowed GEMM is routed at (every W4A8 arm logs `dense GEMM path N
ACTIVE … routed at n=6..8`). At c=16 and c=64 the batched shapes are outside that
band, which is why those arms are usable — but **`first-prod` is not a valid
serving configuration at 6 to 8 concurrent requests**, and its throughput numbers
above are the throughput of an engine that returns charabia in that band.

`latest` stays in the normal band (87-94 % at n=8, 88-94 % at n=16), as does
stock vLLM (100 %).

### 5.1 The prefill's per-request TTFT (why the metric is p50)

Three unique 16 406-token prompts per pass, cold — no shared prefix, prefix
caching on but nothing to hit:

| arm | pass 1 TTFT (s) | pass 2 TTFT (s) |
|---|---|---|
| `bf16-upstream` | 1.503, 1.508, **3.200** | 1.503, 1.503, 1.512 |
| `first-prod` | 1.647, 1.652, **3.289** | 1.650, 1.650, 1.658 |
| `latest` | 1.638, 1.639, **3.405** | 1.639, 1.639, 1.647 |

One request of a first pass pays the cold code path (about 2× the warm TTFT);
the other two, and all three of pass 2, agree to within 0.5 %. A prefix-cache
hit would show as a *smaller* TTFT, never larger, so the outlier is warmup and
the p50 is the honest warm-cold-KV prefill rate.

## 6. Method

### 6.1 Serving configuration — quoted from the live prod pod

The three arms carry production's `VLLM_ADDITIONAL_ARGS` verbatim (revision 4,
pod `qwen4-35b-a3b-w4a8-kserve-…-qbtc7`), so this is not a benchmark-only flag
set:

```
--tensor-parallel-size 2 --trust-remote-code --served-model-name qwen4-speed
--port 8123 --max-num-seqs 128 --async-scheduling --enable-prefix-caching
--seed 42 --generation-config=auto --gpu-memory-utilization 0.95
--max-num-batched-tokens <4096 | 16384> --optimization-level 3
-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256
-cc.pass_config.fuse_norm_quant=True
--enable-auto-tool-choice --tool-call-parser qwen4
```

plus prod's env: `HSA_ENABLE_IPC_MODE_LEGACY=0`,
`VLLM_ROCM_DENSE_GEMM_PATH_N=1`, `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`,
`VLLM_WORKER_MULTIPROC_METHOD=spawn`,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, `HF_HUB_OFFLINE=1`, and
`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`. Every session printed
`SERVE_HEALTH_OK=1` and `SERVE_FLAGSET=prod`; the degraded retry path (which
drops only the tool-parser pair and reports itself) was never taken.

The only per-form difference is `--max-num-batched-tokens`: **4096** for the two
decode forms (prod's own value) and **16384** for the prefill form, which is the
variable that form exists to measure.

### 6.2 The three forms

`aiperf==0.14.0` pinned, `--endpoint-type chat` per the decode recipe,
`--use-server-token-count`, `--export-level records` so TTFT keeps a
per-request distribution.

| form | aiperf shape |
|---|---|
| `c=16` | `--concurrency 16 --request-count 64 --warmup-request-count 16 --isl 1 --osl 2048 --shared-system-prompt-length 256 --extra-inputs min_tokens:2048 --itl-sla-ms 20` |
| `c=64` | the same at `--concurrency 64 --request-count 256 --warmup-request-count 64` |
| `prefill` | `--concurrency 1 --request-count 3 --isl 16384 --isl-stddev 0 --osl 64 --extra-inputs min_tokens:64`, a **different `--random-seed` per pass** so no prompt of pass 2 is a prefix-cache hit of pass 1 |

Server-side input length came out at 16 406 tokens (16 384 synthetic + chat
template) and output at exactly 2048 / 64 in every pass; error rate 0 everywhere.

### 6.3 Conditions

Kueue `gpu-test` (8 GPU, 32 CPU, 256 Gi) admitted what fit; sessions were pinned
to an explicit NUMA with a DRA CEL selector, clocks locked per session
(`clock lock acked` in all fourteen runs). **96 Gi per pod**: 78 Gi is not
enough — both first attempts were `OOMKilled` (exit 137) four minutes into the
load, in the cgroup and not on the GPU, because the 76 GiB checkpoint's page
cache counts there. The production service (2 cards on NUMA 0) kept serving real
traffic throughout, and another worker's bf16 probe held NUMA 0 until 13:52.

## 7. The instrument's own record

Six things went wrong before any number was trusted, and each was fixed by
fixing the instrument, never by bending the claim:

1. **A duplicated `--random-seed`** (once in the form's args, once by the pass
   runner) made aiperf refuse every decode pass — `Parameter --random-seed
   specified multiple times`, `PASS_n_RC=1`. It cost one 6-minute job and is why
   a failing pass shows as `RC=1` rather than as a missing number.
2. **78 Gi OOMKilled two pods** at load (exit 137) — §6.3.
3. **The bf16 arm's client could not load the checkpoint's tokenizer**
   (`ImportError: … requires … xgrammar`): the upstream image does not carry it,
   and aiperf is the only user of that venv, so xgrammar is installed there. The
   engine under test is untouched.
4. **`longgen` was called with a base URL instead of the completions path**
   (`HTTP 404`) in the two first sessions; fixed for the rest, and the decprobe
   battery covers every arm regardless.
5. **A bf16 serve left 67.5 GB per card after `SIGKILL`**, so its own "VRAM
   released" guard failed the arm at 15 minutes. The next job on those cards
   reallocated them cleanly once the pod was gone: the leak is not permanent,
   and the guard is doing real work.
6. **A DRA claim of 2 GPUs pinned `numaNode == 0` could not be allocated while
   another claim held 2 of that NUMA's 4 cards** (the pod sat `Pending`,
   `cannot allocate all claims`), while the identical claim on `numaNode == 1`
   was allocated immediately. All arms were consequently pinned to NUMA 1, and
   the bf16 c=16 arm to NUMA 0 once the other worker's probe released it.

## 8. Redeploy

`latest` (`justai149`) is coherent (§5) and measured; it was deployed to
production after the last measurement, with the values pin alone changing:

* `aragorn/helmfile/values/vllm-qwen4-w4a8.yaml` — tag + manifest digest;
* `aragorn/helmfile.yaml` — the release's overview comment now names the image
  and points at this report;
* `helmfile -e default -l name=vllm-qwen4-w4a8 diff` showed **one** changed line
  (the image) before applying.

Applied 2026-12-13, **revision 5** (was 4), pod
`qwen4-35b-a3b-w4a8-kserve-7d96575bd4-z7bfm` `1/1 Running`:

* the container image is `…-justai149@sha256:003c3e1a…c4e8`;
* the seven overlay files' sha256 inside the pod equal `git cat-file blob
  75ab820b7c:<path>` for all seven — the running code is the merged tree bit for
  bit;
* the log shows the fused seam active (`hc_combine_norm_ar path ACTIVE
  (one-shot; shape=(2, 2048))`) and its documented fallback on the 4 096-row
  chunked prefill;
* on the deployed service: coherence 1/1, 3/4, **7/8**, 14/16 (every miss the
  same single product), and a 500-token prose generation with distinct 4-grams
  0.99 and no repeated tail.

Full evidence: `research/w4a8-c8-harvest/evidence-prod-justai149/PROD-JUSTAI149.md`.

## 9. Artifacts

* `research/w4a8-c8-harvest/evidence-bench3/<session>/` — one directory per
  session (fourteen runs), each with `session.log` (identity, clocks, health,
  passes, coherence), the per-pass `summary-*.json` (the source of every number
  in §1), the serve log and a 5 s GPU sampler for the whole run; `table.json` is
  the machine-readable summary. The bulky raw per-pass `aiperf` trees (6.5 MB of
  per-chunk ITL arrays per c=64 pass) are **outside git**, at
  `~/.local/share/vllm-c8-evidence/bench3/`, and `INDEX-RAW.md` maps every moved
  artifact to its path — nothing was discarded, only kept where git should not
  carry it.
* `tools/w4a8-three-image/` — the renderer
  (`make_three_image_session.py`), the payloads (`summarize.py`, `decprobe.py`,
  `longgen.py`), the analysis (`analyze.py`), the rendered specs (`specs/`) and
  the archived submissions (`sessions/`, `sessions/done/`), plus
  `registry.py` (Harbor tags/digests without the secret ever entering argv or a
  log).
