# Qwen4-35B-A3B speed: BF16 vs W4A8-int4 on 2× MI210 (gfx90a) — DRAFT

- **Date**: 2026-12-09 (Europe/Paris), sessions ran 15:37–16:20 Paris time
- **Branch**: `rebase-prep-qwen4-20261208`
- **Image** (both arms, unchanged):
  `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121`
  digest `sha256:649411d4e0de241baa44275be6bcfaa536d1d668ef5a33bb1730839918f9f9bf`,
  wheel `vllm 0.31.1rc0+05ebd35c43`
- **Hardware**: 2× AMD Instinct MI210, `gfx90a:sramecc+:xnack-`, 64.0 GiB each,
  tensor parallel 2 (TP=2), exclusive device claim per session

## Status: no valid performance number yet

Operator directive of 2026-12-09: `--enforce-eager` is **disallowed** for this
benchmark (« this is disallowed, as it annihilates performance on this model »).
Every session below served with `--enforce-eager`, so **the latency and
throughput figures in §5 are smoke, not measurements**, and are not to be quoted
as the speed of either arm. They are kept because they are the only runs that
exist on this wheel, and because the harness that produced them is reusable.

The draft is blocked on one input: the approved serve-flag set. Once it arrives,
the same scripts re-run unchanged except for the `SERVE` constant in
`tools/rebase-prep/w4a8-qwen4/make_speed_session.py`.

## 1. What is established here (independent of the serve flags)

### 1.1 Session harness: render → patch → apply

The stock session template mounts no checkpoint. A session that loads one must
be patched between render and apply, or `vllm serve` dies four minutes in with
`OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name':
'/srv/models/Qwen4-35B-A3B'` — `transformers` reads the missing local path as a
Hugging Face repository id. Measured, session `gpu-test-qwen4-speed-bf1-1`
(evidence: `aragorn:/srv/gpu-test-sessions/gpu-test-qwen4-speed-bf1-1/session.log`).

`tools/rebase-prep/w4a8-qwen4/submit_speed_session.sh` does the three steps
explicitly, keeps `rendered-<name>.yaml` and `patched-<name>.yaml` as evidence,
and refuses a session name that was already used. The mount comes from
`patch_models_mount.py` (read-only hostPath `/srv/models`, `session` container
only) — the same adjustment the BF16 validation session `qwen4-bf1-1` used.

### 1.2 aiperf, inside the pod

`aiperf` is not in the image. The session installs it in-pod, pinned:
`uv venv /work/av --python 3.12 --system-site-packages` + `uv pip install
aiperf==0.14.0` (86 s). `--system-site-packages` is required: the Qwen4
tokenizer needs `trust_remote_code`, whose module imports `xgrammar`, which the
image already has. Client and server share the pod, so every number is measured
over `http://127.0.0.1:8123` **inside the pod** — this is not the public API and
not the ingress path.

Two CLI facts, both measured:

- `--tokenizer /srv/models/Qwen4-35B-A3B` needs `--tokenizer-trust-remote-code`,
  otherwise aiperf refuses with `TokenizerError` and points at
  `--tokenizer-trust-remote-code`.
- `--warmup-request-count 0` and `--shared-system-prompt-length 0` are **rejected**
  by aiperf 0.14.0 (`Input should be greater than 0` / `greater than or equal to
  1`). A cold prefill form must simply omit both flags. This is what killed the
  BF16 prefill form in session `bf1-2` (`F3_RC=1`, log
  `evidence/speed/bf1-2/aiperf-f3-prefill.log.txt`).

The recipes were validated against a mock OpenAI-compatible server
(`mock_chat_server.py`, in this directory) before any GPU time was spent: it
records the request bodies, which confirmed the shape aiperf sends
(`messages`/`prompt`, `stream`, `max_completion_tokens`/`max_tokens`,
`min_tokens`, `stream_options.include_usage`).

`--endpoint-type completions`, not `chat`: the checkpoint ships **no chat
template** — `tokenizer_config.json` declares
`"tokenizer_class": "Qwen4Tokenizer"` with an `auto_map` entry, and carries no
`chat_template` key. This differs from the `~/Programing/Pro/aiperf-venv`
recipes, which target a gateway serving a chat model.

### 1.3 The softmax top-k route, per arm (resolves the merge caveat)

The gfx90a merge restores a guard that routes gfx90a softmax top-k to the vLLM
kernel where the prep image would route to AITER's when `VLLM_ROCM_USE_AITER=1`.
Measured in both sessions, before any model load:

```
AITER_ROCM_ARCH=gfx942;gfx950
VLLM_ROCM_USE_AITER = None
is_fused_moe_enabled = False
is_topk_gating_enabled = False
SOFTMAX_TOPK_ROUTE = vllm.model_executor.layers.fused_moe.router.fused_topk_router vllm_topk_softmax
```

Identical in both arms (`evidence/speed/bf1-2/session.log.txt:24-29`,
`evidence/speed/w4a8-1/session.log.txt:24-29`). `AITER_ROCM_ARCH` does not contain
`gfx90a`, AITER is off by default, and the sessions set no `VLLM_ROCM_*`
variable — so **both arms take the vLLM top-k kernel on this image**, and the
merge's guard changes nothing about this A/B. The caveat stands as a fact about
the two images, not about these runs: *prep image ≠ merged gfx90a image on this
point, but neither arm here was on the AITER route.*

### 1.4 MoE expert dispatch, per arm (INFO level, from the serve log)

```
bf16 : moe | 40 | TritonExperts            | language_model.model.layers.[0-39].mlp.experts.routed_experts
w4a8 : moe | 40 | Gfx90aW4A8Int8Experts [w=int4, a=none] | language_model.model.layers.[0-39].mlp.experts.routed_experts
```

(`evidence/speed/bf1-2/serve-key-lines.txt:2`,
`evidence/speed/w4a8-1/serve-key-lines.txt:2`.) The W4A8 arm really runs the
seam's gfx90a kernel; the BF16 arm runs the Triton experts.

### 1.5 GPU conditions (clocks are not lockable in-session)

`lock_clocks=false`, so clocks are observed, not pinned. A 5 s `rocm-smi`
sampler ran for the whole session (`evidence/speed/*/gpu-sample.txt`, with the
aggregates the numbers below come from in `gpu-sample-summary.txt`):

| | BF16 session | W4A8 session |
|---|---|---|
| samples (5 s each) | 258 | 166 |
| sclk samples at 1700 MHz (max) / at 800 MHz (idle) | 372 / 144 | 230 / 102 |
| sclk / mclk before load | 800 / 1600 MHz | 800 / 1600 MHz |
| GPU use while busy, mean (GPU0 / GPU1) | 55.0 % / 75.5 % | 71.3 % / 61.5 % |
| HBM temperature over the run, min → max (GPU0) | 57 → 70 °C | 58 → 66 °C |

sclk never sat below 1700 MHz while the GPU was busy, so no clock throttling
contaminated the smoke numbers. The TP=2 split is uneven (one card carries more
than the other; both reach 100 % at some samples) — a property of this
eager-mode configuration, recorded as a finding and not explained here.

## 2. Protocol (the three forms)

Four aiperf invocations per arm, same seed (`--random-seed 1234`), same serve
flags, same `--max-model-len 4096`, same sampling, `--use-server-token-count` so
that input/output sequence lengths (ISL/OSL) are the **server's** counts.

| form | concurrency | requests | ISL | OSL | warmup | shared prefix |
|---|---|---|---|---|---|---|
| F1 single stream | 1 | 8 | 1024 | 512 | 2 | 256 |
| F2a concurrent | 8 | 32 | 1024 | 256 | 8 | 256 |
| F2b concurrent | 32 | 128 | 1024 | 256 | 32 | 256 |
| F3 prefill | 1 | 8 | 3200 (≈70 % of 4096) | 32 | none | none |

`--extra-inputs min_tokens:<osl>` pins the generation length so OSL cannot drift
with end-of-sequence. `--max-num-seqs 32` in both arms; the BF16 arm's own log
reports `GPU KV cache size: 353,219 tokens, Maximum concurrency for 4,096 tokens
per request: 86.24x`, so 32 in-flight requests fit in both.

Measured ISL/OSL came out exact in every completed form (ISL 1024.00, OSL 512.00
/ 256.00, error rate 0.00 %) — the recipes do what they say.

## 3. Memory facts (valid: load-time, unaffected by eager)

| | BF16 | W4A8-int4 | ratio |
|---|---|---|---|
| checkpoint on disk (`du -sh`) | 106 G | 77 G | 0.73× |
| GPU KV cache, tokens | 353,219 | 806,671 | **2.28×** |
| "Maximum concurrency for 4,096 tokens per request" | 86.24× | 196.94× | 2.28× |
| free device memory after warmup | 19.2 GiB | 40.05 GiB | +20.85 GiB |
| peak VRAM per GPU (`--gpu-memory-utilization 0.92`) | 59.29 GiB | 58.97 GiB | — |

Sources: `evidence/speed/bf1-2/session.log.txt:82-84`,
`evidence/speed/w4a8-1/session.log.txt:82-84`; peak VRAM from the `rocm-smi` sampler.

The last row is the point worth keeping: at a fixed `--gpu-memory-utilization`,
the quantised arm does **not** show up as lower VRAM — it converts the freed
weight bytes into 2.28× the KV cache. A memory win only appears if the
utilization cap is lowered on purpose.

## 4. Tokenizer identity across arms

`sha256sum` of `tokenizer_config.json`, `tokenization_qwen4.py` and
`tiktoken.model` is byte-identical between `/srv/models/Qwen4-35B-A3B` and
`/srv/models/Qwen4-35B-A3B-W4A8` (both sessions), so the two arms cannot differ
by tokenisation.

## 5. Smoke runs — INVALID for performance

`--enforce-eager`, no CUDA graphs (`Cudagraph is disabled under eager mode`,
`evidence/speed/bf1-2/serve-key-lines.txt` carries the engine config; the raw
line is `serve.log:17` on the node, and the same line exists for the W4A8 arm).
**Not measurements.** Recorded so nothing is lost and so the invalidity is on the
record.

| form | metric | BF16 | W4A8-int4 | ratio W4A8/BF16 |
|---|---|---|---|---|
| F1 c=1 | output tok/s | 8.84 | 9.31 | 1.05× |
| F1 c=1 | tok/s/user | 8.89 | 9.46 | 1.06× |
| F1 c=1 | ITL, ms | 112.93 | 107.33 | 0.95× |
| F1 c=1 | TTFT, ms | 181.02 | 172.33 | 0.95× |
| F2a c=8 | output tok/s | 57.57 | not run | — |
| F2a c=8 | tok/s/user | 7.31 | not run | — |
| F2a c=8 | ITL, ms | 136.79 | not run | — |
| F2a c=8 | TTFT, ms | 592.12 | not run | — |
| F2b c=32 | output tok/s | 217.59 | not run | — |
| F2b c=32 | tok/s/user | 7.09 | not run | — |
| F2b c=32 | ITL, ms | 141.10 | not run | — |
| F2b c=32 | TTFT, ms | 1134.89 | not run | — |
| F3 prefill | prefill tok/s | not run (CLI trap) | not run | — |

Sources: `evidence/speed/bf1-2/aiperf-f*/profile_export_aiperf.json`,
`evidence/speed/w4a8-1/aiperf-f1-c1/profile_export_aiperf.json`, and the summary
block at the end of each `session.log.txt`. Request counts: F1 8, F2a 32, F2b 128,
all completed with 0 errors.

Why these numbers cannot stand as a speed comparison, in one line: under eager
decode the step is dominated by per-token kernel launches and synchronisation
rather than by weight traffic, so the byte-count advantage of int4 weights cannot
surface. For scale: the model is named A3B (≈3 B active parameters of 35 B
total); at bf16 that is ≈6 GB of weight traffic per token, i.e. ≈1.9 ms/token at
the MI210's 1.6 TB/s — an idealised roofline near 530 tok/s (an
order-of-magnitude estimate, ignoring expert replication across a batch). The
measured 8.8 tok/s is ≈60× below it. A 5 % delta in that regime is a statement
about launch overhead, not about the quantisation.

The W4A8 column of F2a/F2b is empty because that session was killed by the
operator directive during F2a (its aiperf log shows the profiling phase started
and no aggregate written: `evidence/speed/w4a8-1/aiperf-f2-c8.log.txt`).

## 6. What remains, and what it will cost

Blocked on the approved serve-flag set. Then, per arm, one session running F1,
F2a, F2b, F3 (≈ 5 min load + ≈ 13 min of aiperf for BF16 at the current decode
speed), plus one repeat of F1 for run-to-run spread if the budget allows. Four
sessions of the six-session budget have been used:
`qwen4-speed-bf1-1` (harness failure), `bf1-2` (smoke, above), `w4a8-1` (smoke,
killed), `bf1-3` (queued, killed before starting; no results directory was ever
created).

## 7. Log pointers

Everything below is on `aragorn` under `/srv/gpu-test-sessions/` and copied into
this repository (only the files a number is quoted from):

- `gpu-test-qwen4-speed-bf1-1/session.log` — the missing-mount failure
- `gpu-test-qwen4-speed-bf1-2/` → `evidence/speed/bf1-2/`:
  `session.log.txt` (identity, top-k route, serve, KV cache, summary),
  `serve-key-lines.txt`, `aiperf-f1-c1*`, `aiperf-f2-c8*`,
  `aiperf-f2-c32*`, `aiperf-f3-prefill.log.txt` (the CLI rejection),
  `clocks-{before,after-load,after-forms}.txt`, `gpu-sample.txt` + `gpu-sample-summary.txt`
- `gpu-test-qwen4-speed-w4a8-1/` → `evidence/speed/w4a8-1/`: same set, plus
  `aiperf-f2-c8.log.txt` (started, killed before writing aggregates)
- the raw `serve.log` of both sessions stays on the node (the aiperf `/metrics`
  scrape lines are the bulk of it); the lines the report quotes are extracted in
  `serve-key-lines.txt`
- session specs archived by `gpu-test-session.sh done` in
  `aragorn/gpu-test-sessions/done/`

## Glossary

- **aiperf** — the load generator this project requires for every performance
  number; recipes live in `~/Programing/Pro/aiperf-venv`.
- **BF16** — bfloat16, the unquantised checkpoint (`/srv/models/Qwen4-35B-A3B`).
- **DRA** — Dynamic Resource Allocation, the Kubernetes device-claim API used to
  grant a session its GPUs exclusively.
- **ITL** — inter-token latency: mean time between two streamed output tokens.
- **ISL / OSL** — input / output sequence length, in tokens, as reported by the
  server's usage block.
- **KV cache** — the key/value (and, for this model's gated-delta-network layers,
  recurrent-state) cache sized by vLLM after warmup.
- **MoE** — mixture of experts; this model activates 8 of 256 experts per token.
- **PLE / Engram** — Qwen4's per-layer embedding ("Engram") tables. Unquantised
  and CPU-offloaded (`weight_device=cpu, pinned=True`) in the BF16 session
  `qwen4-bf1-1` of this wheel; not re-checked in the W4A8 arm.
- **sclk / mclk** — shader (core) and memory clock.
- **TP=2** — tensor parallelism over two GPUs.
- **TTFT** — time to first token.
- **W4A8-int4** — int4 group-128 weights with dynamic per-token int8
  activations, served by the seam's gfx90a HIP MoE kernel.
