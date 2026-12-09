# Qwen4-35B-A3B speed: BF16 vs W4A8-int4 on 2× MI210 (gfx90a)

- **Date**: 2026-12-09 (Europe/Paris). Valid A/B: sessions `gpu-test-qwen4-speed-ab-1`
  (16:41–17:09) and `gpu-test-qwen4-speed-f3-1` (17:13–17:37). Invalidated eager
  runs: 15:37–16:20.
- **Branch**: `rebase-prep-qwen4-20261208`
- **Image** (both arms, unchanged):
  `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121`
  digest `sha256:649411d4e0de241baa44275be6bcfaa536d1d668ef5a33bb1730839918f9f9bf`,
  wheel `vllm 0.31.1rc0+05ebd35c43`
- **Hardware**: 2× AMD Instinct MI210, `gfx90a:sramecc+:xnack-`, 64.0 GiB each,
  tensor parallel 2 (TP=2), exclusive device claim per session
- **Measured surface**: `http://127.0.0.1:8123` **inside the session pod**
  (aiperf and the server in the same pod). This is not the public API and not the
  ingress path: no gateway, no TLS, no network hop is in any number below.
- **Both arms ran in the same session** for F1/F2, and again in the same session
  for F3, so each comparison shares one machine state, one day and one set of
  clocks. Only the checkpoint differs.

## 1. Headline: three forms, BF16 vs W4A8-int4

Approved flag set (§2), `--performance-mode interactivity` for F1/F2 and
`throughput` for F3. `out tok/s` is the run-level aggregate; `tok/s/user` is the
per-request rate; `ITL` is given as p50, which is robust to the tail discussed in
§9; `TTFT` is the mean. Every form completed with `Request Error Rate 0.00 %` and
the exact requested lengths (ISL 1024.00 / OSL 512.00 / 256.00 / 734003.00 /
131072.00).

| form | metric | BF16 | W4A8-int4 | ratio W4A8/BF16 |
|---|---|---|---|---|
| **F1 single stream** (c=1, isl 1024, osl 512) | out tok/s | **96.50** | **80.39** | **0.83×** |
| | tok/s/user | 100.07 | 82.59 | 0.83× |
| | ITL, ms (p50) | 9.89 | 12.10 | 1.22× (worse) |
| | TTFT, ms | 192.82 | 176.91 | 0.92× (better) |
| **F2a concurrent** (c=8, isl 1024, osl 256) | out tok/s | **299.98** | **234.91** | **0.78×** |
| | tok/s/user | 40.83 | 35.77 | 0.88× |
| | ITL, ms (p50) | 24.56 | 24.39 | 0.99× |
| | TTFT, ms | 564.80 | 599.38 | 1.06× |
| **F2b concurrent** (c=32, isl 1024, osl 256) | out tok/s | **764.19** | **750.82** | **0.98×** |
| | tok/s/user | 26.80 | 26.56 | 0.99× |
| | ITL, ms (p50) | 37.88 | 38.23 | 1.01× |
| | TTFT, ms | 1122.18 | 1224.58 | 1.09× |
| **F3 prefill** (c=1, isl 734,003 = 70 % of context, osl 32, cold) | prefill tok/s | **7,609.2** | **6,686.0** | **0.88×** |
| | TTFT, ms | 96,497.5 | 109,836.1 | 1.14× |
| | ITL, ms (p50) | 11.32 | 13.53 | 1.20× |
| *F3 second length* (isl 131,072, osl 32, cold) | prefill tok/s | 9,086.4 | 8,233.6 | 0.91× |
| | TTFT, ms | 14,489.5 | 15,970.2 | 1.10× |

`prefill tok/s` is aiperf's `prefill_throughput_per_user`, the per-request mean of
ISL/TTFT. Sources: `evidence/speed/ab-1/aiperf-*/profile_export_aiperf.json`,
`evidence/speed/f3-1/aiperf-*/profile_export_aiperf.json`, and the summary block at
the end of each `session.log.txt`.

**Reading of the table: the int4 arm is not faster in any form on this wheel.**
It is 17 % slower single-stream, 22 % slower at c=8, at parity at c=32 (within
2 %), and 12 % slower at cold prefill over 70 % of the context — while every
latency figure except single-stream TTFT is 1–22 % worse. What it buys is memory
(§6), not speed.

The bandwidth arithmetic, to show the int4 arm is *not* limited by weight
traffic: at 100.07 tok/s single-stream, BF16 moves ≈6 GB of active weights per
token, i.e. ≈600 GB/s — a third of one MI210's 1.6 TB/s. At 82.59 tok/s the int4
arm moves ≈1.5 GB per token, i.e. ≈124 GB/s — 8 % of the card's bandwidth. Four
times less traffic, 8 % of the roofline, and still slower: the gfx90a W4A8 HIP
kernel is overhead-bound (dequantisation + small-batch GEMM), not
bandwidth-bound. That is a property of the kernel, not of the checkpoint.

## 2. The serve flag set, flag by flag

Identical for both arms. Every flag below is confirmed in the engine's own
`non-default args` line of each serve log (`serve-{arm}-{mode}.log.txt:8`) and in the
resolved config line.

| flag | resolved value (from the engine) |
|---|---|
| `--tensor-parallel-size 2` | `tensor_parallel_size = 2` |
| `--max-num-seqs 128` | `max_num_seqs = 128` |
| `--async-scheduling` | `async_scheduling = True` |
| `--enable-prefix-caching` | `enable_prefix_caching = True` |
| `--seed 42` | `seed = 42` |
| `--generation-config=auto` | `generation_config = 'auto'` |
| `--gpu-memory-utilization 0.95` | `gpu_memory_utilization = 0.95` |
| `--max-num-batched-tokens 4096` | `max_num_batched_tokens = 4096` |
| `--optimization-level 3` | `optimization_level = '3'` |
| `-cc.cudagraph_mode=FULL_DECODE_ONLY` | `'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>` |
| `--max-cudagraph-capture-size 256` | `max_cudagraph_capture_size = 256` |
| `-cc.pass_config.fuse_norm_quant=True` | `fuse_norm_quant = True` |
| `--performance-mode interactivity` / `throughput` | `performance_mode = 'interactivity'` / `'throughput'` |
| *(not passed)* `--max-model-len` | **auto → `Using max model len 1048576`** |

Deliberately **not** passed: `--max-model-len` (auto, operator decision),
`--enforce-eager` (disallowed), `--quantization` (comes from the checkpoint),
`--moe-backend` (auto), `--kv-cache-dtype` (separate future item; KV is bf16 auto
in this A/B).

Environment, identical for both arms: `HSA_ENABLE_IPC_MODE_LEGACY=0`,
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, `PYTHONDONTWRITEBYTECODE=1`,
`VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`.
No `VLLM_ROCM_*` variable was set.

### 2.1 `--max-model-len` auto: started, and served a 734k-token request

The checkpoint declares `max_position_embeddings = 1048576`, so auto resolved to
`Using max model len 1048576` in all six serves — the operator-flagged startup
risk **did not materialise**. This fork's extensible KV cache makes it work: the
cache is sized to a large *virtual* capacity with `0.02 GiB committed` after
warmup, and physical blocks are committed as sequences grow. Both arms start with
`Maximum concurrency for 1,048,576 tokens per request: 1.55x` (BF16) and `3.49x`
(W4A8). Nothing was capped by hand, and F3 then went further and actually served
734,003-token prompts.

## 3. Flag validation, done against the wheel before any GPU time

### 3.1 `vllm serve --help` cannot run without a GPU on this wheel

On a GPU-less pod of the same image, `vllm serve --help` dies at import:
`vllm/platforms/rocm.py:211 _get_gcn_arch()` calls
`torch.cuda.get_device_properties("cuda")` at module import, so even `--help`
raises `RuntimeError: No CUDA GPUs are available`. That is itself a finding.

Validation was therefore done with `tools/rebase-prep/w4a8-qwen4/cli_probe.py`,
which substitutes only that one properties object and then runs the real
`vllm.entrypoints.cli.main`. Proof that this validates *the wheel* and not some
other tree: the wheel's `arg_utils.py`, `config/vllm.py`, `envs.py` and
`config/engram.py` are byte-identical to this repository
(`sha256 38a2ebabe14a…`, `25bfc246bb19…`, `d7ae463d9e8b…`, `7875933fb408…`).

- `--help=all` produced 2,895 lines; every flag above was found in it.
- The full approved argv was parsed by the real CLI: **0 occurrences of
  "unrecognized arguments"**, then it failed later on CPU-device model
  inspection, as expected without a GPU.
- **Negative control** (so the check is known to discriminate): the same probe
  with `--definitely-not-a-flag 1` added exits 2 with
  `vllm: error: unrecognized arguments: --definitely-not-a-flag 1`.

### 3.2 Findings from the validation

1. **`VLLM_USE_V2_MODEL_RUNNER=1` is accepted but redundant.** The tree
   special-cases it (`vllm/platforms/interface.py:1697-1704`): any value other
   than `1` raises `… is no longer supported: Model Runner V1 has been removed`,
   and `1` logs a warning. Every serve log carries it verbatim:
   `WARNING [interface.py:1703] VLLM_USE_V2_MODEL_RUNNER=1 is redundant and can
   be unset: Model Runner V1 has been removed.` The variable was **kept**, not
   dropped, so the operator's intent is on the record; V2 is the only runner
   regardless.
2. **`--max-cudagraph-capture-size` is deprecated on this wheel.** Help text and a
   runtime warning both say so:
   `WARNING [vllm.py:2889] cudagraph_capture_sizes and max_cudagraph_capture_size
   are deprecated. Set the token counts of prefill CUDA graphs with
   prefill_cudagraph_capture_token_sizes or max_prefill_cudagraph_capture_tokens,
   and the request counts of decode CUDA graphs with
   decode_cudagraph_capture_request_sizes or max_decode_cudagraph_capture_requests.`
   It is not a no-op — the value is still consumed
   (`vllm/config/compilation.py:72`) and graphs were captured
   (`Capturing CUDA graphs (FULL): 44 graphs`). Kept as approved; the successor
   knobs are the ones to migrate to.
3. **`--performance-mode` is a serve-level flag**, not a per-request one
   (`{balanced, interactivity, throughput}`, default `balanced`). The approved
   protocol therefore needs a **server restart between F2 and F3**: each arm was
   served twice, and the second start is gated on the first engine's VRAM being
   released (observed: 10 s in all six transitions).
4. **`-cc.cudagraph_mode` / `-cc.pass_config.*` have no `--help` entry of their
   own** — they are `CompilationConfig` fields reached through the config-group
   syntax, which the help documents by example (`-cc.cudagraph_mode=none`). Both
   were accepted by the real parser and both landed (§2).
5. **`--optimization-level 3` is `O3`, documented in source as
   "Currently the same as -O2s"** (`vllm/config/vllm.py:196-197`). It is not a
   distinct optimisation tier on this wheel; it is not harmful, just not more
   than O2.

## 4. Engram offload: proven active in both arms

`vllm/config/engram.py:47` is `cpu_offload: bool = True`, i.e. the operator's
belief is correct and the default suffices. No flag was added. An explicit engine
option does exist (`--engram-config`, a config group registered at
`vllm/engine/arg_utils.py:1963`), so it *could* be set to
`--engram-config.cpu_offload=False`; it was not, and must not be.

Proven per arm, per phase, from each serve log (`vllm/config/vllm.py:1682` logs it
at INFO), six serves in total — every one of them has the line at file line 16,
and all six read `cpu_offload=True`:

```
serve-bf16-interactivity.log:16   Resolved Engram configuration: EngramConfig(cpu_offload=True, disk_offload=False, embedding_across_dp=False, dp_shared_memory=False, use_thp=False, peer_group_size=0, ...)
serve-bf16-throughput.log:16      Resolved Engram configuration: EngramConfig(cpu_offload=True, disk_offload=False, ...)
serve-w4a8-interactivity.log:16   Resolved Engram configuration: EngramConfig(cpu_offload=True, disk_offload=False, ...)
serve-w4a8-throughput.log:16      Resolved Engram configuration: EngramConfig(cpu_offload=True, disk_offload=False, ...)
```

(plus the same two lines in the `f3-1` session's throughput serves). All are
`cpu_offload=True`; `disk_offload=False` — which would take precedence over
`cpu_offload` — is confirmed off. Nothing to report as a divergence.

## 5. Route and dispatch, per arm

Softmax top-k route, measured before any model load, identical in both arms
(`evidence/speed/ab-1/session.log.txt:24-29`,
`evidence/speed/f3-1/session.log.txt:31-36`):

```
AITER_ROCM_ARCH=gfx942;gfx950
VLLM_ROCM_USE_AITER = None
is_fused_moe_enabled = False
is_topk_gating_enabled = False
SOFTMAX_TOPK_ROUTE = vllm.model_executor.layers.fused_moe.router.fused_topk_router vllm_topk_softmax
```

`gfx90a` is outside `AITER_ROCM_ARCH`, AITER is off, and no `VLLM_ROCM_*`
variable was set — so **both arms take the vLLM top-k kernel**, and the gfx90a
merge's restored guard changes nothing about this A/B. *The prep image and the
merged gfx90a image differ on this point in general; neither arm here was on the
AITER route.*

MoE expert dispatch, INFO level, from the serve logs:

```
bf16 (every phase) : moe | 40 | TritonExperts            | language_model.model.layers.[0-39].mlp.experts.routed_experts
w4a8 (every phase) : moe | 40 | Gfx90aW4A8Int8Experts [w=int4, a=none] | language_model.model.layers.[0-39].mlp.experts.routed_experts
```

(`serve-*.log`, at line 104/103/103/102 for ab-1 and 102/101 for f3-1.) The int4
arm really runs the seam's gfx90a kernel; the BF16 arm runs the Triton experts.

## 6. Memory (valid: load-time facts)

| | BF16 | W4A8-int4 | ratio |
|---|---|---|---|
| checkpoint on disk (`du -sh`) | 106 G | 77 G | 0.73× |
| GPU KV cache, tokens (interactivity phase) | 1,622,770 | 3,661,966 | **2.26×** |
| GPU KV cache, tokens (throughput phase) | 1,642,089 | 3,678,065 | 2.24× |
| KV blocks that fit | 1,530 (16.87 GiB) | 3,412 (37.62 GiB) | 2.23× |
| free device memory after warmup | 20.33 GiB | 41.23 GiB | +20.90 GiB |
| `Maximum concurrency for 1,048,576 tokens per request` | 1.55× | 3.49× | 2.25× |
| peak VRAM per GPU, session max (both arms, cap 0.95) | 61.13 GiB | 61.13 GiB | — |

Sources: the KV cache and "Memory after warmup" lines quoted from each serve log in
`session.log.txt`; peak VRAM from the `rocm-smi` sampler
(`evidence/speed/ab-1/gpu-sample-summary.txt`).

Derived from those lines, the KV cost per token is **10.77 KiB in both arms**
(16.87 GiB / 1,642,089 tokens; 37.78 GiB / 3,678,065 tokens) — identical because
KV is bf16 in both, which is what makes the F3 length choice checkable: a
734,003-token request costs 7.54 GiB, 45 % of the BF16 block pool.

The last table row is the operative one: at a fixed `--gpu-memory-utilization`
the quantised arm does **not** show up as lower VRAM — it converts the 20.9 GiB of
freed weights into 2.26× the KV cache. A memory win appears only if the
utilization cap is lowered on purpose.

## 7. Conditions

`lock_clocks=false`, so clocks were observed, not pinned. A 5 s `rocm-smi`
sampler ran for each session.

| | ab-1 (F1/F2/F3@131k) | f3-1 (F3@734k) |
|---|---|---|
| samples | 311 | 225 |
| sclk at 1700 MHz / at 800 MHz (idle) | 201 / 413 | 239 / 197 |
| sclk between 1550 and 1670 MHz (transient) | 8 | 12 |
| mclk before load | 1600 MHz | 1600 MHz |
| GPU use while busy, mean (GPU0 / GPU1) | 88.0 % / 91.1 % | 95.1 % / 94.8 % |
| HBM temperature, min → max (GPU0 / GPU1) | 58 → 80 °C / 42 → 69 °C | 58 → 83 °C / 42 → 72 °C |

No sample shows sclk below 1550 MHz while a GPU was busy, so no throttling
contaminated the numbers; GPU0 reached 83 °C HBM without dropping its clock. Note
the utilisation change against the invalidated eager runs (55 % / 75 %): CUDA
graphs are doing real work here, which is exactly what the eager figures were
hiding.

## 8. Protocol

Four aiperf invocations per arm, same seed (`--random-seed 1234`), same serve
flags, same sampling, `--use-server-token-count` so ISL/OSL are the **server's**
counts. `--extra-inputs min_tokens:<osl>` pins the generation length so OSL cannot
drift with end-of-sequence.

| form | performance-mode | concurrency | requests | ISL | OSL | warmup | shared prefix |
|---|---|---|---|---|---|---|---|
| F1 single stream | interactivity | 1 | 8 | 1024 | 512 | 2 | 256 |
| F2a concurrent | interactivity | 8 | 32 | 1024 | 256 | 8 | 256 |
| F2b concurrent | interactivity | 32 | 128 | 1024 | 256 | 32 | 256 |
| F3 prefill | throughput | 1 | 3 | 734,003 (70 % of 1,048,576) | 32 | none | none |
| F3 second length | throughput | 1 | 4 | 131,072 | 32 | none | none |

`--endpoint-type completions`, not `chat`: the checkpoint ships no chat template
(`tokenizer_config.json` declares `Qwen4Tokenizer` via `auto_map` and carries no
`chat_template` key).

F3's length history, stated because the first session did not run the operator's
figure: `ab-1` ran F3 at 131,072 tokens on the assumption that 70 % of the
context (734k tokens) would not fit — that estimate came from the *invalidated*
eager run, where 16.34 GiB of KV held only 357,074 tokens (48.5 KB/token). Under
the approved flag set the same 16.87 GiB holds 1,642,089 tokens (10.77 KiB/token,
§6), so 734k costs 7.54 GiB and is comfortably admissible. A second session
(`f3-1`) therefore measured the operator's 70 % figure, and both lengths are
reported above.

## 9. Findings about the numbers

1. **The int4 arm loses single-stream decode by 17 %** (80.39 vs 96.50 tok/s; ITL
   12.10 vs 9.89 ms) and wins only TTFT (−8 %, 176.9 vs 192.8 ms — a shorter
   prefill path, not a decode one).
2. **At c=8 the W4A8 arm has a heavy tail.** Its ITL distribution is bimodal (p50
   24.39 ms, mean 31.80 ms, p99 56.01 ms) while BF16's is tight (p50 24.56, mean
   24.51, p99 25.86). The 0.78× aggregate throughput at c=8 is produced by that
   tail, not by a uniformly slower step: the per-request ITL p50 is at parity, and
   `request_latency` p99 is 14.6 s vs 7.0 s. Recorded as a finding; not re-run
   (session budget exhausted, and F2b with 4× the samples shows parity).
3. **At c=32 the two arms are at parity** (750.82 vs 764.19 tok/s, −1.7 %), with
   TTFT 9 % higher on the int4 arm.
4. **Cold prefill is 12 % slower on the int4 arm at 70 % of context** (6,686 vs
   7,609 tok/s) and 9 % slower at 131k. Prefill on this kernel dequantises the
   expert weights, so it inherits no advantage from the 4× smaller checkpoint.
5. **Prefill throughput falls only 16 % going from 131k to 734k** (9,086 → 7,609
   tok/s on BF16), so attention scaling is mild on this architecture — a 734k
   prefill costs 96 s, not the many minutes a quadratic model would predict.
6. **Decode does not slow down with context**: ITL p50 is 9.89 ms at 1k and
   11.32 ms at 734k (BF16) — the gated-delta-network layers keep the step cost
   nearly flat, and the KV read is not the bottleneck.

## 10. Archived: the `--enforce-eager` runs are INVALID for performance

Kept so the invalidity is on the record and nothing is lost. Operator directive of
2026-12-09: `--enforce-eager` is disallowed for this benchmark (« this is
disallowed, as it annihilates performance on this model »). Every run below served
with it, no CUDA graphs (`Cudagraph is disabled under eager mode`), and must not
be quoted as the speed of either arm.

| form | metric | BF16 | W4A8-int4 |
|---|---|---|---|
| F1 c=1 | out tok/s | 8.84 | 9.31 |
| F1 c=1 | tok/s/user | 8.89 | 9.46 |
| F1 c=1 | ITL, ms | 112.93 | 107.33 |
| F1 c=1 | TTFT, ms | 181.02 | 172.33 |
| F2a c=8 | out tok/s | 57.57 | not run |
| F2b c=32 | out tok/s | 217.59 | not run |
| F3 prefill | prefill tok/s | not run (aiperf CLI trap) | not run |

Evidence: `evidence/speed/bf1-2/`, `evidence/speed/w4a8-1/`. The cost of eager,
measured on the same wheel and the same hardware: **F1 96.50/8.84 = 10.9×**,
F2a 5.2×, F2b 3.5× slower than §1. That is the operator's point, quantified.

## 11. Harness notes (reusable)

- **The stock session template mounts no checkpoint.** A session that loads one
  must be patched between render and apply, or `vllm serve` dies four minutes in
  with `OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name':
  '/srv/models/Qwen4-35B-A3B'` — `transformers` reads the missing local path as a
  Hugging Face repository id (session `qwen4-speed-bf1-1`, one session lost to it).
  `tools/rebase-prep/w4a8-qwen4/submit_speed_session.sh` does render → patch →
  apply explicitly and keeps both manifests.
- **aiperf is not in the image.** Installed in-pod, pinned:
  `uv venv /work/av --python 3.12 --system-site-packages` + `uv pip install
  aiperf==0.14.0` (86 s). `--system-site-packages` is required: the Qwen4 tokenizer
  needs `trust_remote_code`, whose module imports `xgrammar`, which the image
  already provides.
- **aiperf 0.14.0 rejects `--warmup-request-count 0` and
  `--shared-system-prompt-length 0`** (`greater than 0` / `greater than or equal to
  1`). A cold prefill form must omit both flags. This is what killed the BF16
  prefill form in the invalidated session (`F3_RC=1`).
- **Two engines per arm need a VRAM gate.** The second start is gated on
  `rocm-smi` showing < 2 GiB used on both cards; observed release time 10 s in
  every transition.
- **A long form needs a fallback.** `make_ab_session.py --forms f3 --f3-isl N
  --f3-fallback-isl M` retries once at the fallback length and keeps that length
  for the second arm, so an over-long prompt cannot leave the A/B asymmetric.
- The recipes were validated against a mock OpenAI-compatible server
  (`mock_chat_server.py`) before any GPU time: it records request bodies, which
  confirmed the shape aiperf sends.

## 12. Log pointers

On `aragorn` under `/srv/gpu-test-sessions/`, copied into this repository (only the
files a number is quoted from):

- `gpu-test-qwen4-speed-ab-1/` → `evidence/speed/ab-1/`:
  `session.log.txt` (identity, top-k route, engram default, per-serve flag/KV/
  engram/dispatch lines, per-form summary), `serve-{bf16,w4a8}-{interactivity,
  throughput}.log` (full serve logs), `aiperf-{bf16,w4a8}-f{1-c1,2-c8,2-c32,
  3-prefill}.log.txt` + their `profile_export_aiperf.json`,
  `clocks-{bf16,w4a8}-{before,after,*-loaded}.txt`, `gpu-sample.txt` +
  `gpu-sample-summary.txt`
- `gpu-test-qwen4-speed-f3-1/` → `evidence/speed/f3-1/`: the same set for the
  734k-token prefill (`aiperf-{bf16,w4a8}-f3-isl734003*`)
- `gpu-test-qwen4-speed-{bf1-1,bf1-2,w4a8-1}/` → `evidence/speed/` — the
  invalidated runs, §10
- session specs archived by `gpu-test-session.sh done` in
  `aragorn/gpu-test-sessions/done/`

## 13. Budget

Six sessions were allowed and six were used: `qwen4-speed-bf1-1` (lost to the
missing `/srv/models` mount), `bf1-2` and `w4a8-1` (eager, invalidated by the
operator directive), `bf1-3` (queued, killed before it started, no results), and
the two that produced §1: `ab-1` and `f3-1`.

## Glossary

- **aiperf** — the load generator this project requires for every performance
  number; recipes live in `~/Programing/Pro/aiperf-venv`.
- **AITER** — AMD's inference kernels library; `AITER_ROCM_ARCH=gfx942;gfx950`
  here, which excludes `gfx90a`.
- **BF16** — bfloat16, the unquantised checkpoint (`/srv/models/Qwen4-35B-A3B`).
- **CUDA graph** — a captured, replayable sequence of GPU launches; the whole
  difference between §1 and §10 (`FULL_DECODE_ONLY` captures the decode step).
- **DRA** — Dynamic Resource Allocation, the Kubernetes device-claim API that
  grants a session its GPUs exclusively.
- **Engram / PLE** — Qwen4's per-layer embedding tables, CPU-offloaded
  (`cpu_offload=True`) in both arms; "ngram" in the operator's wording.
- **GDN** — gated delta network, the linear-attention layer type that keeps this
  model's decode step cost nearly context-independent.
- **ITL** — inter-token latency: time between two streamed output tokens.
- **ISL / OSL** — input / output sequence length, in tokens, from the server's
  usage block.
- **KV cache** — key/value (and, for the GDN layers, recurrent-state) cache sized
  by vLLM after warmup; "extensible" here means virtual capacity with blocks
  committed on demand.
- **MoE** — mixture of experts; this model activates 8 of 256 experts per token.
- **sclk / mclk** — shader (core) and memory clock.
- **TP=2** — tensor parallelism over two GPUs.
- **TTFT** — time to first token.
- **W4A8-int4** — int4 group-128 weights with dynamic per-token int8 activations,
  served by the seam's gfx90a HIP MoE kernel.
