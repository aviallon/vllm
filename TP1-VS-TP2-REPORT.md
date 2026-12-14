# Qwen4-35B-A3B W4A8 on ONE MI210 vs BF16 on TWO: the TP=1 question

- **Date**: 2026-12-09/10 (Europe/Paris). Session `gpu-test-qwen4-tp1-ab-1`,
  `2026-12-09T23:18:06Z` → `23:43Z` (25 min, one session, both arms).
- **Branch**: `qwen4-tp1-bench` @ `9a6ffb579b`
- **Image** (both arms, unchanged, same digest as the earlier A/B):
  `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121@sha256:649411d4e0de241baa44275be6bcfaa536d1d668ef5a33bb1730839918f9f9bf`,
  wheel `vllm 0.31.1rc0+05ebd35c43`, `SEAM_OP_REGISTERED: _rocm_C.moe_w4a8_moe_gfx90a`
- **Hardware**: 2× AMD Instinct MI210 `gfx90a:sramecc+:xnack-`, 63.98 GiB each,
  exclusive DRA claim on BDFs `0000:43:00.0` and `0000:63:00.0`
- **Measured surface**: `http://127.0.0.1:8123` **inside the session pod**
  (aiperf and the server in the same pod). Not the public API, not the ingress
  path, no gateway, no TLS, no network hop in any number below.
- **Question asked** (operator, 2026-12-09 23:03 UTC): the W4A8 checkpoint also
  runs on one GPU, so measure W4A8 TP=1 against BF16 TP=2 — half the hardware
  for a service that must stay at or above BF16 TP=2.

## 1. Verdict

**The W4A8 checkpoint FITS on one MI210, but the engine REFUSES TO START at
TP=1 under the approved flag set — so there is no TP=1 throughput to report.**

The refusal is not an OOM and not a weight-size problem. It is a KV-budget
shortfall of **0.29 GiB (1.39 %)** against the checkpoint's own context window:

```
serve-w4a8-interactivity.log:88   Model loading took 37.53 GiB memory and 42.431768 seconds
serve-w4a8-interactivity.log:109  Available KV cache memory: 20.64 GiB
serve-w4a8-interactivity.log:12   Using max model len 1048576
serve-w4a8-interactivity.log:163  ValueError: To serve at least one request with the
    model's max seq len (1048576), (20.91 GiB KV cache is needed, which is larger than
    the available KV cache memory (20.62 GiB). Based on the available memory, the
    estimated maximum model length is 1033600. The KV cache gets what is left after the
    model and its activations within `gpu_memory_utilization`=0.95; increase it (with
    the extensible KV cache it defaults to 1.0) or decrease `max_model_len` or
    `max_num_seqs`. Decreasing `max_model_len` also reduces what is needed.
```

- weights: **37.53 GiB of the card's 63.98 GiB (58.7 %)**, loaded in 42.4 s;
- KV pool left within `--gpu-memory-utilization 0.95`: **20.62–20.64 GiB**;
- KV needed for the checkpoint's `max_position_embeddings` = 1,048,576:
  **20.91 GiB**;
- the engine's own estimate of what fits: **1,033,600 tokens** — 14,976 tokens
  short of the checkpoint's declared window.

The failure is deterministic: the arm was attempted **twice** (interactivity and
throughput serves) and both runs loaded the model and then died at KV sizing with
the same error (`session.log:194` and `:285`, `SERVE_DIED_EARLY` both times).

The two mechanisms the engine itself names to make it fit — a higher
`gpu_memory_utilization`, or `max_model_len ≤ 1,033,600` — are **outside the
operator-approved flag set** (`--max-model-len` auto, `--gpu-memory-utilization
0.95`). Neither was applied: that would be bricolage, and it would also produce
a config that is no longer comparable to the BF16 arm. §7 lists them as facts.

## 2. What the numbers say about the economic question

There is no TP=1 column to normalise. What the session does establish, with
measured bytes:

| | BF16 TP=2 (measured today) | W4A8 TP=1 (measured today) |
|---|---|---|
| weights per rank | **40.17 GiB** × 2 cards | **37.53 GiB** on 1 card |
| KV pool per rank | 16.67–16.87 GiB (1,622,770–1,642,089 tokens) | 20.62 GiB (max 1,033,600 tokens) |
| KV pool total (both cards) | 33.34 GiB | 20.62 GiB |
| serves? | yes, all four forms | **no** (starts, then refuses) |

Two facts follow, and they are the answer to "one card instead of two":

1. **Quantising the routed experts saves only 2.64 GiB per card.** 40.17 GiB
   (BF16, one rank of two) → 37.53 GiB (W4A8, the whole model on one rank): the
   MoE experts shrink 4×, but every non-expert weight (the 27-layer visual tower,
   the `ple` ngram embedding, the shared expert and the hyper-connections, all
   bf16) is **replicated whole** on the single rank — TP=1 splits nothing. That
   is why the int4 checkpoint, which is 77 GB on disk against 106 GB, buys almost
   no room on the card.
2. **The KV pool halves with the card count**, because KV is sharded across
   tensor-parallel ranks. Total KV costs ≈ 21.5 KiB/token at TP=2 (33.34 GiB /
   1,622,770 tokens) and ≈ 20.9 KiB/token at TP=1 (20.62 GiB / 1,033,600) — the
   per-token cost is the same, the *pool* is what halves. One card therefore
   serves at most 1.03 M tokens of context where two cards serve 1.62 M, and the
   checkpoint's 1.048 M window lands just outside the single card.

So: **an int4 MoE checkpoint on one MI210 does not buy context over the bf16
model on two.** It nearly holds the model's own declared window and misses it by
1.4 %.

## 3. Reference numbers: BF16 TP=2, measured fresh in the same session

The reference was re-measured rather than copied, so both arms share one machine
state, one day and one protocol. Same approved flag set, `tensor-parallel-size 2`,
`-cc.cudagraph_mode=FULL_DECODE_ONLY`, `--async-scheduling`, `--enable-prefix-caching`,
`--gpu-memory-utilization 0.95`, `--max-num-batched-tokens 4096`,
`--optimization-level 3`, `--max-cudagraph-capture-size 256`,
`-cc.pass_config.fuse_norm_quant=True`, `--max-model-len` auto (1,048,576).

| form | out tok/s | tok/s/user (p50) | ITL ms (p50) | TTFT ms | error rate |
|---|---|---|---|---|---|
| **F1** single stream (c=1, isl 1024, osl 512) | **82.77** | 101.01 | **9.90** | 189.08 | 0.00 % |
| **F2a** concurrent (c=8, isl 1024, osl 256) | **286.86** | 39.66 | **25.21** | 757.55 | 0.00 % |
| **F2b** concurrent (c=32, isl 1024, osl 256) | **763.93** | 26.28 | **38.06** | 1,124.65 | 0.00 % |
| **F3** prefill (c=1, isl 734,003 = 70 % of context, osl 32, cold) | **7,601.62** prefill tok/s | 88.00 (decode) | **11.36** | 96,600.05 | 0.00 % |

`out tok/s` is aiperf's `output_token_throughput` (run aggregate); F3's headline is
`prefill_throughput_per_user` = ISL/TTFT, the same convention as `SPEED-REPORT.md`.
Every form completed at the exact requested lengths (ISL 1024.00 / 1024.00 /
1024.00 / 734,003.00, OSL 512.00 / 256.00 / 256.00 / 32.00) with
`Request Error Rate 0.00 %`.

### 3.1 Reproduction against the earlier same-day A/B

`SPEED-REPORT.md` measured BF16 TP=2 on this same image on 2026-12-09
(15:41–17:37 UTC). The fresh run reproduces it:

| form | today | `speed/ab-1`, `speed/f3-1` | ratio |
|---|---|---|---|
| F2b out tok/s | 763.93 | 764.19 | 1.000× |
| F2b ITL p50 | 38.06 ms | 37.88 ms | 1.005× |
| F3 prefill tok/s | 7,601.62 | 7,609.2 | 0.999× |
| F3 TTFT | 96,600 ms | 96,497.5 ms | 1.001× |
| F2a out tok/s | 286.86 | 299.98 | 0.956× |
| F1 tok/s/user p50 | 101.01 | 101.11 | 0.999× |
| F1 out tok/s | 82.77 | 96.50 | 0.858× |

Five of seven figures agree to within 0.5 %; F2a is 4.4 % apart and F1's run
aggregate 14 %. The F1 gap is a tail on an 8-request form, not a machine
difference: the per-user decode rate is the same in both runs (p50 101.01 today vs 101.11 in `ab-1`,
`output_token_throughput_per_user`), but one request in today's run took 12.74 s
instead of ~5.2 s (`Effective Latency (CO-aware)`: p50 5,247 ms, max 12,736 ms),
which drags `output_token_throughput` to 82.77 while
`Active Decode Throughput Per User` stays at p50 101.31 / p90 102.14. ITL p50 is
9.90 ms today vs 9.89 ms in `ab-1`. Read F1 as "≈101 tok/s/user, run aggregate
83–97 depending on the tail".

## 4. Per-card normalisation

tok/s per card is the economic figure: two cards for BF16 TP=2, one card for
W4A8 TP=1. The W4A8 TP=2 column is from `SPEED-REPORT.md` §1 (same image, same
day, same protocol) and is included only because it is the only W4A8 throughput
that exists.

| form | BF16 TP=2 (today) | per card | W4A8 TP=2 (`ab-1`) | per card | W4A8 TP=1 |
|---|---|---|---|---|---|
| F1 c=1 | 82.77 tok/s | **41.4** | 80.39 | 40.2 | **does not serve** |
| F2a c=8 | 286.86 tok/s | **143.4** | 234.91 | 117.5 | **does not serve** |
| F2b c=32 | 763.93 tok/s | **382.0** | 750.82 | 375.4 | **does not serve** |
| F3 prefill 734k | 7,601.62 tok/s | **3,800.8** | 6,686.0 | 3,343.0 | **does not serve** |
| tok/s/user F1 (p50) | 101.01 | — | 82.63 | — | **does not serve** |

The comparison the operator asked for is therefore empty on the W4A8 side: the
one-card configuration does not exist under the approved flags, and the two-card
W4A8 configuration is at or below BF16 per card in every form; its single-stream
per-user rate is the worst of the two (82.63 vs 101.01 tok/s/user, p50, −18 %).

## 5. Conditions

`lock_clocks=false` in the session spec, so clocks were **observed, not pinned**:
the `rocm-smi` caveat from the earlier A/B carries over unchanged. A 5 s sampler
ran for the whole session (`gpu-sample.txt`, 284 samples, 1,136 GPU-samples).

| | value |
|---|---|
| sclk samples per GPU | 800 MHz: 353, 1700 MHz: 205, one sample each at 1300/1315/1550/1560/1565/1585/1590/1605/1645/1670 |
| max VRAM used, per GPU | 60.92 GiB (cap 0.95 × 63.98 = 60.78 GiB; the excess is non-torch allocation) |
| GPU use %, mean over busy samples | GPU0 92.3 %, GPU1 89.4 % |
| HBM temperature, min → max | GPU0 57 → 82 °C, GPU1 42 → 74 °C |

No sample shows a busy GPU below 1550 MHz except the ten single-sample transition
points, so no throttling contaminates the BF16 numbers. The W4A8 TP=1 attempts
never reached a busy state at all (`GPU use 0`, `VRAM 10,981,376 B` at the end of
each failed serve), which is itself the shape of a startup refusal.

## 6. Protocol (unchanged from the approved one)

Same aiperf 0.14.0 (`uv venv --system-site-packages` in-pod), same seed
(`--random-seed 1234`), same `--endpoint-type completions` (the checkpoint ships
no chat template), `--tokenizer-trust-remote-code`, `--use-server-token-count`,
`--extra-inputs min_tokens:<osl>`.

| form | performance-mode | concurrency | requests | ISL | OSL | warmup | shared prefix |
|---|---|---|---|---|---|---|---|
| F1 | interactivity | 1 | 8 | 1024 | 512 | 2 | 256 |
| F2a | interactivity | 8 | 32 | 1024 | 256 | 8 | 256 |
| F2b | interactivity | 32 | 128 | 1024 | 256 | 32 | 256 |
| F3 | throughput | 1 | 3 | 734,003 | 32 | none | none |

Identity checks that make the two arms comparable (all in `session.log:1-44`):
`device_count 2`, both cards `gfx90a:sramecc+:xnack-` 64.0 GiB; tokenizer files
**byte-identical across the two checkpoints** (`sha256 905ca410…`, `ce4252e2…`,
`0962a705…`, `fd7aeda4…` for both); `max_position_embeddings` 1048576 for both;
AITER off (`AITER_ROCM_ARCH=gfx942;gfx950`, `is_fused_moe_enabled=False`,
`SOFTMAX_TOPK_ROUTE=…fused_topk_router vllm_topk_softmax`); `EngramConfig.cpu_offload
= True, disk_offload = False` (the engram offload is active in both arms and was
not touched).

## 7. What would make TP=1 serve (facts, not applied)

The engine's own error message names both levers, and both are excluded by the
approved flag set:

| lever | exact value needed | why not applied |
|---|---|---|
| `--max-model-len` | ≤ 1,033,600 (engine estimate; 14,976 tokens under the checkpoint's 1,048,576) | `--max-model-len` is auto by operator decision; capping it is bricolage and breaks comparability with the BF16 arm |
| `--gpu-memory-utilization` | > 0.95 (the message notes the extensible KV cache defaults to 1.0) | the approved value is 0.95 |

Nothing else was tried: no extra offload, no reduced `--max-num-seqs`, no
`kv-cache-dtype`, no second checkpoint. The arm failed exactly as the approved
configuration demands it fail.

## 8. Budget and cleanup

- **1 session used of 3** (`gpu-test-qwen4-tp1-ab-1`), all four serves attempted
  inside it: BF16 interactivity, BF16 throughput, W4A8 TP=1 interactivity, W4A8
  TP=1 throughput. The remaining budget was not spent because no further run can
  change the verdict without leaving the approved flag set.
- Cleanup: the Job left the namespace on its own once it finished (its
  `session.log` closes with `rc=0` and the summary block, so nothing was lost);
  its `ResourceClaimTemplate` was removed afterwards with the harness
  (`gpu-test-session.sh done qwen4-tp1-ab-1`). `kubectl -n microbench get
  jobs,resourceclaimtemplates` now shows no `gpu-test-qwen4-tp1-*`, and the
  results were copied off the node to `evidence/tp1/` first.

## 9. Log pointers

All under `tools/rebase-prep/w4a8-qwen4/evidence/tp1/` (node origin:
`aragorn:/srv/gpu-test-sessions/gpu-test-qwen4-tp1-ab-1/`):

- `session.log` — identity, top-k route, engram default, per-serve flag/KV/engram
  lines, per-form summary; `:194` and `:285` are the two `ARM_SERVE_FAILED` records
- `serve-w4a8-interactivity.log` — the failure, in full: `:12` max model len,
  `:88` weights, `:109` available KV, `:163` the `ValueError`
- `serve-w4a8-throughput.log` — the second, identical attempt (`:88`, `:109`)
- `serve-bf16-interactivity.log`, `serve-bf16-throughput.log` — the reference
  serves (`:103-104` weights per rank, `:145` available KV, `:171-173` KV pool)
- `aiperf-bf16-{f1-c1,f2-c8,f2-c32,f3-isl734003}/profile_export_aiperf.json` —
  every number in §3/§4; `extract.py` reproduces the table from them
- `gpu-sample.txt` + `gpu-sample-summary.txt` (`summarize_clocks.py` generates it)
- `clocks-bf16-{before,after,interactivity-loaded,throughput-loaded}.txt`,
  `clocks-w4a8-{before,after}.txt`
- `rendered-qwen4-tp1-ab-1.yaml`, `patched-qwen4-tp1-ab-1.yaml`,
  `gpu-test-sessions/qwen4-tp1-ab-1.toml` — the session spec as applied

## Glossary

- **aiperf** — the load generator this project requires for every performance
  number.
- **BF16** — the unquantised checkpoint `/srv/models/Qwen4-35B-A3B` (106 GB on disk).
- **DRA** — Kubernetes Dynamic Resource Allocation; the session's GPUs are granted
  by a `ResourceClaimTemplate` restricted to one NUMA node.
- **gfx90a** — the AMD CDNA2 ISA of the Instinct MI210.
- **Gfx90aW4A8Int8Experts** — the fork's gfx90a HIP MoE kernel (int4 weights,
  activations quantised per token inside the kernel).
- **ITL** — inter-token latency.
- **KV cache** — the attention key/value (and mamba/GDN state) pool sized from the
  memory left after weights and activations.
- **MoE** — mixture of experts; only the routed experts are quantised here.
- **sclk / mclk** — shader (compute) and memory clock.
- **TP** — tensor parallel; TP=2 splits the model across two cards.
- **TTFT** — time to first token.
- **W4A8** — 4-bit weights, 8-bit activations; checkpoint
  `/srv/models/Qwen4-35B-A3B-W4A8` (76.05 GiB on disk, 33 shards).
