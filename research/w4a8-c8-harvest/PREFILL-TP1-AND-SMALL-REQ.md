# Prefill at TP=1, small requests with and without the Rust frontend, and what chunk bundling buys

Measured 2026-12-13 on `aragorn`, 8×MI210 `gfx90a`, Kueue queue `gpu-test`, every
session pinned to `numaNode == 1` with the clock lock, the production service
untouched beside every measurement. Every number is read from the pod's own
`aiperf` 0.14.0 export (`profile_export_aiperf.json` and the per-request
records), never from a parsed log line. `--enforce-eager` nowhere.

The image is the one production serves: `v0.31.1rc0-75ab820b7c-justai149`
(`sha256:003c3e1a…c4e8`), the same digest the three-image benchmark measured, so
what follows are differences between *shapes*, not between releases.

## 0. What the four measurements say

1. **Prefill does not lose to tensor parallelism, it gains from it.** One card
   prefills a 16 384-token prompt at **6 881 tok/s**; two cards at **9 960** —
   TP=1 is 69 % of TP=2, so the second card buys **+45 %**. With bf16 at TP=2
   measured at 10 894 tok/s the day before, the **−8.1 % is quantisation, not
   TP**. The cost of TP=1 is on decode instead: ITL after a 16 K prompt is
   **14.48 ms** against **10.17 ms** (+42 %).
2. **TP=1 does not fit production's memory *configuration*** — not the weights
   (38.46 GiB, they fit) but the KV cache for the model's declared
   1 048 576-token length (20.91 GiB needed, 17.53 available). The TP=1 number
   above is therefore measured with `--max-model-len 524288`, the only flag
   added; §1.1 says why that cannot affect a 16 384-token prompt.
3. **The Rust frontend cannot serve this image at all**, and the reason is in our
   own tree: the engine's output message gained two fields in the middle of a
   positional schema that the Rust decoder does not have, so **every** engine
   output fails to decode and the serve dies on the first request — after its own
   startup check had answered `{"supported":true}`. The Python frontend is the
   only reference that can be measured, and §2.3 names the two-line fix shape.
4. **Bundling 2 or 3 tokens per SSE chunk buys no throughput here.** Chunks
   −49 %/−66 %, bytes −48 %/−65 %, and the client's granularity coarser by
   exactly 2×/3× (ICL p50 10.1 → 20.3 → 30.5 ms at c=1, 27.1 → 54.2 → 81.3 ms at
   c=16), while aggregate throughput moves by **−1.1 % to +0.5 %** — inside the
   run-to-run resolution. The per-chunk cost the operator suspected is not on
   the critical path at 1/8/16 streams and 2 048-token prefills. UTF-8 is clean
   at all three intervals (§3.2).

## 1. Prefill: TP=1 against TP=2

### 1.1 TP=1 does not start on production's memory budget — the digit

The first TP=1 serve refused to come up on the production flag set, and it
refused **after** loading the model, in KV planning, not in the weights:

```
Model loading took 38.46 GiB memory and 56.28 seconds
Available KV cache memory: 17.57 GiB
ValueError: To serve at least one request with the model's max seq len (1048576),
(20.91 GiB KV cache is needed, which is larger than the available KV cache
memory (17.53 GiB). Based on the available memory, the estimated maximum model
length is 876928.
```

So one card holds the whole model (38.46 GiB of the 60.8 GiB that
`--gpu-memory-utilization 0.95` allows) but not the KV cache of **one request at
the model's declared 1 048 576-token length**: 20.91 GiB wanted, 17.53 left. At
TP=2 each rank holds half of that (10.45 GiB against 39.15 GiB available), which
is why production never sees it. Full log:
`evidence-pf-small/ps-pf-tp1-failed/serve-w4a8-prefill-python.log`.

**The TP=1 measurement below is therefore not at production configuration.** It
adds `--max-model-len 524288`, which halves the KV requirement to 10.45 GiB so
the serve comes up. That flag is a *cap*, and every prompt this campaign sends is
16 384 tokens (16 406 with the chat template), so the cap cannot change what is
measured: it only decides whether the engine starts. Everything else is
production's flag set verbatim, including the tool-parser pair.

### 1.2 The numbers

One cold 16 384-token prompt per request, three requests per pass, two passes
with a different `--random-seed` so no prompt of pass 2 is a prefix-cache hit of
pass 1. `prompt_tokens/TTFT` is the 16 406 server-side tokens over the p50 TTFT.

| arm | TP | `--max-model-len` | prompt tok/s | spread | TTFT p50 | ITL p50 / p99 | pass wall | coherence n=1 / 8 / 16 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `w4a8` | **1** | 524 288 | **6 881** | 16 | 2 384 ms | 14.48 / 14.49 ms | 10.6 s | 2/2 · 14/16 · 29/32 |
| `w4a8` | **2** | (prod default) | **9 960** | 25 | 1 647 ms | 10.17 / 10.21 ms | 7.8 s | 2/2 · 14/16 · 31/32 |
| `bf16` *(for reference)* | 2 | (prod default) | 10 894 | 6 | 1 506 ms | 11.56 / 11.60 ms | — | 2/2 · 16/16 · 32/32 |

The bf16 row is the three-image benchmark's `bf16-upstream` arm, same node, same
flag set, taken the day before (`BENCH-THREE-IMAGES.md` §1); it is the only row
here that is not from today, and it is the one this campaign is *not*
re-measuring. `spread` is max − min between the two passes.

* **TP=1 is 69.1 % of TP=2, i.e. TP=2 buys 1.45× on two cards.** A prefill
  ideal would be 2×; 1.45× is what survives the tensor-parallel tax
  (all-reduces on 16 384 rows). The point for the operator's question is the
  direction: TP does not cost prefill, it pays.
* **The quantisation gap is the whole of the bf16 difference.** With both W4A8
  numbers measured at TP=2 today (9 960) and yesterday (10 007, −0.35 %), and
  bf16 at TP=2 at 10 894, W4A8 costs **−8.6 %** on prefill at equal parallelism.
  TP=1 (6 881) does not close any of it; there is no TP penalty to recover.
* **Where TP=1 does hurt is decode**: 14.48 ms per token against 10.17 ms
  (+42 %) for the 64 tokens that follow the long prompt, because one card runs
  every expert layer alone.
* Per-request TTFTs show the same cold-code-path signature as the three-image
  campaign: the first request of a first pass pays 3.44 s (TP=2) / 3.72 s
  (TP=1), the rest 1.65 s / 2.38 s, and pass 2 is flat. That is why the metric is
  the p50 — and why the two passes' p50s agree to 16 tok/s.

### 1.3 Occupancy, so the memory finding is auditable

| | TP=1 | TP=2 |
|---|---:|---:|
| weights per card | 38.46 GiB | 20.32 GiB (per rank) |
| KV available at 0.95 | 17.57 GiB | 35.99 GiB |
| KV one max-length request needs | 20.91 GiB | 10.45 GiB |
| `GPU KV cache size` with the flag above | 743 535 tokens (1.42× the cap) | 3 372 186 tokens (3.22× the declared 1 M) |

## 2. Very small requests, with and without the Rust frontend

### 2.1 The mechanism, read from the tree and then proved in the pod

It is **an environment variable plus a binary next to the package**, not a CLI
flag:

* `vllm/envs.py:210` — `VLLM_USE_RUST_FRONTEND`, default `False`;
  `vllm/envs.py:645-677` — `_resolve_rust_cli_path()` returns
  `<package dir>/vllm-rs` when the variable is on and **raises**
  `FileNotFoundError(… "the vllm-rs binary was not found at")` when it is not
  there; `VLLM_RUST_FRONTEND_PATH` can point elsewhere.
* `vllm/entrypoints/cli/serve.py:283-296, 362` — with the variable on, `vllm
  serve` takes the `run_multi_api_server` path and hands the HTTP socket and the
  engine ZMQ sockets to `RustFrontendProcessManager` (`vllm/v1/utils.py:344`),
  which execs `vllm-rs frontend …` and passes every non-default Python argument
  through `--args-json`.
* The Rust side is in the tree: `rust/` is a workspace whose `vllm-cmd` crate
  declares `[[bin]] name = "vllm-rs"`.

**The delivered image carries no binary.** The campaign's Dockerfile says so in
its own comment ("Rust frontend NOT built: no cargo in the nightly;
setuptools-rust optional=True when VLLM_REQUIRE_RUST_FRONTEND is unset"), and the
pod confirms it (`rust_binary ABSENT …/vllm/vllm-rs`). The arm therefore needed
an image differing by exactly one file, built here:
`tools/w4a8-prefill-small/Dockerfile.rust-frontend` on top of the production
digest, with `vllm-rs` compiled from the tree's `rust/` **in an Ubuntu 22.04
container** — the image is glibc 2.35 and a binary built on this NixOS host needs
2.43 and refuses to start. Pushed as
`…-justai149-rust@sha256:d73c155b7c18…`, with three gates: the binary runs inside
the image (`vllm-rs 0.31.1rc0+6842863e69`), its sha256 is the built one, and
`envs.py` resolves it (`rust_frontend_path …/vllm/vllm-rs`).

### 2.2 The Python frontend, measured (the only arm that can serve)

`--max-num-batched-tokens 2048`, a 2 048-token synthetic prompt (2 070
server-side), 256 **forced** output tokens (`min_tokens:256`), two passes per
cell, one distinct `--random-seed` per (cell, pass) so no pass is a prefix-cache
hit of another.

| concurrency | tok/s/user | agg tok/s | ITL p50 / p99 | TTFT p50 | e2e tok/s/user | request latency |
|---:|---:|---:|---|---:|---:|---:|
| 1 | **97.91** ±0.9 | 87.9 ±1.3 | 10.16 / 10.56 ms | 331 ms | 88.04 | 2.91 s |
| 8 | **42.52** ±0.1 | 297.7 ±0.8 | 25.16 / 26.92 ms | 654 ms | 38.27 | 6.85 s |
| 16 | **26.71** ±0.05 | 373.6 ±2.2 | 41.92 / 43.73 ms | 649 ms | 24.56 | 10.89 s |

Every pass decoded exactly 256 tokens and error rate is 0 in all 18 passes.
Coherence on the same serves: 2/2 at n=1, **14/16 at n=8**, 31/32 at n=16 — the
same single-miss product (`19*21 → 409`) the deployed image shows, i.e. the
quantisation-level numeric difference, not the n=6..8 collapse the first
production image had.

Note what "small requests" cost: at c=1 the engine decodes at 98 tok/s/user but
the *aggregate* is 88; the aggregate crosses 1 per-user throughput only at c=8
(298 tok/s for 8 users at 43 each), and at c=16 the per-user rate has fallen to
27 tok/s because 16 streams of 2 048-token prefills plus 256-token decodes
contend for the same 2 cards.

### 2.3 The Rust arm: the frontend declares it can serve, and then cannot decode

This is a **finding, not a measurement failure to explain away**.

1. The image's frontend, given the exact `--args-json` the Python supervisor
   builds for production's flag set (2 572 bytes, derived through
   `jsonify_non_default_args` in `payload/rust_preflight.py`), answers its own
   startup check:

   ```
   ARGS_JSON_LEN=2572
   RUST_DRYRUN_RC=0
   … argument 'enable_auto_tool_choice' currently has no effect in Rust frontend, ignoring
   … using tool parser parser_name="qwen4"
   … loaded chat backend with Hugging Face model files model_type="qwen4_moe" renderer="qwen4"
   {"supported":true}
   ```

2. The serve comes up, `/health` answers, and the process table proves who serves
   HTTP:

   ```
   /usr/local/lib/python3.12/dist-packages/vllm/vllm-rs frontend --listen-fd 3 \
     --input-listener-fd 4 --output-listener-fd 5 --engine-start-index 0 …
   ```

3. The **first chat request kills it**:

   ```
   (RustFrontend) WARNING [transport.rs:772] failed to decode output message
     frame_len=884 error=messagepack decode failed for
     vllm_engine_core_client::protocol::output::WireEngineCoreOutputs:
     invalid type: unit value, expected u32
   (RustFrontend) ERROR [cmd/src/main.rs:160] process failed with error:
     LLM became permanently unhealthy
   RuntimeError: Process RustFrontend (PID: 1265) died with exit code 1
   ```

   All 18 passes then fail; the session's own log and the first failing frame are
   in `evidence-pf-small/ps-small-rs2/`. The probe `/metrics` and `/health`
   never flapped — the engine link died, not the HTTP surface.

4. **Root cause, in our own tree.** `vllm/v1/engine/__init__.py:375` declares
   `EngineCoreOutputs` as a msgspec `array_like` struct, and `EngineCoreOutput`
   inside it is positional too: 22 fields, with `prefill_stats` at index 10 and
   then `num_computed_tokens` (11) and `num_cached_tokens` (12) — added by
   `102350d21b feat: prompt_progress streaming reporting (upstream PR #40371)`,
   which is an ancestor of the image's base commit. The Rust decoder
   (`rust/src/engine-core-client/src/protocol/output.rs:277`,
   `struct EngineCoreOutput`) has **21** fields in the older order: `prefill_stats`
   at 10, then `routed_experts` at 11 and `num_nans_in_logits: u32` at 12. So the
   `nil` the engine sends for `num_cached_tokens` lands on a `u32` — exactly the
   error above — and every field after it is misaligned. The Rust file's last
   change is `1dcf4c1ec4 "[Perf] Batch per-output sample logprobs …"`, older than
   the prompt-progress commit: the append-only schema contract its own comment
   promises ("Match msgspec's append-only schema evolution") was broken by an
   *insertion in the middle*, not by an append.

   The fix shape is two fields added at positions 11 and 12 on the Rust side
   (`num_computed_tokens: Option<u32>`, `num_cached_tokens: Option<u32>` — the
   Rust frontend already reads the same two numbers through `PrefillStats`,
   `rust/src/engine-core-client/src/protocol/stats.rs:32,35`). It was **not**
   applied here: it is a Rust protocol change, it needs its own review, and
   patching it inside this measurement would have measured a tree nobody
   delivers. Until it is fixed, `VLLM_USE_RUST_FRONTEND=1` on this image is a
   serve that dies on first contact.

## 3. Tokens per SSE chunk

### 3.1 The mechanism

`--stream-interval N` (`vllm/config/scheduler.py:327`, wired at
`vllm/engine/arg_utils.py:1880`) sets the engine-wide interval, default 1; a
request may **raise** it with the `stream_interval` field of the
chat/completions body (`vllm/entrypoints/openai/chat_completion/protocol.py:587`),
clamped up to the engine value. The batching happens in the engine's output
processor (`vllm/v1/engine/output_processor.py:408`): a DELTA output is emitted
when the request finishes, when nothing has been sent yet, or when
`num_output_tokens − sent_offset ≥ stream_interval`. The Rust frontend
implements the same rule (`rust/src/llm/src/lib.rs:316-321`,
`interval.max(self.stream_interval)`) and accepts the field on its request DTO
(`rust/src/server/src/routes/openai/chat_completions/types.rs:282`) — so the
mechanism exists on both sides, and only the Python side could be measured (§2.3).

### 3.2 The numbers, and the trade-off

Same serve as §2.2, same prompts; `--extra-inputs stream_interval:N` per cell.
`chunks/req` and `KB/req` are aiperf's own `http_req_chunks_received` and
`http_req_data_received`; ICL is its `inter_chunk_latency` (gaps between content
chunks, pooled over all requests); e2e is `e2e_output_token_throughput`, which
includes TTFT and is therefore the client's real end-to-end rate.

| c | tokens/chunk | chunks/req | KB/req | ICL p50 | ICL p99 | ttft p50 | e2e tok/s/user | agg tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 258.9 | 67.87 | 10.12 | 15.6 | 331 | 88.04 | 87.9 |
| 1 | 2 | 131.9 (−49 %) | 35.05 (−48 %) | **20.30** | 24.7 | 340 | 87.93 (−0.1 %) | 87.7 |
| 1 | 3 | 86.9 (−66 %) | 23.46 (−65 %) | **30.46** | 35.1 | 333 | 87.92 (−0.1 %) | 87.8 |
| 8 | 1 | 258.6 | 67.85 | 18.31 | 168.1 | 654 | 38.27 | 297.7 |
| 8 | 2 | 131.8 (−49 %) | 35.02 (−48 %) | **36.64** | 334.3 | 655 | 38.23 (−0.1 %) | 297.3 (−0.1 %) |
| 8 | 3 | 88.5 (−66 %) | 23.88 (−65 %) | **54.97** | 524.5 | 650 | 38.02 (−0.7 %) | 295.4 (−0.8 %) |
| 16 | 1 | 258.6 | 67.88 | 27.08 | 168.0 | 649 | 24.56 | 373.6 |
| 16 | 2 | 130.7 (−49 %) | 34.75 (−49 %) | **54.19** | 350.3 | 660 | 24.28 (−1.1 %) | 370.3 (−0.9 %) |
| 16 | 3 | 88.3 (−66 %) | 23.84 (−65 %) | **81.32** | 511.1 | 656 | 24.42 (−0.6 %) | 372.3 (−0.4 %) |

`±` within a cell is the spread between its two passes: chunks ±0.1…3.2,
ICL p50 ±0.01…0.12 ms, e2e ±0.03…1.35 — the measurements repeat far tighter than
the effects below.

Reading it:

* **The wire cost is real and large**: two thirds fewer frames and bytes at 3
  tokens per chunk, at all three concurrencies.
* **The throughput gain is not there.** Aggregate throughput moves −0.8 % … +0.2 %
  and the client's end-to-end rate −1.1 % … +0.1 %. At c=16 the engine was
  serving ~374 output tok/s at interval 1, i.e. ~374 SSE frames/s; tripling the
  chunk to 3 tokens removes ~250 frames/s and buys nothing measurable. The
  per-chunk cost (JSON serialisation, HTTP write, detokenisation framing) is
  **not on the critical path** at 1/8/16 streams with 2 048-token prefills. It
  may bite at c=64, which this campaign did not measure — that is the honest
  boundary of this claim.
* **What bundling does buy costs perceived granularity, exactly as suspected.**
  At c=1 a client that was handed a token every 10.1 ms now waits **30.5 ms** for
  a 3-token burst: the same text, three times coarser. ICL p50 scales 2.01× and
  3.01× — the mechanism behaves exactly as the parameter says.
* **The tail is the part to watch**: ICL **p99** grows +59 %/+125 % at c=1 but
  **+109 %/+204 %** at c=16, because a bundled chunk arriving late carries three
  tokens' worth of stall. A latency-sensitive consumer sees the worst of it at
  the concurrency where the engine is already queueing.
* **TTFT does not move** (331/340/333, 654/655/650, 649/660/656): the engine
  sends the first chunk immediately whatever the interval, as documented in
  `SamplingParams.stream_interval`.

### 3.3 UTF-8 across a chunk boundary: clean, twice

`payload/utf8probe.py` streams the same French question at intervals 1, 2 and 3
over the real HTTP stream, decodes every `data:` frame on its own, and counts
(a) U+FFFD in the text and (b) frames whose *bytes* end inside a multi-octet
sequence.

| prompt | interval 1 | interval 2 | interval 3 |
|---|---|---|---|
| `default` (the arm's prompt) | 108 frames, 0 U+FFFD, 0 split | 61, 0, 0 | 41, 0, 0 |
| `french` (accent-dense, forced) | 117, 0, 0 | 34, 0, 0 | 45, 0, 0 |

**`UTF8_VERDICT[default]=CLEAN`, `UTF8_VERDICT[french]=CLEAN`.** The accent-dense
answer really did carry the characters — « …le décodeur côté client ne trouve
plus de suite valide et remplace donc le glyphe manquant par le caractère de
substitution « U+FFFD »… » — and no frame cut one. `tokenizers`' `DecodeStream`
(vllm's `FastIncrementalDetokenizer`) buffers incomplete sequences, so bundling
cannot reintroduce the defect: **no blocker here.**

One honest caveat on the probe's *equality* line: the three runs' texts are not
identical (`text_identical_to_interval_1=False`), and that is not evidence about
chunking — greedy decoding is not bit-reproducible on this stack across runs at
different cache occupancy (521 vs 523 characters in the first arm). The blocker
test is the U+FFFD and split-frame count, and both are zero.

## 4. Method, and the three things the instrument caught

### 4.1 Sessions

| session | shape | serve | passes | note |
|---|---|---|---|---|
| `ps-pf-tp1-failed` | TP=1, prod flags | **refused** | 0 | the KV-budget finding of §1.1 |
| `ps-pf-tp1b` | TP=1, `--max-model-len 524288` | prod, TP=1 | 2 | 1 GPU, co-tenant on the hive (§4.3) |
| `ps-pf-tp2` | TP=2, prod flags | prod, TP=2 | 2 | today's control |
| `ps-small-py` | python frontend, 9 cells | prod, TP=2, bnb 2048 | 18 | kept as the cross-check; §4.2 |
| `ps-small-rs2` | rust frontend, 9 cells | prod, TP=2, bnb 2048 | 18 | **died on first request**, §2.3 |
| `ps-small-py2` | python frontend, 9 cells | prod, TP=2, bnb 2048 | 18 | the table of §2.2 and §3 |

Kueue `gpu-test`, `numaNode == 1`, 2 GPU (1 for `ps-pf-tp1b`), 10 CPU, 96 Gi,
clock lock acked in every session that served. `--tensor-parallel-size`,
`--max-num-batched-tokens` and (TP=1 only) `--max-model-len` are the only serve
flags that differ from production's verbatim set; every session printed
`SERVE_HEALTH_OK=1` and `SERVE_FLAGSET=prod`.

### 4.2 A measurement flaw of mine, found and fixed rather than reported

`ps-small-py` used the same two `--random-seed` values for all nine cells, so
from the second cell on the prompts were prefix-cache hits of an earlier cell —
visible as a TTFT of 180 ms where the cold prompt cost 336 ms. Two consequences:
the TTFT column was not comparable across cells, and the *interval* comparison
inherited a fake throughput gain (interval 2 looked **+15.8 % tok/s/user and
+36 % aggregate** at c=16) purely because the later cells started faster.
`ps-small-py2` re-runs the same grid with **one distinct seed per (cell, pass)** —
the numbers in §2.2 and §3 are its, and the chunking verdict above is the
opposite of the flawed session's. The leftovers of the flawed run are kept in
`evidence-pf-small/ps-small-py/` on purpose: they are what the artefact looked
like, and the two sessions' interval-1 cells agree to 0.6 % (c=8) and 6.9 %
(c=16), which is the resolution this table is entitled to.

### 4.3 Co-tenancy: the NUMA pin does not isolate you from other workers

Every session here is pinned `numaNode == 1`, which keeps it off the NUMA hive
production sits on — and that is **all** it does. With four sessions from
different workers competing for one StrictFIFO queue, a pin buys nothing against
*them*: `ps-pf-tp1b` ran on card `e3` while `mtp-grid-2` held `a3`+`c3` on the
same hive, and `ps-small-py2` ran beside `mtp-cond-1` on the same hive again. The
only real exclusion is **one job per NUMA at a time**; three workers with the
same preference plus a queue that serialises on quota means co-tenancy is the
normal case, not the exception.

What it cost, measured rather than assumed: today's `ps-pf-tp2` prefill pair ran
beside another job and landed at 9 960 tok/s against 10 007 the day before in a
clean window — **−0.35 %**, inside the ±25 tok/s spread of its own two passes.
So the prefill numbers of §1 are reported with that bound; nothing in the
TP=1-vs-TP=2 conclusion (a 45 % difference) is sensitive to a 0.35 % effect.

### 4.4 Instrument notes

* aiperf 0.14.0 in-pod, `--export-level records`, `--use-server-token-count`,
  `--endpoint-type chat`; the summaries, the per-request records and every pass
  log are in the evidence tree.
* The Rust arm's preflight (`vllm-rs frontend --dry-run`, added to the harness)
  turns "does this frontend accept our flag set" into a printed verdict before a
  serve is attempted — it is what produced `{"supported":true}` and what stops a
  flag mismatch from costing a session.
* The harness now aborts when the serve dies: the Rust session's twelve
  remaining passes each failed in 6-7 s with `Connection refused` before that
  guard existed. Those failures are kept in its evidence.
* `superseded`: `ps-small-rs` (the first Rust attempt) was deleted while its pod
  was still loading, before it could run a pass, once the seed flaw was found.
  Nothing was measured from it.

## 5. Artifacts

* `research/w4a8-c8-harvest/evidence-pf-small/<session>/` — `session.log`, every
  pass's `profile_export_aiperf.json` (the source of every number above), the
  prefill per-request `profile_export.jsonl`, the serve logs, clocks before/after,
  the 5 s GPU sampler, the coherence probe output, the Rust dry-run verdict and
  the first failing engine frame.
* `evidence-pf-small/table.json` — the machine-readable table this report is
  rendered from; `INDEX-RAW.md` maps the bulky per-pass input tables and
  per-chunk arrays to `~/.local/share/vllm-c8-evidence/pf-small/` (nothing is
  discarded; git just should not carry 256-token per-chunk latency arrays).
* `tools/w4a8-prefill-small/` — `make_session.py` (renderer), `payload/summarize.py`,
  `payload/utf8probe.py`, `payload/rust_preflight.py`, `analyze.py`,
  `split_evidence.py`, `fetch_session.sh`,
  `build_rust_glibc235.sh` + `Dockerfile.rust-frontend` (the Rust-frontend image
  and its three gates), and the rendered specs.
