# The Rust frontend: why it died on the first engine output, the two-field repair, and what it buys at c=1/16/64 and 16 K prefill

Measured 2026-12-13 on `aragorn` (8×MI210 `gfx90a`, Kueue `gpu-test`, clock
lock, `numaNode == 1`). Production is **not** touched: `justai149` still serves
revision 6. The repaired image is
`v0.31.1rc0-d1e03a04e5-justai150@sha256:0904e22b…` — built, digest-proved,
measured, and waiting for a deploy decision.

## 0. The three sentences that matter

1. **The defect was ours, and it is repaired by moving two fields.** `102350d21b`
   inserted `num_computed_tokens` and `num_cached_tokens` **in the middle** of a
   positional (msgspec `array_like`) schema. The Rust decoder reads that schema by
   index, so every engine output failed to decode and the frontend died on the
   first request — after its own startup check had said `{"supported": true}`.
2. **There is no upstream patch to take**: the PR it implements (#40371) is still
   open, upstream's struct never had these fields, and upstream's Rust decoder is
   byte-for-byte the one we have. What upstream *does* provide is the rule that was
   broken — new fields go **last** (`28ec03bc6e`, #56533).
3. **It is worth deploying only for long prompts**: at 16 K prefill the Rust
   frontend gives a reproducible **+1.5 %** prefill rate (TTFT 1 639 ms vs
   1 664 ms); at c=1/16/64 everything is inside ±1 %, i.e. the engine is the
   bottleneck and the Python frontend is not.

## 1. Upstream: nothing to backport

| question | answer | checked by |
|---|---|---|
| Is `102350d21b` upstream? | **No, it is ours** | `git log -1 102350d21b` (author and committer: this fork); `git grep -l prompt_progress upstream/main` → nothing; `git grep -n return_progress upstream/main` → nothing |
| Is the PR it implements merged? | **No**: `vllm-project/vllm#40371` is open (`merged_at: null`), and its own patch inserts the same two fields at the same positions 11-12 | GitHub API `pulls/40371`, patch fetched from `patch-diff.githubusercontent.com` |
| Does upstream fix the Rust decoder for these fields? | **Nothing to fix there**: upstream's `EngineCoreOutput` has 21 fields, exactly the ones our `output.rs` declares | `git show upstream/main:vllm/v1/engine/__init__.py`, `…:rust/src/engine-core-client/src/protocol/output.rs` |
| Is there an upstream mechanism for schema growth? | **Yes**: `28ec03bc6e [Bugfix][Rust Frontend] Accept appended EngineCoreOutput fields (#56533)` added `AllowTrailingFields`; every field added since carries the comment "Appended last so `array_like` positional serialization stays compatible" | the commit's diff, and those comments in `vllm/v1/engine/__init__.py` |

So no cherry-pick, and no placeholder for one. The rule the fork broke is the
only thing upstream has to say about it.

## 2. The repair, and why the fields moved instead of the decoder

The obvious patch — add the two fields to the Rust decoder at 11-12 — was what
the previous campaign proposed (`PREFILL-TP1-AND-SMALL-REQ.md` §2.3). It was not
taken:

* `AllowTrailingFields` tolerates fields **appended** to the end and nothing else.
  Declaring the two slots at 11-12 freezes the broken order into the decoder, so
  the next field anyone adds to the engine breaks it again;
* it re-breaks every `vllm-rs` binary already built (the image `…-justai149-rust`
  exists and works against the old engine), which is exactly the compatibility
  #56533 exists to keep;
* it charges a Rust rebuild to a defect in the *engine's* wire order.

Instead the two fields move to the end of the Python struct (positions 21 and 22)
and the decoder declares them in the same slots. The 21 upstream slots keep the
indexes they have always had.

**A consequence worth stating: the decoder change is not what repairs the image.**
An *old* `vllm-rs` binary reads the new engine's outputs unchanged (trailing
tolerance); what the decoder change buys is that the schema is **pinned** by
tests, on both sides of the wire.

### 2.1 The four files that had to agree

| file | change |
|---|---|
| `vllm/v1/engine/__init__.py` | the two fields move to the end, with the append-last comment the other appended fields carry |
| `rust/src/engine-core-client/src/protocol/output.rs` | the decoder declares both as `Option<u32>` in the same slots; two new tests decode captured positional payloads |
| `rust/src/engine-core-client/src/tests/python_compat.py` | the fixture's mirror of the Python struct gains the fields **in the Python position**, with non-default values (`3`, `1`), so a misplacement reads something else |
| `tests/v1/engine/test_engine_core_output_fields.py` | pins the Python field order and asserts the two fields are the last slots on the wire (`msgspec` encode of a populated output) |

## 3. The tests, before and after

```
$ tools/rust-frontend/build-rust.sh --tests-only          # before the snapshot update
test protocol::output::tests::engine_core_outputs_classify_request_batch ... FAILED
test tests::client::python_msgpack_fixtures_match_rust_encoding_and_record_nixl_metrics ... FAILED
test result: FAILED. 187 passed; 2 failed
```

Both diffs were exactly the two new slots — `num_computed_tokens: None,
num_cached_tokens: None` — which is what "the struct grew" looks like to the
decoder. After updating the snapshots (and only those two lines each):

```
test result: ok. 191 passed; 0 failed; 0 ignored
```

The two new Rust tests, and what each catches:

* `engine_core_output_reads_progress_fields_appended_last` decodes a hand-written
  22-slot payload (the engine's order) with non-default values in the last two
  slots, and asserts `num_nans_in_logits`, `watermarking`, `aux_objects` **and**
  the two progress fields land on their own names. With the two slots declared at
  11-12 instead, the payload decodes `num_nans_in_logits` from a `nil`
  (`invalid type: unit value, expected u32`) — the production error, reproduced by
  a test;
* `engine_core_output_decodes_a_payload_without_progress_fields` cuts the last two
  slots off a payload and asserts it still decodes to the same output: an engine
  that predates the fields must keep working.

## 4. The image

`tools/rust-frontend/` carries the pipeline copied from
`tools/w4a8-prefill-small/` (c8-harvest campaign) and extends it:

| piece | what it does |
|---|---|
| `build-rust.sh` | `cargo test -p vllm-engine-core-client`, then `cargo build --release --bin vllm-rs` **in an Ubuntu 22.04 container** (the image is glibc 2.35; a NixOS-built binary wants 2.44). Produced: `sha256 1f7bd2bf…`, glibc ≤ 2.34 |
| `Dockerfile.overlay` | FROM the delivered digest + `vllm/v1/engine/__init__.py` + `vllm/vllm-rs`: two files, no wheel, no csrc |
| `overlay_check.py` | build gate: reads the **shipped** `EngineCoreOutput` with `ast` (importing vllm needs a GPU) and asserts the 21 upstream slots are unchanged and the two progress fields are last; compares the shipped binary's sha256 with the one just built |
| `build-overlay.sh` | tags from the registry's own tag list (never from memory), pushes, and reads the manifest digest back from the registry |

```
brio/vllm-gfx90a:v0.31.1rc0-d1e03a04e5-justai150@sha256:0904e22ba044828212da78733d891a75f41665165115ef0e712879004c847194
base:   v0.31.1rc0-75ab820b7c-justai149@sha256:003c3e1a…c4e8   (the digest production serves)
added:  vllm/v1/engine/__init__.py  (sha256 6831b103… on the shipped image)
        vllm/vllm-rs                (sha256 1f7bd2bf… on the shipped image)
```

A second image, `v0.31.1rc0-d1e03a04e5-compat-justai151@sha256:0e96b782…`, is the
same overlay carrying the **previous** overlay's binary (`f18b932d…`, built
before this change). It exists to measure §5.4.

The tag carries `d1e03a04e5`, the commit the images were built from. That commit
was rebased onto `origin/gfx90a` before the push (another campaign merged its MTP
docs in between), so it now reads `50dac112aa`: `git diff d1e03a04e5 50dac112aa --
vllm/ rust/ tests/ pyproject.toml tools/rust-frontend` is **empty**, i.e. every
file these images were built from is in the commit that was pushed.

## 5. End to end, on the image

The session serves both arms in one pod — python then rust, same hives, same
clocks — and per arm runs: the frontend's own dry-run (Rust), the serve, the
probes, the aiperf passes, the coherence battery, then a clean stop. Evidence:
`evidence/prefill-2-badcell/` (probes only) and `evidence/prefill-1/`, `evidence/small-1/`.

### 5.1 It starts, and it survives the first engine output

```
RUST_DRYRUN_RC=0 … {"supported":true}
   4925 /usr/local/lib/python3.12/dist-packages/vllm/vllm-rs frontend --listen-fd 3 …
=== first request + greedy text probe (rust) ===
  primes: 64 chunks, text=' 2\n2: 3\n3: 5, …'
TEXTPROBE_RC=0
```

Three sessions ran the Rust arm (two images, four serves); every one served to
completion. Before the fix the same arm died on its first request — §5.5
reproduces that on this very image.

### 5.2 Same tokens, or just the same words

The chat route, with token strings (this vLLM returns no `token_id` in chat
logprobs, so the token *string* is the oracle — one BPE token, one id):

| prompt | token strings | n | text |
|---|---|---|---|
| arith | identical | 17 | identical |
| capital | identical | 24 | identical |
| seasons | identical | 22 | identical |
| primes | identical | 48 | identical |
| code | identical | 48 | (empty content both: budget spent inside the chain of thought) |
| french | **differ inside the hidden CoT** | 48 | (empty content both) |

**4 comparable prompts, 111 tokens, identical sequences** — plus a fifth whose
`content` was empty on both sides and whose 48 tokens also matched — including the
`</think>` and `<|im_end|>` special tokens. The `french` divergence happens in
tokens the client never sees (both replies have empty `content`), which is why the
tool below counts such cases as *blind* instead of scoring them as a match.

Across the three sessions that ran this probe (two on `justai150`, one on the
older-binary image) that is **12 comparable prompt comparisons, 11 with identical
token strings**; the single divergence is in the third session, `capital`, inside
the hidden chain of thought (`… one per line.\n\nSimple answer:\n…` vs
`… one per line. Simple answer.</think>Paris`) while the visible text still
matched. A 1-in-12 divergence inside tokens the client never sees is what §5.2's
reproducibility control predicts, and it is why the claim below is "n agreements",
never "always identical".

**And the raw completions route cannot answer this question at all.** Its
non-streaming call carries `logprobs: 1` and its streaming call does not, and on
this stack that is a different sampler path: the **same** frontend disagrees with
itself between them (Python 2/6 prompts, Rust 4/6), and four identical
non-streaming requests in one batch return two distinct texts (`len 104, 104, 104,
99`). So the `SAME_TOKENS=NO` line that the session prints comes from that route
and is reported as **not attributable**: within-arm disagreement is the control
that says the oracle is the instrument, not the frontend.

The chat-route evidence is the one that holds, and it is also the route a client
uses: on the tool-call battery the `content` **and** `reasoning_content` of all 5
cases, non-streaming and streaming, are byte-identical between the two frontends
(§5.3), i.e. ≈ 900 tokens per case agreeing exactly.

### 5.3 Tool calls and reasoning

```
SAME_TOOLCALLS=YES
  a_reason_then_tool/nonstream: tool_calls=True content=True reasoning=True n_calls=2
  … all 5 cases, both paths: tool_calls=True
```

Two content differences, **in both directions** and both in cases whose reply
interleaves text after a tool call:

| case/path | python | rust |
|---|---|---|
| c_call_inside_reasoning/nonstream | `"I'll make that call now."` | `''` |
| c_call_inside_reasoning/stream | `''` | `"I'm happy to check the weather in Paris for you!"` |
| d_interleaved_multi/nonstream | `"I'll start by checking the weather in Paris, as requested."` | `"I'll follow your requested sequence. First, let me get the weather in Paris:"` |
| d_interleaved_multi/stream | `"I'll note that these two calls are independent …"` | `"I'll start by checking the weather in Paris, as requested."` |

That is the parser divergence `gfx90a` already fixes in `99bf5ee625` ("agree on
reasoning and tool calls between serving paths"), which this image deliberately
does not carry: the image is `justai149` + the wire repair, nothing else. The tool
calls themselves — what a client acts on — are identical in all 5 cases on both
paths, and no case raised a violation (no control token in `content`, no
unparsed arguments).

### 5.4 An older `vllm-rs` binary, unchanged, on the repaired engine

`…-compat-justai151` is the same overlay carrying the binary built **before** this
change (`vllm-rs f18b932d…`, the one in the previous `…-justai149-rust` image),
with the repaired engine file (`engine_init_sha256 6831b103…`). No rebuild, no
decoder change — the append-only layout is the whole point:

```
rust_binary …/vllm/vllm-rs f18b932d8948426058965d96c012d37bf5b606c4ffb8b5ab2c426bad1288d6b1
RUST_DRYRUN_RC=0
SAME_TOOLCALLS=YES                 (5 cases x 2 paths, tool calls identical)
SAME_TOKENS … comparable=4 blind=2 (3 identical, 1 divergent inside hidden CoT)
ARM_RC_python=0 ARM_RC_rust=0
```

So a frontend binary that knows 21 fields serves a 22-field engine without being
rebuilt, which is exactly what moving the two fields to the end buys and what
declaring them at 11-12 would have cost.

### 5.5 The mutation: put the defect back, watch it bite

The session installs `engine_mid_insert.py` — the shipped file with the two fields
back at positions 11-12, byte-for-byte the shape `102350d21b` wrote — then:

```
engine_init_sha256 c225f118…   EngineCoreOutput_fields 22 last: ['error','watermarking','aux_objects']
AssertionError  (test_engine_core_output_fields_only_grow_at_the_end)
MUTATION_DETECTED_BY_FIELD_ORDER_TEST=1
MUTATION_SERVE_HEALTH_OK=1
HTTP_STATUS=000 CURL_FAILED
(RustFrontend) WARNING [transport.rs:772] failed to decode output message frame_len=849
  error=messagepack decode failed for …WireEngineCoreOutputs: invalid type: unit value, expected u32
(RustFrontend) ERROR [cmd/src/main.rs:160] process failed with error: LLM became permanently unhealthy
RuntimeError: Process RustFrontend (PID: …) died with exit code 1
MUTATION_CRASH_REPRODUCED=1
== restore ==
engine_init_sha256 6831b103…   FIELD_ORDER_TESTS_PASS   RESTORED_AND_PASSING=1
```

Same image, same flags, same model: the fix is what stands between the frontend
and that error. Both sessions ran this arm and both reproduced it.

## 6. Python vs Rust: c=1, 16, 64 and a 16 K prefill

`--max-num-batched-tokens 2048` for the small cells, `16384` for the prefill; a
2 048-token prompt with 256 **forced** output tokens (`min_tokens:256`); one
16 384-token cold prompt (16 406 server-side) with 64 forced; two passes per cell
per arm, one distinct seed per pass so no pass rides on another's prefix cache.
`±` is the spread between the two passes of the same arm — the resolution the
comparison is entitled to. Every pass decoded exactly its forced length, error
rate 0.

### 6.1 Small requests (session `rf-small2`)

| c | frontend | tok/s/user | agg tok/s | ITL p50 / p99 ms | TTFT p50 ms | req p50 ms |
|---:|---|---:|---:|---|---:|---:|
| 1 | python | 98.58 ±0.20 | 88.82 ±0.32 | 10.14 / 10.18 | 329 ±5 | 2 917 ±14 |
| 1 | **rust** | **98.60 ±0.08** | **89.31 ±0.17** | 10.13 / 10.20 | **313.7 ±4.6** | 2 897 ±6 |
| 16 | python | 29.76 ±0.23 | 392.4 ±4.7 | 33.75 / 42.9 | 331.6 ±11.3 | 10 120 ±124 |
| 16 | **rust** | **30.01 ±0.07** | **395.4 ±2.1** | 33.48 / 42.7 | **316.3 ±8.2** | 10 040 ±55 |
| 64 | python | 14.21 ±0.07 | 611.1 ±3.5 | 91.35 / 100.4 | 693 ±5 | 24 940 ±154 |
| 64 | **rust** | **14.24 ±0.01** | **614.6 ±6.4** | 91.50 / 100.1 | 725 ±120 | 24 790 ±277 |

| rust vs python | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| tok/s/user | +0.03 % | +0.84 % | +0.21 % |
| aggregate tok/s | +0.55 % | +0.75 % | +0.58 % |
| ITL p50 | −0.14 % | −0.80 % | +0.16 % |
| TTFT p50 | −4.64 % | −4.63 % | +4.66 % |

**Verdict: at c=1/16/64 the frontend is not what limits this server.** The
aggregate moves +0.55…+0.75 %, which is at the edge of the intra-arm spread
(±0.2…±0.9 %) and in the same direction at all three concurrencies, so I read it
as "≤ +1 %, not a reason to deploy". Per-user throughput is flat: at c=64 the
engine already gives 14.2 tok/s/user for 64 users (611 tok/s aggregate) on two
cards, and neither frontend's HTTP work is on that path.

The TTFT column is the only place with a shape: −4.6 % at c1 and c16 (13–15 ms),
but at c=16 the pass spread is ±11 ms and at c=64 the sign flips with a ±120 ms
spread, so those two cells are suggestive at best. §6.2 has the same effect where
it is unambiguous.

**Caveat on measurement conditions**: the small session shared `numaNode 1` with
another worker's profiling job (`gpu-test-mtp-prof-1`, cards `gpu-5/6`, while this
session held `gpu-7/8`) for its whole duration. The reference campaign measured
that co-tenancy at −0.35 % on prefill; both arms here saw the same neighbour and
their pass-to-pass spreads stayed ≤0.9 %, so the A/B stands — but it is a shared
window, and it is stated rather than hidden.

### 6.2 16 K prefill (session `rf-prefill3`, clean window)

| frontend | pass | prompt tok/s (16 406 tok / TTFT p50) | TTFT p50 ms | ITL p50 ms | req p50 ms | agg tok/s |
|---|---|---:|---:|---:|---:|---:|
| python | 1 | 9 863 | 1 663.42 | 10.18 | 2 304.6 | 33.01 |
| python | 2 | 9 860 | 1 663.82 | 10.22 | 2 308.7 | 31.96 |
| **rust** | 1 | **10 006** | **1 639.69** | 10.21 | 2 281.3 | 33.37 |
| **rust** | 2 | **10 009** | **1 639.14** | 10.22 | 2 282.1 | 32.48 |

| rust vs python | value |
|---|---:|
| prefill rate (prompt tok/s) | **+1.45 %** (pass 1) / **+1.51 %** (pass 2) |
| TTFT p50 | **−1.46 %** (1 639 vs 1 664 ms, ±0.4 ms per arm) |
| request p50 | −1.10 % |
| ITL p50 | +0.16 % |
| aggregate output tok/s | +1.34 % |

**24 ms of a 1 664 ms request, reproducible to half a millisecond inside each
arm.** A 16 K prompt is the one shape where the frontend's own work — tokenising
the prompt, then hashing ~1 024 prefix blocks for `--enable-prefix-caching` —
lands inside TTFT, and the Rust frontend does it faster. This window was clean
(no other job on the hive), and the Python arm's 9 863/9 860 tok/s agrees with the
reference campaign's 9 960 tok/s for the same shape and image (±1 %, different
day), so the instrument is behaving.

## 7. Method

| session | image | shape | passes |
|---|---|---|---|
| `rf-small2` | `justai150` | both arms, TP=2, bnb 2048, c=1/16/64 | 12 aiperf passes + 2 probe batteries + coherence |
| `rf-prefill3` | `justai150` | both arms, TP=2, bnb 16384, one 16 K cell | 4 aiperf passes + 2 probe batteries + coherence |
| `rf-prefill2` | `justai150` | prefill cell mis-specified (`--warmup-request-count 0`, refused by aiperf) | 0 passes; kept for its probe data |
| `rf-compat2` | `justai151` (previous binary + repaired engine) | probes only, both arms | — |

* Kueue `gpu-test`, 2 GPU, `device_selectors = ['device.attributes["gpu.amd.com"].numaNode == 1']`
  (the shared harness only constrains "same NUMA, any NUMA"; the deployment holds
  the NUMA-0 cards). Job submitted right after checking no other claim held cards
  on NUMA 1 — and the claim allocation printed at the end shows what it got.
* aiperf 0.14.0 in-pod, `--export-level records`, `--use-server-token-count`,
  `--endpoint-type chat`. Every number above is read from the pod's
  `profile_export_aiperf.json` and the per-request records (`tools/rust-frontend/analyze.py`),
  never from a parsed log line.
* Two measurement flaws found and fixed in flight, both kept in the record:
  `--warmup-request-count 0` (aiperf refuses it — `rf-prefill2` produced no prefill
  numbers), and a first `chatprobe` version that compared `logprobs.token_id`,
  which this vLLM returns as `null` — a vacuous `YES`. The comparison now uses the
  token string and counts blind cases separately (§5.2).
* Serve flags are production's verbatim, with `--tensor-parallel-size`,
  `--max-num-batched-tokens` as the two variables, plus **one added flag**,
  `--reasoning-parser qwen4`, for the tool-call/reasoning battery. It is a
  frontend-side parse switch and cannot move token throughput; production serves
  without it.

## 8. What is proven, and what is not

Proven:
* the defect and its repair, three ways: the fixture test fails on the old order,
  the field-order test fails when the defect is reinstalled, and a Rust serve
  reinstalled with the defect dies with the operator's exact error;
* the shipped image carries the fixed struct and the rebuilt binary (build gates
  read the shipped bytes; the pod re-reads them: `engine_init_sha256 6831b103…`,
  `vllm-rs 1f7bd2bf…`, `FIELD_ORDER_TESTS_PASS` on the shipped code);
* the Rust frontend survives, serves streaming and non-streaming, and returns the
  same tool calls; on the chat route it returns the same token strings as the
  Python frontend for 4 comparable prompts and byte-identical content/reasoning
  for 5 tool-call cases on both paths;
* the physics of the A/B: the engine, not the frontend, is the bottleneck at
  c=1/16/64; the frontend is visible only on a long prompt's TTFT (+1.5 % at
  16 K).

Not proven, and not claimed:
* that the two frontends always return the same tokens. Greedy decoding on this
  stack is not reproducible: four identical requests in one batch, in one arm,
  return two distinct texts, and a divergence appeared inside hidden reasoning in
  1 of 6 chat prompts. So text equality is evidence of `n` agreements, never a
  guarantee;
* anything at c>64. The engine saturates at c=64 (14 tok/s/user for 64 users), so
  a frontend could only become visible above that;
* the append-only claim for *older Python* frontends: a Python frontend from an
  older revision across a newer engine is msgspec's own behaviour and was not
  exercised here (only the old **Rust** binary was, §5.4).

## 9. Artifacts

* `research/rust-frontend/evidence/small-1/` — `session.log`, every pass's
  `profile_export_aiperf.json`, per-pass logs, the serve logs, clocks, the 5 s GPU
  sampler, the coherence probes, the text/chat/tool-call probe JSONs, `table.json`.
* `research/rust-frontend/evidence/prefill-1/` — the same for the 16 K session.
* `research/rust-frontend/evidence/compat-1/` — the probe-only session on
  `…-compat-justai151` (previous binary, repaired engine).
* `research/rust-frontend/evidence/prefill-2-badcell/` — the probe-only session on
  `justai150` (the one whose aiperf cell was mis-specified): chat/tool-call/text probe JSONs, `rust-dryrun-rust.json`
  (`{"supported":true}`), `serve-mutation.log` (the reproduced crash), and the
  field-order/mutation verdicts in `session.log`.
* `tools/rust-frontend/` — `build-rust.sh`, `Dockerfile.overlay`, `overlay_check.py`,
  `build-overlay.sh`, `make_session.py` (session renderer), `analyze.py`, and
  `payload/` (`identity.py`, `textprobe.py`, `chatprobe.py`, `probe_service.py`,
  `compare_toolcalls.py`, `decprobe.py`, `summarize.py`, `rust_preflight.py`; the
  last four are verbatim copies from the campaigns that published them).
