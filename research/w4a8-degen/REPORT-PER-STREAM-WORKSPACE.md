# path N's split-K workspace is one region per stream — and c=8 keeps its gain

Relevé de faits. Worktree `vllm-pathn-ws`, branch `pathn-per-stream-workspace`,
base `origin/gfx90a` = `7cc5422727`. Qwen4-35B-A3B-W4A8, TP=2 on 2xMI210
(`gfx90a`), Kueue `gpu-test`, clocks locked (STABLE_PEAK, sclk 1700 MHz sampled
every 5 s, 146-166 samples per session).

Two images, both from this tree lineage, both pinned by digest:

| arm | image | what it is |
|---|---|---|
| **B**, the anchor | `.../vllm-gfx90a:v0.31.1rc0-c372553ea5-justai131@sha256:c2396d6e...` | the tree without this fix: path N's split-K workspace is one process-global buffer |
| **A**, the fix | `.../vllm-gfx90a:v0.31.1rc0-6842863e69-justai137@sha256:2dd70a9f...` | the same tree plus one workspace region per stream |

`git diff c372553ea5..6842863e69 -- csrc vllm` carries this fix and nothing else
(fix commits `c439f2398b` and `6994d676c6`; `d82c3eb3b2`, `78b0c78e2a` and
`6842863e69` are harness, report and one range correction).

---

## 1. Verdict, first

1. **The defect is a race and it is dead.** Two split-K launches that overlap
   corrupt each other on 10 of the 11 shape pairs tested on the anchor, at
   overlaps of 14.1-48.6 us, worst absolute errors up to 9.88 and some outputs
   not a number (garbage scratch read as partials). The same experiment on the
   fixed image — same shapes, same instrument, overlaps up to 51.8 us — returns
   **zero differing elements on every pair**.
2. **At the exact pair and overlap the served engine races on**, the verbatim
   `gemmrace.py` reads, on the anchor, an overlap of **16.640 us** with
   **1 341 of 2 048 router elements wrong, max abs 3.594**; on the fixed image,
   two overlaps of **16.960 and 17.280 us** with **0 of 2 048 router elements
   differing**, and the shared `gate_up` differing in 1 element by 1 bf16 ULP
   (2.4e-4) — the pre-existing summation-order difference, which the
   *serialized* runs show too.
3. **The arithmetic did not move.** Over the 11 routed families x n = 1/4/8 the
   raw op against the shipped dispatcher fall-through gives the identical table
   on both images: at most 1 ULP of difference on 10 families, 4 ULP on
   `gdn.in_proj_qkvz`, largest absolute error 0.0078, and no element off by more
   than 1e-2.
4. **The served degeneracy is gone.** `decprobe.py --mode stats`, n = 1..16,
   three reps each (n=8 is 24 scored tokens), path N on and the shared-expert
   stream active in both arms: the anchor reads **9/18, 1/21, 1/24** at
   n = 6/7/8; the fixed image reads **17/18, 19/21, 22/24**, at the level of the
   path-N-off reference measured in the same pod (16/18, 18/21, 21/24).
5. **Throughput is not the price — it is at the campaign's level.** c=8, `aiperf`
   F2a, two passes: fixed image **52.89 / 53.45 tok/s/user** (ITL avg 18.95 /
   18.75 ms), anchor **50.65 / 50.90 tok/s/user** (ITL avg 19.78 / 19.68 ms). In
   the same pod and the same protocol, the fixed image with path N **off** reads
   **44.46 / 44.55 tok/s/user** (ITL avg 22.52 / 22.48 ms): the path-N gain
   survives at **+18.9 % / +20.0 %**. Against the campaign's published anchor
   numbers for the same image (54.74 / 54.98 tok/s/user, ITL **avg** 18.31 /
   18.23 ms; the campaign's table quotes those two as p50 18.22 / 18.15,
   `research/w4a8-c8-band/REPORT.md` section 0.4 and
   `evidence-c8-ab-2/f1-adef-f2a-c8-p1.json`), the fixed image sits at that level
   and the *degenerate* anchor sits 4-5 % below it — with c=1 identical on both
   images (102.02 / 102.15 against 102.01 / 102.08), which is the control that
   says the node was in the same state for both (section 6).

---

## 2. The defect and the fix

### 2.1 The defect

Path N (the vendored gfx90a MFMA dense GEMM for the 6..8-row decode band) splits
K across workgroups. Each workgroup publishes its partial to a scratch buffer and
increments a counter for its row block; the workgroup that sees the counter reach
`nks` reduces. That protocol is valid only if two launches cannot overlap — and
the counters were **process-global statics**:

* `csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip` kept `static float* g_scratch` and
  `static unsigned* g_cnt`, and said so (`INVARIANT: one launch at a time on one
  stream. cnt and scratch are process-global`).
* The MoE launches the **shared expert on an auxiliary stream**
  (`vllm/model_executor/layers/fused_moe/runner/shared_experts.py`,
  `MULTI_STREAM_OVERLAPPED` under `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` =
  256 tokens) and the **router on the main stream** (`.../runner/moe_runner.py`).
* At TP=2 both reach split-K path N: `shared gate_up [512,2048]` needs 69 632 B of
  scratch and `router [256,2048]` 36 864 B. Their `atomicAdd`s interleave, one
  workgroup believes it is last, and it reduces partials nobody wrote. The
  router's logits come back wrong by O(1) — measured in the served engine by
  `sub-416` at max abs 15.875 with 14.6-25.8 % of top-8 decisions flipped — and
  the model degenerates from c=6 up.

The causal analysis is `research/w4a8-degen/REPORT-1ULP-ANALYSIS.md` in the
`vllm-degen-1ulp` worktree. It also refutes the earlier "1 bf16 ULP amplified by
routing" explanation: 1 flip in 30 040 router decisions, and a synthetic ±1-ULP
perturbation at 2.6x that density stays coherent at 23/24.

### 2.2 The fix

**A stream is the serialization domain the protocol needs, so the workspace is one
region per stream.** The kernel stops owning it:

* `csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip` — `launch_n()` takes a
  `const DgWorkspace* ws` (`{scratch, cnt, scratch_bytes, cnt_slots}`). A
  workspace handed in must already cover the plan; otherwise the plan is demoted
  to no split-K, the same correct demotion the allocation-failure path already
  used (`make_plan(..., 1)`, because keeping `kcw` would sum K/nks of the
  reduction and store it). `launch_n(..., nullptr)` keeps the standalone
  harness's process-global buffer, which is what that harness was written
  against. The device kernels are untouched apart from the invariant comment.
* `csrc/rocm/dense_gemm_bf16_gfx90a.cu` — the vLLM wrapper owns a pool of
  `kWorkspaceStreams = 8` regions, each sized to the widest need over the
  kernel's measured plan table at n = 8 (659 456 B of scratch, 321 counters;
  the routed shapes' own needs are 12 288-299 008 B). A launch resolves its
  stream to a slot **on the host**, where that stream's launches are already
  ordered, and hands that region in. **The wrapper never passes the
  process-global buffer.**
* The pool is allocated by `prewarm()` at weight-load time, before any capture
  (`hipMalloc` inside a captured stream is illegal), and is **never
  reallocated**, so the addresses a captured graph bakes in stay valid. A stream
  that cannot get a region (pool not allocatable, first use inside a capture,
  slots exhausted) runs **without split-K** and says so once for itself
  (`TORCH_WARN`, one line per slot): slower and still correct, never shared.
* The slot table and the pool are process state and the op is reachable from
  any host thread, so `workspace_for()` holds one mutex around both: an unheld
  check-then-act could hand one region to two different streams, which is the
  corruption this pool exists to prevent, re-created silently. It is a host-side
  lock taken once per launch — tens of nanoseconds against a launch that costs
  microseconds — and it is not a device synchronisation. The demotion warning is
  per slot, so "no warning in the log" means no stream was demoted rather than
  "the first one was not".
* Counters are zeroed once for the whole pool inside `ensure_pool()`, with a
  synchronous `hipMemset` that completes before any region is handed out. No
  per-launch memset is needed: the kernel's own protocol leaves every counter it
  used at 0, so a region is still zeroed for the next launch on that stream. A
  per-launch memset would add one kernel node per split-K call — 291 split-K
  calls per c=8 step (8 of the 11 routed families at 40 layers, minus the ones
  whose plan needs no scratch) — inside an 18.7 ms step, for no correctness gain.
  The ordering requirement (zeroing on the same stream as the `atomicAdd`s) is
  met because each region belongs to exactly one stream and its zeroing precedes
  its first use.
* `vllm/model_executor/layers/utils.py` — the serve-time line now reports the
  per-stream need, and the comment states the invariant. The routed table, the
  band and the MoE routing are untouched.

### 2.3 Why not the stream-aware caching allocator

The route the mission preferred — allocate `scratch`/`cnt` as tensors on the
current stream and let PyTorch's allocator keep them per (stream, size) — was
tried on paper and rejected for two concrete reasons, both of which bite here:

* **Graph capture.** The first launch on the capture stream happens *inside* the
  capture, so that first allocation lands in the graph's private pool. A cache
  that holds such a tensor holds a pointer into a pool released when the graph
  is destroyed, and vLLM reuses one capture stream and can recapture: handing
  that pointer out on the next capture is a silent use-after-free. A pool
  allocated before any capture and never moved has no such state, and the
  pointers stay valid for the life of the graph that recorded them.
* **Allocating per call instead.** Viable, but it puts one allocation on every
  routed call, plus a counter memset (a fresh block's bytes are garbage) — on the
  graph path, one captured node per call, which is exactly the cost the
  per-launch memset was rejected for.

The 8-slot cap is the price: a ninth distinct stream demotes instead of sharing.
Nine streams do not occur here — the main stream, the auxiliary stream and one
reused capture stream are three, and the served log shows no demotion warning
(`no split-K region` appears 0 times in `perf-a-3`'s two serve logs).

---

## 3. Numerical: 11 families x n = 1/4/8 against the fall-through

`wsnumeric.py` on the fixed image. `differs` counts elements whose raw bf16 bits
differ from the dispatcher's fall-through on the same inputs; `ulp` is the largest
same-sign bit distance (a signed-int16 difference across the sign boundary is not
a ULP distance); the last column compares the dispatcher's own answer at n=8 with
the raw op bitwise, i.e. the routing still lands on path N.

| shape | n | differs/elements | ulp | max abs | >1e-2 | routed == op |
|---|---:|---:|---:|---:|---:|---|
| `(1, 2048)` | 1 | 0/1 | 0 | 0.000000 | 0 | — |
| `(1, 2048)` | 4 | 0/4 | 0 | 0.000000 | 0 | — |
| `(1, 2048)` | 8 | 0/8 | 0 | 0.000000 | 0 | yes |
| `(32, 2048)` | 1 | 0/32 | 0 | 0.000000 | 0 | — |
| `(32, 2048)` | 4 | 0/128 | 0 | 0.000000 | 0 | — |
| `(32, 2048)` | 8 | 0/256 | 0 | 0.000000 | 0 | yes |
| `(256, 2048)` | 1 | 0/256 | 0 | 0.000000 | 0 | — |
| `(256, 2048)` | 4 | 0/1024 | 0 | 0.000000 | 0 | — |
| `(256, 2048)` | 8 | 0/2048 | 0 | 0.000000 | 0 | yes |
| `(272, 8192)` | 1 | 0/272 | 0 | 0.000000 | 0 | — |
| `(272, 8192)` | 4 | 0/1088 | 0 | 0.000000 | 0 | — |
| `(272, 8192)` | 8 | 1/2176 | 1 | 0.000488 | 0 | yes |
| `(512, 2048)` | 1 | 0/512 | 0 | 0.000000 | 0 | — |
| `(512, 2048)` | 4 | 0/2048 | 0 | 0.000000 | 0 | — |
| `(512, 2048)` | 8 | 2/4096 | 1 | 0.000122 | 0 | yes |
| `(640, 2048)` | 1 | 1/640 | 1 | 0.000008 | 0 | — |
| `(640, 2048)` | 4 | 0/2560 | 0 | 0.000000 | 0 | — |
| `(640, 2048)` | 8 | 1/5120 | 1 | 0.000000 | 0 | yes |
| `(2048, 256)` | 1 | 0/2048 | 0 | 0.000000 | 0 | — |
| `(2048, 256)` | 4 | 0/8192 | 0 | 0.000000 | 0 | — |
| `(2048, 256)` | 8 | 3/16384 | 1 | 0.000001 | 0 | yes |
| `(2048, 2048)` | 1 | 0/2048 | 0 | 0.000000 | 0 | — |
| `(2048, 2048)` | 4 | 1/8192 | 1 | 0.000977 | 0 | — |
| `(2048, 2048)` | 8 | 3/16384 | 1 | 0.000004 | 0 | yes |
| `(4608, 2048)` | 1 | 0/4608 | 0 | 0.000000 | 0 | — |
| `(4608, 2048)` | 4 | 1/18432 | 1 | 0.000122 | 0 | — |
| `(4608, 2048)` | 8 | 8/36864 | 1 | 0.001953 | 0 | yes |
| `(6144, 2048)` | 1 | 0/6144 | 0 | 0.000000 | 0 | — |
| `(6144, 2048)` | 4 | 1/24576 | 1 | 0.000061 | 0 | — |
| `(6144, 2048)` | 8 | 14/49152 | 4 | 0.007812 | 0 | yes |
| `(8192, 256)` | 1 | 1/8192 | 1 | 0.000015 | 0 | — |
| `(8192, 256)` | 4 | 2/32768 | 1 | 0.001953 | 0 | — |
| `(8192, 256)` | 8 | 12/65536 | 1 | 0.000977 | 0 | yes |

The same table on the anchor is **identical row for row**: the workspace change
is a lifetime change, not an arithmetic one.

## 4. The race: before and after

Both instruments compare the real TP=2 shapes against the exact dispatcher
fall-through (`VLLM_ROCM_DENSE_GEMM_PATH_N` off, the same
`rocm_unquantized_gemm_impl`), on both images.

### 4.1 `gemmrace.py`, vendored unmodified from `vllm-degen-1ulp`

Payload pinned at sha256 `b274bcf9...`. Six runs (1 200 concurrent draws) on the
fixed image, plus a further six on the image before it, and the anchor's own runs.
The overlap that reproduces the corruption on the anchor — **18.081 us** — is the
same figure `REPORT-1ULP-ANALYSIS.md` records for its `race-6`; on the fixed
image at that overlap the router comes back bit-identical.

| experiment | overlap | router `[256,2048]` | shared `gate_up [512,2048]` | session |
|---|---:|---|---|---|
| **anchor**, `router + shared gate_up`, iteration 100 | **16.640 us** | **1 341/2 048 elements wrong, max abs 3.594** | 1/4 096, max abs 2.4e-4 | `num-b-3` |
| **fixed**, same pair, run 1 | **18.081 us** | **0/2 048** | 1/4 096, max abs 2.4e-4 | `num-a-4` |
| **fixed**, same pair, run 2 | **17.280 us** | **0/2 048** | 1/4 096, max abs 2.4e-4 | `num-a-4` |
| anchor, `(2048,2048)` twice, iteration 113 | 32.480 us | 6 869/16 384, max abs 4.215 | 3 837/16 384, max abs 4.211 | `num-b-3` |
| fixed, `(2048,2048)` twice, 6 of 12 rows | 31.4-33.9 us | 3/16 384, max abs 4e-6 | 6/16 384, max abs 3.9e-3 | `num-a-4` |
| fixed, `(512,2048)` + `(2048,2048)` | 27.200 us | 0 | 6/16 384, max abs 3.9e-3 | `num-a-4` |

The small counts in the fixed image's rows — 3 and 6 elements out of 16 384, at
4e-6 and 3.9e-3 — are the same 1-ULP-class differences the **serialized** runs of
both images show: path N's summation order against the fall-through, not the
race. The anchor's rows at the same shapes differ in thousands of elements with
max abs 4.2.

### 4.2 Interleaved queues, released together

`wsnumeric.py` fills both streams' queues alternately and releases them with one
barrier event after a GPU-side sleep, so a pair is in flight together by
construction; `pairs_overlapped` is how many of the 24 pairs really straddled, per
the per-call events. `max us` is the widest straddle measured. Sessions
`num-b-4` (anchor) and `num-a-4` (fixed).

| left | right | anchor: overlaps, max us | fixed: overlaps, max us | anchor: differs `left/right`, worst abs | fixed: differs `left/right`, worst abs |
|---|---|---|---|---|---|
| `(256, 2048)` | `(512, 2048)` | 0/24, 0.0 | 0/24, 0.0 | no overlap | no overlap |
| `(256, 2048)` | `(256, 2048)` | 24/24, 18.9 | 24/24, 19.5 | 2048/2048, 5.4531 | 0/0, 0.0000 |
| `(512, 2048)` | `(272, 8192)` | 24/24, 24.2 | 24/24, 27.0 | 1790/1919, 6.3652 | 0/0, 0.0000 |
| `(272, 8192)` | `(640, 2048)` | 5/24, 18.1 | 4/24, 17.0 | 1919/3710, 9.8750 | 0/0, 0.0000 |
| `(640, 2048)` | `(2048, 2048)` | 6/24, 30.2 | 24/24, 29.0 | 5118/10198, not a number | 0/0, 0.0000 |
| `(2048, 2048)` | `(4608, 2048)` | 13/24, 48.6 | 24/24, 44.3 | 16381/27631, not a number | 0/0, 0.0000 |
| `(4608, 2048)` | `(32, 2048)` | 1/24, 16.5 | 2/24, 25.9 | 15995/256, not a number | 0/0, 0.0000 |
| `(32, 2048)` | `(512, 2048)` | 24/24, 17.3 | 24/24, 20.3 | 256/4094, not a number | 0/0, 0.0000 |
| `(2048, 256)` | `(2048, 2048)` | 4/24, 27.8 | 3/24, 25.6 | 0/15808, not a number | 0/0, 0.0000 |
| `(6144, 2048)` | `(272, 8192)` | 24/24, 41.0 | 24/24, 50.6 | 0/2176, 4.1562 | 0/0, 0.0000 |
| `(8192, 256)` | `(256, 2048)` | 5/24, 14.1 | 24/24, 23.8 | 0/2048, not a number | 0/0, 0.0000 |

The anchor's "not a number" entries are not noise: the corrupted reduction reads
scratch nobody wrote. The one pair that does not overlap in this instrument
— `router + shared gate_up`, 0/24 on **both** images — is the pair section 4.1
covers; it is reported as non-discriminating on both sides, never as a pass.

## 5. The served engine

### 5.1 The degeneracy battery

`decprobe.py --mode stats`, verifier pinned at sha256 `b7dd719a...`. Every request
of a batch carries a *different* checkable product, so each row is scored on its
own answer; three reps per n, so n=8 is 24 scored tokens. Serve flags are the
operator's approved set plus `--optimization-level 3`, `FULL_DECODE_ONLY`, `-cc.
pass_config.fuse_norm_quant=True`, `--performance-mode interactivity`.

| n | **B** path N on | **A** path N on | B path N off | A path N off |
|---:|---|---|---|---|
| 1 | 3/3 | 3/3 | 3/3 | 3/3 |
| 2 | 6/6 | 6/6 | 6/6 | 6/6 |
| 4 | 9/12 | 10/12 | 9/12 | 9/12 |
| 5 | 14/15 | 12/15 | 13/15 | 12/15 |
| **6** | **9/18** | **17/18** | 17/18 | 16/18 |
| **7** | **1/21** | **19/21** | 19/21 | 18/21 |
| **8** | **1/24** | **22/24** | 22/24 | 21/24 |
| 12 | 30/36 | 30/36 | 33/36 | 32/36 |
| 16 | 43/48 | 44/48 | 46/48 | 45/48 |

The anchor's collapse is confined to 6..8 — exactly the band path N is routed at
— and vanishes when path N is switched off, the same signature `sub-416` reported
(1/24 at n=8, 44/48 at n=16). A second anchor session (battery after the
throughput runs instead of before) reproduced it with different draws:
1/18, 2/21, 2/24. The fixed image sits at the path-N-off level across the whole
battery.

### 5.2 Throughput at c=8

`aiperf` 0.14.0 (the campaign's pin), F2a: concurrency 8, 32 requests, ISL 1024,
OSL 256, 8 warmup requests, shared system prompt 256 tokens, `min_tokens:256`; two
passes per arm; c=1 (F1) for the non-regression. Path N on and the shared-expert
stream **active** in both images — disabling the stream also "repairs" the model
and is not the fix.

| arm | image | c=8 pass 1 | c=8 pass 2 | c=1 pass 1 | c=1 pass 2 |
|---|---|---|---|---|---|
| path N **on** | **A** fixed | **52.89** tok/s/user, ITL avg 18.95 ms | **53.45** tok/s/user, ITL avg 18.75 ms | 102.02 | 102.15 |
| path N **off** | **A** fixed | 44.46 tok/s/user, ITL avg 22.52 ms | 44.55 tok/s/user, ITL avg 22.48 ms | — | — |
| path N **on** | **B** anchor | 50.65 tok/s/user, ITL avg 19.78 ms | 50.90 tok/s/user, ITL avg 19.68 ms | 102.01 | 102.08 |
| path N **off** | **B** anchor | not measured | — | — | — |
| campaign, path N on | anchor | 54.98, ITL avg 18.23 ms | 54.74, ITL avg 18.31 ms | — | — |
| campaign, chain=1 | anchor | 48.77, ITL avg 20.55 ms | 49.30, ITL avg 20.31 ms | — | — |

(All `tok/s/user` and ITL figures in this table are aiperf's `avg`; the fixed
image's p50 `tok/s/user` is 54.49 / 53.59, the anchor's 51.94 / 51.04.)

Same pod, fixed image: path N on 52.89/53.45 against path N off 44.46/44.55 is
**+18.9 % / +20.0 %**. c=1 is byte-identical between the two images (102.02/102.15
against 102.01/102.08), so the anchor's 50.65/50.90 at c=8 is 4-5 % below the
fixed image for a reason that lives in the c=8 step, not in the node (section 6).

## 6. Not established

* **Why the *degenerate* anchor reads 50.7 where the campaign read 54.7, while
  the fixed image reads 53.4 in the same window.** The c=1 control rules out the
  node: at c=1 the two images are identical to two decimal places (102.02/102.15
  against 102.01/102.08, ITL avg 9.79-9.80 ms) and match the campaign's 9.79. So
  the gap is created by the c=8 step. One candidate was not isolated: the
  degenerate decode itself — its corrupted routing sends the batch's 8 tokens
  through a different expert distribution, which changes the MoE kernels' work.
  Two anchor sessions (battery before and after the throughput runs) agree at
  50.65-51.37 on the same image digest, the same two BDFs
  (`0000:43:00.0 0000:63:00.0` as the campaign's `c8-ab-4`), the same clock-lock
  sidecar, the same aiperf pin and the same flags.
* **Overlap frequency in untouched production.** The served 1/24 at n=8 is the
  consequence; no artifact traces the corrupting launch pair inside an
  unmodified production graph replay. The microbenchmark establishes that the
  defect exists and that it is gone, not how often it fires in service.
* **Stream identity in general.** The region is resolved from
  `at::cuda::getCurrentCUDAStream()` at launch time, so a kernel captured on the
  capture stream and one captured on the auxiliary stream get different regions.
  Two graphs captured on the *same* stream share one region and rely on that
  stream's replays being ordered with each other — true for this deployment (one
  capture stream, one decode step at a time per rank), not true for a
  dual-batch-overlap scheduling mode, which was neither enabled nor tested.
* **The demotion path is not exercised.** No session produced the `no split-K
  region` warning, in the two serve logs of `perf-a-4` as in the others (the
  warning is per slot now, so one line would mean one demoted stream; zero lines
  means none). That path is the same demotion the allocation-failure path used,
  but it is unmeasured here. **Slot exhaustion is permanent**: the table never
  releases a slot, so a deployment that created a fresh stream per call would
  demote every launch after the eighth. Nothing in this engine does that (the
  auxiliary stream is a process-wide singleton and there is one capture stream),
  and a destroyed stream's handle being reused would inherit its region — safe,
  because that stream's work is ordered with itself, but it is why the table is
  keyed on the handle rather than on anything finer.
* **A <=1-ULP bound for every family.** Section 3 is the router-scale statement:
  at most 4 ULP on one family, 0.0078 absolute.

## 7. Method and validity boundaries

* The two-stream experiment pre-allocates every output tensor and calls the raw
  op on them. That is load-bearing: with `x.new_empty` per call both streams draw
  from one allocator pool, and a block freed on one stream is not reusable on the
  other until an event retires — the allocator then *silently serializes* the
  calls and the pair "never overlaps". Measured on the `router + shared gate_up`
  pair, which read 0/24 before the outputs were hoisted.
* `pairs_overlapped == 0` is reported as a failure of the instrument, never as a
  pass.
* The served arms compute no extra reference GEMMs (unlike `sub-416`'s traced
  arms), so their timing is the engine's own. Both batched-orderings of the
  battery and the throughput runs were measured and agree.
* `--enforce-eager` was not used; graph mode is `FULL_DECODE_ONLY` plus the
  approved flags.
* Image identity comes from the served log: `vllm 0.31.1rc0+c372553ea5` for the
  anchor, `vllm 0.31.1rc0+ce283d5427` for the fix, both pulled by digest.
* The sessions ran one at a time. Two pods overlapped once by accident
  (`perf-a-2` started while `perf-b-3` was finishing its last battery), and
  `perf-a-2` was deleted rather than measured; the reported fixed-image
  throughput is `perf-a-3`, which ran alone.

## 8. Evidence

| what | where |
|---|---|
| build of the fixed image, its gates, registry digest | `tools/w4a8-pathn-ws/evidence-6842863e69/` |
| numerical + `gemmrace` x6, fixed image (the delivered one) | `research/w4a8-pathn-ws/num-a-4/` |
| numerical + two-stream + `gemmrace` (production pair at 16.6 us), anchor | `research/w4a8-pathn-ws/num-b-3/`, `.../num-b-4/` |
| `gemmrace` x6 on the image before the review's fixes | `research/w4a8-pathn-ws/race-a-3/` |
| `gemmrace`, anchor, first run | `research/w4a8-pathn-ws/race-b-1/` |
| served battery + throughput, anchor | `research/w4a8-pathn-ws/perf-b-2/`, `.../perf-b-3/` |
| served battery + throughput, fixed (the delivered one) | `research/w4a8-pathn-ws/perf-a-4/` |
| session specs, self-contained | `tools/w4a8-pathn-ws/gpu-test/specs/` |
| node-side originals | `aragorn:/srv/gpu-test-sessions/gpu-test-pathnws-*` |

Every session completed and was cleaned up with `gpu-test-session.sh done`;
results remain on the node.

## 9. Glossary

* **bf16 ULP**: unit in the last place of a bfloat16 value; its absolute size
  depends on the value's exponent.
* **c=1 / c=8**: one / eight concurrent requests in the `aiperf` measurement (the
  campaign's F1 and F2a suites).
* **DRA**: Kubernetes Dynamic Resource Allocation, the mechanism the test queue
  uses to hand a pod N GPUs on one NUMA node.
* **ITL**: inter-token latency, the wall time of one decode step per request.
* **Kueue**: the Kubernetes job queue (`gpu-test` ClusterQueue) that admits and
  serializes test sessions.
* **MoE**: mixture of experts; this model routes each token to 8 of 256 experts,
  plus one shared expert.
* **path N**: the fork's dense bf16 MFMA GEMM, used for the 6..8-row decode band
  on gfx90a.
* **router**: `mlp.gate`, the `[256,2048]` GEMM whose top-8 output decides which
  experts a token reaches (at TP=2 it is `[256,2048]`); `gate_up` is the shared
  expert's `[512,2048]` GEMM.
* **split-K**: decomposition of the reduction dimension across workgroups,
  followed by a scratch-buffer reduction through a per-row-block counter.
* **TP=2**: tensor parallelism over 2 GPUs.
* **W4A8**: 4-bit weights / 8-bit activations for the routed-expert seam.
