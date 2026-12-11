# W4A8 GEMV band widened to M ≤ 4 — integration, gates and serving measurement

Operator directives (2026-12-11): « il faut élargir la bande GEMV à M≤4 » and
« il faut faire des benchmark aiperf serving ». This file records the change,
the gates it was accepted on, the image that carries it, the merge, and the
serving measurement made with that image.

Branch `w4a8-gemv-band-v1` → `gfx90a`. Every number is quoted from the session
log named beside it.

## 1. The change: one condition, `M == 1` → `M <= 4`

`csrc/rocm/moe_w4a8_gfx90a.cu` (commit `e31a4897`), the only behavioural line:

```c
-  const bool gemv_m1 =
-      (MOE_GEMV_M1 != 0) && (M == 1) && (total <= 8) && !separate && gemv_shape;
+  const bool use_gemv = (MOE_GEMV_M1 != 0) && (M <= 4) && (total <= 32) &&
+                        !separate && gemv_shape;
```

Nothing else in the wrapper or the kernel moved. The vendored `.hip` is
byte-identical (`sha256 8ae2e285…`), because it already contains both GEMV
bodies and both loop over the rows their schedule block owns; the band is a
dispatch rule, and the rule the image shipped was the kernel repository's
`M == 1` default.

Where the threshold comes from: the kernel repository's wave 15 measured the
crossover (`TARGETS-PROGRESS.md` §15.3/§15.7, branch `m1-target-v1` @
`6ba26ce16`): the GEMV wins by 1.46× at M=1, 1.52× at M=2, 1.15× at M=3,
1.16× at M=4; M=5…7 is a tie band whose sign flips with the routing seed;
the GEMM wins from M=8 (0.96× at M=8, 0.74× at M=32). `total <= 32` is the
same condition written in slots (M·topk at topk=8). Those ratios are measured
on the **topk=8 diagonal** only — the mechanism is `slots/E` collision density,
so at a different topk the crossover moves and this threshold is not the
measured one.

Commit `7ad37d6a` adds the build gate that would have caught a silent
regression: `Dockerfile.wave12` gate 1b greps the band expression itself, so an
image built from a tree whose band shrank back to `M == 1` fails the build
instead of shipping. That gate was tightened afterwards into its own gate 1c
(anchored on the `use_gemv =` assignment, loud on failure) and is verified in
both directions — see §3 and §6.

## 2. Re-validation — the three ports sub-388 had only run at M=1 and M=8

### 2.1 External fp64 reference (`verify_numeric_bf16.py`, gate 1e-4 × rms)

Sessions `w4a8-m4-band-art-1` and `-art-2` (image `justai125`, then `justai126`;
`lock_clocks=true`), two independent passes:

| M | path | `G2 yq` (int8 codes) | `G1 ys` (gate 1e-6), p1 / p2 | `G3 out vs R_exact` (gate 1e-4), p1 / p2 | VERDICT |
|---|---|---|---|---|---|
| 1 | GEMV (shipped rule) | 2048/2048 identical, 0 LSB | 2.78e-07 / 2.78e-07 | 5.82e-07 / 5.67e-07 × rms | **PASS** |
| 2 | GEMV (widened band) | 4096/4096 identical, 0 LSB | 4.03e-07 / 4.03e-07 | 6.70e-07 / 5.94e-07 × rms | **PASS** |
| 3 | GEMV (widened band) | 6144/6144 identical, 0 LSB | 3.44e-07 / 3.44e-07 | 5.99e-07 / 6.18e-07 × rms | **PASS** |
| 4 | GEMV (widened band) | 8192/8192 identical, 0 LSB | 3.51e-07 / 3.51e-07 | 6.96e-07 / 5.37e-07 × rms | **PASS** |
| 8 | GEMM (control) | 16384/16384 identical, 0 LSB | 5.66e-07 / 5.66e-07 | 8.81e-07 / 6.16e-07 × rms | **PASS** |

Both passes return `VERIFY_M*_RC=0` and `VERDICT: PASS` for all five rows
(`art-1/session.log`, `art-2/session.log`). The int8 down-GEMV input is
**bit-identical** to the reference at every M, which is the property the
shfl-before-fold design exists for; the fp64 comparison sits ~190× inside its
gate (two orders of magnitude).

**Why the harness's `--gemv-force on` arm, and what it proves.** The standalone
harness does not include the host wrapper, and the vendored kernel still ships
the kernel repository's `M == 1` rule; its `--gemv-force on` moves *only* the
band clause (`M >= 1 && total <= 256`) and keeps every clause the kernels
require. At M=2…4 that is the same two kernels, the same grid, the same
512-thread block, the same shape gates the wrapper now selects — the log prints
`gemv forced-band arm: MEASUREMENT ONLY` on those cells.

### 2.2 Exact-integer oracle (`--checksum on`, session `art-2`)

Device vs the harness's host emulator, on the accumulator of each of the layer's
**two GEMMs** (at M≤4 those are the two GEMV kernels' accumulators), at
E=16/topk=8:

| M | gate_up checksum | down checksum | determinism (2 runs) |
|---|---|---|---|
| 1 | MATCH | MATCH | checksums identical |
| 2 | MATCH | MATCH | checksums identical |
| 3 | MATCH | MATCH | checksums identical |
| 4 | MATCH | MATCH | checksums identical |
| 8 | MATCH | MATCH | checksums identical |

`RESULT: PASS` on all five cells (routing, schedule, output ≤ 1e-2·rms,
determinism, integer checksums matched).

### 2.3 The production wrapper, at the op level, per M — session `seam-2`

Image `justai126`; the seam's own reference at the TP=2 serving shape
(E=4, hidden=2048, inter=256, topk=8), gate 1e-3:

| M | kernel trace (rocprofv3, external) | `rel_dev` vs the seam reference |
|---|---|---|
| 1 | `moe_gemv_up_kernel<8>` ×23 + `moe_gemv_down_kernel` ×23 | 3.888e-07 |
| 2 | `moe_gemv_up_kernel<8>` ×23 + `moe_gemv_down_kernel` ×23 | 3.963e-07 |
| 3 | `moe_gemv_up_kernel<8>` ×23 + `moe_gemv_down_kernel` ×23 | 4.584e-07 |
| 4 | `moe_gemv_up_kernel<8>` ×23 + `moe_gemv_down_kernel` ×23 | 3.841e-07 |
| 8 | `moe_gemm_w4a8_kernel<16,2,4,64,0,2,64,0>` ×23 + `<16,1,…>` ×23 | 3.625e-07 |

`gemv_dispatches=46 gemm_dispatches=0` at M=1,2,3,4 and
`gemv_dispatches=0 gemm_dispatches=46` at M=8; `SERVE_SHAPE_VERDICT PASS`.
This is the arm that proves the **wrapper's** band (not the harness's): the op
that serving calls, exercised through the layout the loader produces.

### 2.4 M=8 does not regress, measured

Graph replay, EXPERT PATH (router excluded), clocks locked, E=256/topk=8/
hidden=2048/inter=256, `--bench-graph-reps 300`, µs per layer:

| M | pass 1 | pass 2 | wave-15 band | verdict |
|---|---|---|---|---|
| 1 | 27.8 | 27.1 | 27.0–28.4 | inside |
| 2 | 43.4 | 43.1 | 43.4–43.8 | inside |
| 3 | 62.2 | 62.7 | 61.4–62.5 | inside |
| 4 | 70.3 | 70.9 | 70.2–70.5 | inside |
| **8 (GEMM)** | **111.7** | **112.3** | **111–112** | **inside / +0.3 µs** |

M=8 stays on the GEMM path (trace above) and its timing is on wave-15's own
number (pass 1 inside the quoted band, pass 2 0.3 µs above its top, i.e. 0.3 %
— the 1.5 % session-to-session spread the wave-15 report states), so nothing
the widening can reach regressed.

### 2.5 CPU seam suite

`tests/quantization/test_w4a8_int8_gfx90a_seam.py` on this tree: **17 passed**
(packing parity, backend selection, routing, layout ids, packing shapes,
fallback config, CT scale registration). No Python file was touched by this
change; the suite is run as the regression it is.

## 3. Image

| | |
|---|---|
| tag | `v0.31.1rc0-7ad37d6a2e-justai126` (descriptor tag `w4a8-bm1-e2e-7ad37d6a2e`) |
| manifest digest | `sha256:72bc22346bfeb21a2544d5def1cec5fd71b545d6462ce54fd1e2d4ce7c880e65` |
| config digest (= local image id) | `sha256:e840159fc7aa4774880dab4d9605eeb604a23dcfcecb58fbdbac61d8f7590aaa` |
| layers / size | 47 layers, 16 930 913 570 bytes |
| built from | `gfx90a`-lineage tree `7ad37d6a2e738d965a4cbf3ccffa5a8a414bdd3c`, on the workstation (podman), `MAX_JOBS=6` |
| in-pod identity | `vllm 0.31.1rc0+7ad37d6a2e`, `W4A8_LAYOUT: ('v5', 4, 512)`, op schema with `weight_layout`/`wpad` |
| build gates (as built) | kernel sha256 `8ae2e285…`, V5 address path, `wlayout_i/wpad_i` args, GEMV kernels vendored + launched, **band `(M <= 4) && (total <= 32)`** (gate 1b), layout plumbing, merge lineage |
| build gate after the build | the band check was split into its own gate 1c, anchored on the `use_gemv =` assignment (so a comment cannot satisfy it) and loud on failure. It was verified against this tree (passes) and against the pre-change tree (fails); it did not run in this build, which used the in-gate form |

`justai124` (`sha256:1957b55f…`) and `justai125` (`sha256:7a8f31d6…`) are
untouched; `justai126` is the next free numero (the build script re-checks the
registry before using it). Registry proof: both tags resolve to the manifest
digest above, and that digest is the sha256 of the manifest body the registry
served.

## 4. Merge and push

* `w4a8-gemv-band-v1` fast-forwarded into `gfx90a` in the `vllm-gfx90a`
  worktree (clean tree, on that branch): `31d37813d0 → bea916c073`, then
  `→ 8eebdde264` (the report commit), each pushed over SSH (the https token has
  no `workflow` scope): `git@github.com:aviallon/vllm.git`;
* between those pushes another session merged `w4a8-linear-gate-v1` into
  `gfx90a` (`a2a9cedce8`, dense-linear gate + LM-head LLMM1 dispatch fix, none
  of this branch's files touched). The remaining two commits were rebased onto
  that tip (`10968b5046`, `9bb830778a`) and fast-forwarded in, and pushed as
  `a2a9cedce8..9bb830778a`. The doc-only commits of this report follow
  `9bb830778a`, so the branch tip moves after them; the commits to read are
  `e31a4897` (band), `7ad37d6a` (build gate), `8eebdde264` (sessions + report),
  `10968b5046`/`9bb830778a` (tooling + review fixes).
* every commit is GPG-signed (`%G? = G`) and carries
  `Assisted-by: deepseek/deepseek-v4.1-flash-1017`.

## 5. Serving benchmark — aiperf, three forms, both arms

Protocol: one pod-local server per form-mode (`http://127.0.0.1:8123` inside
the session pod), TP=2 on 2×MI210, the operator's approved flag set verbatim
(no `--max-model-len`, `--max-num-seqs 128`, `--async-scheduling`,
`--enable-prefix-caching`, `--seed 42`, `--generation-config=auto`,
`--gpu-memory-utilization 0.95`, `--max-num-batched-tokens 4096`,
`--optimization-level 3`, `-cc.cudagraph_mode=FULL_DECODE_ONLY`,
`--max-cudagraph-capture-size 256`, `-cc.pass_config.fuse_norm_quant=True`,
`--performance-mode interactivity` for F1/F2 and `throughput` for F3); no
`--enforce-eager`, no `--quantization`, no `--moe-backend`. Env
`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`, `HSA_ENABLE_IPC_MODE_LEGACY=0`,
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, `PYTHONDONTWRITEBYTECODE=1`.
Client `aiperf==0.14.0`, installed in-pod, `--endpoint-type completions`,
`--tokenizer-trust-remote-code`, `--use-server-token-count`,
`--random-seed 1234`.

Both arms run **the same image** (`justai126`), so the only difference is the
checkpoint: W4A8 `/srv/models/Qwen4-35B-A3B-W4A8` (V5 packed layout, `int4`
MoE = `Gfx90aW4A8Int8Experts` × 40 layers) vs the BF16 anchor
`/srv/models/Qwen4-35B-A3B`. Tokenizer files are byte-identical across the two
checkpoints (`tokenizer_config.json` `905ca410…`, `tokenization_qwen4.py`
`ce4252e2…`, `tiktoken.model` `0962a705…`).

Sessions, interleaved by arm so clock drift cannot favour one:
`w4a8-m4-band-e2e-w4a8-11` (pass 1), `-bf16-12` (pass 1), `-w4a8-13` (pass 2),
`-bf16-14` (pass 2). `rocm-smi` before load, after each load, after the forms,
and a 5 s sampler for the whole run; the two arms report the same clock levels
(`sclk` level 1 / `mclk` level 3) in all four sessions.

### 5.1 Ratios, W4A8 ÷ BF16

| form | metric (p50) | BF16 p1 | W4A8 p1 | **ratio p1** | BF16 p2 | W4A8 p2 | **ratio p2** |
|---|---|---|---|---|---|---|---|
| **F1** c=1, isl 1024 / osl 512, 4 req | tok/s/user | 101.86 | 88.32 | **0.867×** | 100.79 | 88.56 | **0.879×** |
| | ITL ms | 9.82 | 11.32 | 1.153× (worse) | 9.92 | 11.29 | 1.138× |
| | TTFT ms | 192.7 | 165.0 | 0.856× | 190.1 | 175.0 | 0.921× |
| **F2a** c=8, isl 1024 / osl 256 | tok/s/user | 41.10 | 42.83 | **1.042×** | 40.00 | 42.47 | **1.062×** |
| | ITL ms | 24.33 | 23.35 | 0.960× (better) | 25.00 | 23.54 | 0.942× |
| **F2b** c=32, isl 1024 / osl 256 | tok/s/user | 26.30 | 26.99 | **1.027×** | 26.43 | 26.74 | **1.012×** |
| | ITL ms | 38.03 | 37.04 | 0.974× (better) | 37.84 | 37.40 | 0.988× |
| **F3** c=1 prefill, isl 734 003 / osl 64 | prefill tok/s (= isl/TTFT) | 7361 | 7074 | **0.961×** | 7378 | 6975 | **0.945×** |
| | TTFT s | 99.71 | 103.76 | 1.041× (worse) | 99.49 | 105.23 | 1.058× |

Request error rate 0.0 % in every cell of every arm; `form_failed=0` and
`ARM … DONE` in all four session logs.

Reproducibility inside an arm (the two passes of the same checkpoint, per-user
p50): W4A8 88.32/88.56 (0.3 %), 42.83/42.47 (0.8 %), 26.99/26.74 (0.9 %),
7074/6975 (1.4 %); BF16 101.86/100.79 (1.1 %), 41.10/40.00 (2.7 %),
26.30/26.43 (0.5 %), 7361/7378 (0.2 %). F2a is the one cell whose own spread
(2.7 % on the BF16 arm) is as large as the W4A8/BF16 difference.

Aggregate output throughput (per run, not per user): F2a BF16 288.1/295.0 vs
W4A8 305.9/304.5, F2b BF16 751.5/767.1 vs W4A8 779.3/768.7, F1 BF16 98.2/96.4
vs W4A8 85.9/85.9. Read the per-user p50, as the wave-12 report does: the c=32
aggregate of a single pass carries a tail.

**KV cache** (same `--gpu-memory-utilization 0.95`, same context, both passes
identical within a mode): in `interactivity` BF16 1 622 770 tokens (1.55×
concurrency for 1 M-token requests) vs W4A8 3 661 966 (3.49×) — **2.26×**; in
`throughput` BF16 1 642 089 (1.57×) vs W4A8 3 678 065 (3.51×) — **2.24×**. So
the int4 checkpoint holds ~2.25× more KV, i.e. 2.25× more concurrent 1 M-token
requests. This is a property of the weights, not of the MoE kernel, and it is
unchanged from wave-12's 2.27×.

### 5.2 What the widening does and does not change in these numbers

* **The three standard forms exercise M=2…4 only transiently.** In steady
  state `--concurrency 1` gives M=1 and `--concurrency 8/32` give M=8/32, so the
  F1…F3 cells above run, step for step, the paths they ran before the widening:
  M=1 through the GEMV (already shipped by wave 15) and M≥8 through the GEMM.
  The widened band is hit only where the batch ramps or drains (staggered
  request arrival and teardown at c=8/c=32), so its effect is inside these
  numbers but not measurable from them. The ratios therefore measure **the
  GEMV band's serving effect versus BF16** — which is the question this
  campaign exists to answer — and not the M=2…4 widening. A
  `--concurrency 2,3,4` sweep is the form that would isolate the widening, and
  it is not one of the three mandatory forms.
* Against the wave-12 anchor (same flags, same node, same harness) the c=1
  ratio moves from **0.811–0.813×** to **0.867–0.879×** (ITL 12.12 → 11.29–11.32
  ms), c=8 from **1.036–1.042×** to **1.042–1.062×**, c=32 from
  **1.012–1.018×** to **1.012–1.027×**, prefill from **0.927–0.969×** to
  **0.945–0.961×**. c=8/c=32/prefill are parity within the noise floor the
  wave-12 report states (±3–4 % cross-session, F3 the noisiest form).
  **The c=1 gain (0.811 → 0.87, +7 %) is attributed to the sequence
  wave-12 kernel → wave-15 kernel + GEMV band, and NOT verified as such**: the
  two campaigns are different images on different days, and this campaign's F1
  also runs 4 measured requests against wave-12's 8, so a protocol difference
  is confounded with the kernel. The in-image discriminator would be
  `MOE_GEMV_M1=0` in one arm of the new image; it was not run.
* The remaining c=1 penalty (0.87×) is the known one: at M=1 the W4A8 kernel is
  fast (27–28 µs/layer) but the op also copies `x` to fp32, allocates a
  workspace and copies `out_f32` back, and the MoE is a small share of a decode
  step (wave-12 report §3). This measurement does not decompose that, and no
  claim is made about it.

## 6. Findings (harness defects, written down rather than papered over)

1. **The shared gpu-test renderer cannot mount a host path.** Submitting the
   E2E session through `aragorn/scripts/gpu-test-session.sh` silently dropped
   the `host_mounts` key, so `/srv/models` was invisible and the session died
   in 20 s with `FATAL: …/config.json absent (host_mounts not applied)`
   (`gpu-test-w4a8-m4-band-e2e-w4a8-7`). The wave-12 tree already carries a
   local renderer copy with the key; this campaign now has its own
   (`tools/w4a8-m4-band/gpu-test/`).
2. **A session that dies in 20 s leaves nothing.** The wave-12 session template
   leaves `ttl_seconds_after_finished` at 0, so the Job and its pod log were
   deleted immediately after the failure. The cause was recovered only because
   `/results` is a hostPath on the node. The local generator now sets
   `ttl_seconds_after_finished = 3600`.
3. **A grep through a pipe swallows a harness refusal.** The first pass of the
   artifact session ran the checksum cells at E=4/topk=8, which the harness
   rejects (`need 1 <= topk <= E <= 1024`, exit 2) on one stderr line that the
   `| grep` filter dropped, leaving an empty cell. The second pass writes the
   raw output to a file first and greps the file, with E=16.
4. **A dropped API tunnel looks exactly like a deleted Job.** `kubeconfig.yaml`
   points at `127.0.0.1:16443`, a local forward that was down for a few
   minutes; `kubectl get jobs` then returns nothing at all, and a running
   session appears to have been deleted. Two readings of "the job is gone"
   in this session were this, not a deletion — the pod was alive and writing
   its log the whole time. Monitoring now goes through this session's own
   `port_forward_ssh` tunnel.
5. **A wave-15 comment in the wrapper described the wrong band.** It said the
   band was "gated exactly as the harness gates it", which stopped being true
   the moment the wrapper shipped `M <= 4` while the harness's `main()` still
   defaults to `M == 1`. Both kernel bodies are M-generic, so nothing was
   wrong at runtime, but a future A/B of "the shipped rule" run through the
   harness would measure the narrower band. The comment now says which band is
   which (a comment-only edit, so the compiled code — and the `__LINE__` the
   error macro prints — is unchanged).
6. **Stale `M=1` wording left in the packaged tree.**
   `vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py`
   (`since wave 14 the M=1 row … runs the dedicated streaming GEMV`) and
   `tests/quantization/test_w4a8_int8_gfx90a_seam.py` (`the M=1 GEMV decodes
   with the same moe_dq4`) remain literally true but no longer describe the
   whole band. Not edited here on purpose: `vllm/` is packaged into the wheel,
   so touching it would break the image's provenance for a comment. Fix with
   the next rebuild, not before.

## 7. Delivery state

| item | state |
|---|---|
| band | `csrc/rocm/moe_w4a8_gfx90a.cu`: `(M <= 4) && (total <= 32)`, commit `e31a4897` |
| build gate | `Dockerfile.wave12` pins that expression: gate 1b in the build that ran (`7ad37d6a`), split out as gate 1c afterwards (`9bb830778a`) |
| merge | on `gfx90a`, pushed to `git@github.com:aviallon/vllm.git`: band `e31a4897`, band build gate `7ad37d6a`, sessions + report `8eebdde264`, tooling + review fixes `10968b5046`/`9bb830778a` |
| image to USE | `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-7ad37d6a2e-justai126@sha256:72bc22346bfeb21a2544d5def1cec5fd71b545d6462ce54fd1e2d4ce7c880e65` |
| image NOT to use | `justai122` (cannot import) and, for this band, `justai124`/`justai125` (they ship `M == 1`) — all three untouched |
| sessions | `w4a8-m4-band-{art-1,art-2,seam-2,e2e-w4a8-11,e2e-bf16-12,e2e-w4a8-13,e2e-bf16-14}`, all `done`; evidence in `~/.local/share/w4a8-m4-band-evidence/` and on the node under `/srv/gpu-test-sessions/` |
| specs | the generators, the specs actually submitted and the report are all in `tools/w4a8-m4-band/` (the artifact spec carries the kernel xz+base64, which is why it is 121 KB) |

## 8. Glossary

* **W4A8** — int4 weights, int8 activations, per-128-group scales.
* **GEMV / GEMM** — the two MoE weight-streaming kernels: a matrix-vector
  kernel (one row at a time) and a tiled matrix-matrix kernel (many rows per
  block, weights staged once).
* **M** — tokens in one MoE call, i.e. the batch the layer sees in one step.
* **topk / total (slots)** — each token routes to `topk` experts, so a call of
  M tokens produces `M·topk` expert-slots to compute.
* **band** — the dispatch condition that selects GEMV instead of GEMM.
* **BM, MODE, WAVES, BK, BN** — the GEMM's tile and pipeline parameters.
* **GMAX** — the GEMV's weight-stream batch depth (a kernel template arg).
* **V5** — the packed-weight layout the loader emits by default (id 4, 512 B
  padding); V1/V2 are the older layouts and are never overwritten.
* **TP=2** — tensor parallelism across two GPUs.
* **isl / osl** — input and output sequence length.
* **TTFT / ITL** — time to first token, inter-token latency.
* **p50** — median, the per-request statistic aiperf reports.
* **F1 / F2 / F3** — the three benchmark forms: single stream, concurrent, and
  one long prefill.
* **DRA / Kueue / gpu-test** — Kubernetes device-claim allocation, the queue
  that arbitrates the 8 GPUs, and the queue name.
