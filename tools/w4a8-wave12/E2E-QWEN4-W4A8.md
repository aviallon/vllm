# E2E-QWEN4-W4A8 — does the wave-12 kernel's gain reach serving?

Operator directive (2026-12-10): « un test d'intégration dans vLLM avec le
modèle complet (le benchmark E2E) et une fusion dans la branche principale ».
The question this file answers is the only one that matters for the merge:

> The wave-12 W4A8 kernel beats the BF16 Triton MoE chain by 1.47–1.71× at
> M ≥ 8 **at kernel level**. The previous end-to-end measurement (sub-360, wave-5
> kernel) found W4A8 *slower* in every serving form (0.83× at c=1). Is the
> serving verdict different now?

**Short answer: no, not materially.** The kernel's 1.5–1.7× becomes **+3.6 %**
at c=8 and **+1.8 %** at c=32, and the c=1 penalty is unchanged (0.81×). Details,
method and what would change it are below.

## 1. What was served, and where the numbers come from

| item | value |
|---|---|
| image | `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-987685cbd8-justai124@sha256:1957b55fc0e9137c126e2b1d459fed3e6999f44aa7629f8176bcc9c4d8b7ab2b` |
| wheel | `vllm 0.31.1rc0+987685cbd8` (branch `w4a8-vendor-v1` @ `987685cbd8`) |
| kernel in the image | wave-12 vendored `moe_w4a8_gfx90a_kernel.hip`, sha256 `2168d5db…`, gated in the build |
| packed-weight layout | **V5** (loader default: `wlayout` id 4, pad 512 B) — the layout the wave-12 tables were measured on |
| GPUs | 2× AMD Instinct MI210 `gfx90a:sramecc+:xnack-`, TP=2 (exclusive DRA claim, same NUMA) |
| W4A8 checkpoint | `/srv/models/Qwen4-35B-A3B-W4A8` (33 shards, 77 GiB, int4 group-128 codes as int8 + fp32 scales) |
| BF16 checkpoint | `/srv/models/Qwen4-35B-A3B` (33 shards, 106 GiB) |
| tokenizer | byte-identical across arms (`tokenizer_config.json`, `tokenization_qwen4.py`, `tiktoken.model` sha256s equal) |
| served surface | the **pod-local server** (`http://127.0.0.1:8123` inside the session pod) — the serving engine behind the API, *not* the public gateway and not a Service object |
| client | `aiperf==0.14.0`, installed in-pod (the sub-360 method), `--use-server-token-count`, `--random-seed 1234` |
| clocks | **not locked** (`lock_clocks=false`): a `rocm-smi` snapshot before load, after each load, after the forms, plus a 5 s sampler for the whole run (`/results/gpu-sample.txt`) |
| session specs | `tools/w4a8-wave12/gpu-test/sessions/` (one session per arm per pass) |

Serve flags (operator's approved set, verbatim from the sub-360 `speed-f3-1`
session, `--performance-mode` per form as directed):

```
--tensor-parallel-size 2 --trust-remote-code --served-model-name qwen4-speed
--port 8123 --max-num-seqs 128 --async-scheduling --enable-prefix-caching
--seed 42 --generation-config=auto --gpu-memory-utilization 0.95
--max-num-batched-tokens 4096 --optimization-level 3
-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256
-cc.pass_config.fuse_norm_quant=True
--performance-mode interactivity (F1/F2)  |  throughput (F3)
```

No `--enforce-eager`, no `--max-model-len` (it resolves to the checkpoint's
1 048 576). Env: `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`,
`HSA_ENABLE_IPC_MODE_LEGACY=0`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`.

## 2. The three forms

Identical in both arms except the checkpoint. Two passes per arm, except where
noted; `p50` is the per-request statistic aiperf reports.

| form | metric | BF16 p1 | W4A8 p1 | **ratio p1** | BF16 p2 | W4A8 p2 | **ratio p2** |
|---|---|---|---|---|---|---|---|
| **F1** c=1, isl 1024 / osl 512 | tok/s/user (p50) | 101.75 | 82.53 | **0.811×** | 101.43 | 82.45 | **0.813×** |
| | ITL ms (p50) | 9.83 | 12.12 | 1.233× (worse) | 9.86 | 12.13 | 1.230× |
| | TTFT ms (p50) | 190.6 | 182.5 | 0.957× | 199.6 | 177.0 | 0.887× |
| **F2a** c=8, isl 1024 / osl 256 | tok/s/user (p50) | 40.68 | 42.15 | **1.036×** | 40.22 | 41.90 | **1.042×** |
| | ITL ms (p50) | 24.58 | 23.73 | 0.965× (better) | 24.87 | 23.87 | 0.960× |
| **F2b** c=32, isl 1024 / osl 256 | tok/s/user (p50) | 26.08 | 26.56 | **1.018×** | 26.31 | 26.62 | **1.012×** |
| | ITL ms (p50) | 38.34 | 37.65 | 0.982× (better) | 38.01 | 37.57 | 0.988× |
| **F3** c=1 prefill, isl 734 003 / osl 64 | prefill tok/s (= isl/TTFT) | 6556 | 6074 | **0.927×** | 7528 | 7297 | **0.969×** |
| | TTFT s (p50) | 111.95 | 120.84 | 1.079× (worse) | 97.50 | 100.59 | 1.032× |

Two passes agree to within 0.5 % on F1/F2 (0.811/0.813, 1.036/1.042,
1.018/1.012), which is the reproducible part of the measurement. F3 disagrees
with itself by 4 % between passes (0.927 vs 0.969) — prefill on this node is the
noisy form, see §6.

Aggregate output throughput (not per user) tells the same story once the tail
is removed: F2a BF16 293.3/290.1 vs W4A8 308.1/303.3 tok/s (1.05×/1.05×), F2b
BF16 756.5/763.9 vs W4A8 667.7/**768.0** tok/s. The pass-1 c=32 aggregate
(0.88×) does NOT reproduce: that run carried a tail (ITL p99 65.5 ms against
the BF16 arm's 41.1) that pass 2 does not have (W4A8 p99 40.5 vs BF16 40.9).
The per-user p50 is the stable metric at c=32; the aggregate of one pass is
not.

Request error rate is 0.0 % in every cell of every arm.

**KV cache** (same `--gpu-memory-utilization 0.95`, same context): BF16
1 622 770 tokens (1.55× concurrency for 1 M) vs W4A8 3 678 065 tokens (3.51×) —
**2.27× more KV**, i.e. 2.3× more concurrent 1 M-token requests, or the same
concurrency at a much lower memory footprint. This is the real, uncontested gain
of the int4 weights, and it is unchanged from the wave-5 measurement (2.26×).

### 2.1 Against the wave-5 anchor (sub-360, same flags, same node)

| form | sub-360 (wave-5) | wave-12 | delta |
|---|---|---|---|
| F1 c=1 tok/s/user | 82.63 (BF16 100.07 → 0.826×) | 82.5 (BF16 101.75 → 0.811×) | unchanged |
| F2 c=8 tok/s/user | 41.00 (BF16 40.72 → 0.876×\*) | 42.0 (BF16 40.7 → 1.036×) | +3.6 % over BF16, was −12 % |
| F2 c=32 tok/s/user | 26.16 (BF16 26.40 → 0.991×) | 26.6 (BF16 26.1 → 1.018×) | +1.8 % over BF16, was −1 % |
| F3 prefill tok/s | 8492 (BF16 9086 → 0.906×, isl 131 072) | 6074–7297 (BF16 6556, isl 734 003) | not comparable (different isl) |

\* sub-360's c=8 averages carry a 56 ms p99 tail; its p50 was 40.72 vs 41.00, i.e.
parity. The wave-12 arm's c=8 p50 (42.15, 41.90) is above the BF16 arm's
(40.68) in both passes.

So the integration *is* an improvement over wave-5 — W4A8 goes from "loses at
every concurrency" to "parity-or-better at c ≥ 8" — but the improvement is a few
percent, not the 1.5–1.7× the kernel table shows.

## 3. Why the kernel gain does not reach the end-to-end step

Three measurements, not a hypothesis:

1. **At c=1 the kernel itself is SLOWER than BF16, not faster.** The wave-12
   table reads M=1: BF16 38.0 µs vs W4A8 52.0 µs (0.73×). The MoE is a small
   share of a decode step, so this alone does not explain 0.81× — but it means
   the c=1 form cannot improve from the kernel at all, and any per-call overhead
   in the W4A8 op is pure loss there.
2. **At c=32 the kernel saves ~6.8 ms per step on paper, and the step gains
   0.7 ms.** Kernel-level at M=32: BF16 416.5 µs vs W4A8 245.1 µs, × 40 MoE
   layers = 16.7 ms vs 9.8 ms. Measured ITL at c=32: BF16 38.34 ms vs W4A8
   37.65 ms — a 0.69 ms difference, an order of magnitude smaller than the paper
   saving. Either the MoE's share of the step is much smaller than the layer
   table suggests at this batch, or the W4A8 op's non-kernel work (see 3) eats
   it. Both are testable and neither is tested here; that is the next question,
   not a conclusion.
3. **The W4A8 op is not only the kernel.** Per call the wrapper copies `x` to
   fp32, allocates a workspace, allocates `out_f32 [M,K]`, and copies the result
   back to bf16; the kernel then quantizes activations per token and round-trips
   the int8 intermediate. At M=1..32 those are tens of microseconds per layer
   that the BF16 path does not pay. The campaign's kernel table measures the
   device kernels alone (graph replay, locked clocks); the serving path does
   not.

What this means for the M=1 front: the c=1 form is not waiting on the MoE kernel
alone, and a faster M=1 kernel will move 0.81× only as far as the MoE's share
allows. Both effects need to be measured, not assumed.

## 4. The functional gates (this is what authorises the merge)

| gate | evidence |
|---|---|
| the image carries the wave-12 kernel | build gate: sha256 `2168d5db…` of the vendored file, `w_off_padded`, `#define W_V5_PAD 512`, `wlayout/wpad` arguments |
| the installed op can read V5 | GPU-less identity gate: schema `moe_w4a8_moe_gfx90a(…, int topk, int weight_layout, int wpad)`, loader default `('v5', 4, 512)`, V5 buffer sizes `+0.78 % / +6.25 %` as documented |
| the runtime really uses the seam | serve log: `moe | 40 | Gfx90aW4A8Int8Experts [w=int4, a=none]`; oracle `GFX90A_HIP` |
| the V5 buffer is the one the kernel reads | greedy smoke, W4A8: `The capital of France is` → ` Paris. The capital of Spain is Madrid. The capital of Germany is Berlin. …` (three independent launches, both passes) |
| the SEPARATE pipeline (BM=64, MODE 2) is coherent | deep smoke, 6 214-token prompt (chunked at 4 096, so the separate path runs): W4A8 answers `391.` to `what is 17*23?` (`DEEP_391_PRESENT: True`); BF16 answers `391.` |
| a 1 M-class prefill is coherent and does not fault | F3 sends **one 734 003-token prompt** (70 % of the resolved 1 048 576), output 64 tokens, 0 % error, in both arms and both passes |
| no crash, no OOM, no fault | 4 sessions, 8 serve launches, `grep -iE "traceback\|error\|fault"` on the four `serve-*.log` files: only the benign `torchcodec` import notice; `hipGetLastError` never fired |
| the numerics are not silently wrong | the two arms produce the same answers to the same greedy prompts, and the deep smoke's 391 is a right answer produced by the int4 path |

The numeric gate of the kernel repo (`verify_numeric_bf16.py`) is a kernel
artifact and was not re-run here; what is proven here is that the *integrated*
model generates coherently through the V5 buffer and through both MoE pipelines.

## 5. Method defects found, and what they cost

1. **The shared gpu-test renderer cannot mount a host path**, so a session pod
   is blind to `/srv/models` — yet the sub-360 serving sessions clearly read it.
   This work carries a local copy of the renderer with a `host_mounts` key
   (`tools/w4a8-wave12/gpu-test/`, no edit to the shared repo, which holds other
   people's in-flight work). The first probe session proved the mount
   (`/srv/models` visible read-only, both checkpoints listed, write refused).
2. **The gpu-test ClusterQueue is 32 cpu / 128 GiB for the whole cohort** and
   every pod carries 50 m / 128 MiB of overhead, so one co-tenant session (the
   M=1 front, 8 cpu / 32 GiB) leaves ~22 cpu / ~94 GiB. A 24 cpu / 120 GiB
   request sat `Suspended` with a Kueue message naming exactly that arithmetic;
   the sessions were resubmitted at 22 cpu / 94 GiB and admitted immediately.
3. **The first image built was unusable and the gate said so**: the nightly base
   carries neither `orjson` nor the fork's pins, and `--no-deps` cannot add
   them, so `vllm serve` died at import (`ModuleNotFoundError: orjson`) *after*
   the wheel had installed cleanly. Fixed forward with the operator's F6 pins
   (`orjson==3.13.0`, `tilelang==0.1.15`) plus a build-time import check.
4. **The first deep-smoke probe was a harness bug**, not a model finding: the
   `\n` of a Python string literal was interpreted by the generator and emitted
   as a real newline, so the probe died with `SyntaxError`. The W4A8 pass-1
   session therefore has no 6k-token probe; pass 2 does (`391.`, above), and the
   734 003-token F3 of pass 1 covers the same MoE path far more heavily.
5. **A stray `kubectl exec` probe was fired into the engine during the W4A8
   pass-1 F3 window.** It never reached the server (no `POST /v1/completions`
   in the access log, no abort entry), so the measurement stands — but it was a
   mistake, and it is recorded rather than quietly dropped.

## 6. What the numbers are worth (limits, not conclusions)

- **Co-tenant load, established from the CLUSTER, not from the pod.** The M=1
  kernel front (`gpu-test-opt-m1-s1..s7`) held 2 of the node's 8 GPUs, in the
  same ClusterQueue, for most of these runs — it was `Running` in every `kubectl
  get jobs` taken while my sessions ran. The in-pod `rocm-smi` sampler CANNOT see
  it: the DRA claim gives the pod only its two render nodes, so
  `/results/gpu-sample.txt` covers our 2 cards (mean use 31–35 % across the
  session) and nothing else. Both arms ran under the same background load in the
  same window, which is what makes the *ratios* meaningful; the absolute numbers
  are a labelled upper bound (slower than an idle node).
- **Clocks are not locked** (they are not lockable in-session), so cross-session
  drift of ±3–4 % applies, as the campaign measured. The c=8 and c=32 gains
  (+3.6 %, +1.8 %) sit at that noise floor and are reported as "parity or
  slightly better", not as a win.
- **F3 (prefill) is the noisiest form**: the same W4A8 arm read 120.8 s and
  100.6 s TTFT in two passes (20 % spread, i.e. the co-tenant), and the two
  campaigns used different prompt lengths (131 072 vs 734 003). No cross-arm
  prefill claim is made from one pass.
- **One pass per form per arm except where noted**; sub-360 kept 2–3 passes for
  c=1/c=8 and discarded the first. Here both passes are reported.
- **Small batches only.** Nothing here speaks to c ≥ 64, to long-context decode
  throughput, or to the prefill path above 32 768-token batches (BM=64/MODE 2).
- **Not measured**: the op's own overhead broken down per stage (x→fp32 copy,
  workspace, out_f32→bf16) and the MoE's real share of the step. Both are named
  in §3 as the next measurement, not answered here.

## 7. Second pass

Both arms were re-run (sessions `…-w4a8-p2` and `…-bf16-p2`, same image, same
spec, `forms=f1,f2,f0,f3`) to separate drift from signal, and to add the
6 214-token deep-smoke probe that a harness bug had cost the W4A8 pass 1. Its
numbers are in §2's p2 columns. The two W4A8 passes agree with each other to
0.1–0.6 % on every F1/F2 metric, and the two BF16 passes to 0.4–1.1 %: the
c=1 penalty (0.81×) and the c=8/c=32 parity-plus (+3.6–4.2 %, +1.2–1.8 %) are
reproducible, F3 is not (§6).

## 8. Merge decision

The operator's gate: « si le E2E révèle W4A8 cassé (plantage, générations
incohérentes) ou bien pire que BF16 de façon inacceptable, NE FUSIONNE PAS ».

Against that gate:

- **Not broken.** 4 sessions, 8 `vllm serve` launches, no crash, no fault, no
  OOM; 0 % request error in all 12 measured cells; the int4 path answers
  correctly at 1-token and at 6 214-token prompts; a 734 003-token prefill
  completes in both passes (§4). The seam is dispatched
  (`Gfx90aW4A8Int8Experts`) and the V5 buffer is the one the kernel reads
  (coherent `Paris` from three separate launches).
- **Not worse in an unacceptable way.** c=8 is **+3.6…+4.2 %** and c=32 is
  **+1.2…+1.8 %** over BF16 — i.e. W4A8 is now *at least* as fast as BF16 in the
  concurrent forms, where with the wave-5 kernel it was 12 % slower at c=8.
  Prefill is 0.93–0.97× (noise). The single regression is **c=1 at 0.81×**
  (ITL 12.13 vs 9.86 ms), which is the pre-existing trade-off the wave-5
  measurement had already documented (0.826×) and which the M=1 kernel front
  exists to fix; it is unchanged by this work, so the merge neither creates nor
  worsens it.
- **And it buys something the BF16 arm cannot**: 3 678 065 KV tokens vs
  1 622 770 (**2.27×**), i.e. 3.5× concurrency at 1 M-token requests instead of
  1.55×.

**Decision: merge**, on the operator's authorisation, with the wave-5→wave-12
improvement (c=8 from 0.876× to 1.04×, c=32 from 0.991× to 1.015×) recorded as
the reason — and with §3's open question named as the follow-up: the serving gain
is a few percent *because* the MoE is a small share of the step at these batches
and the W4A8 op carries per-call overhead the kernel table does not price. Until
that is decomposed, no further MoE-kernel work should be justified by the kernel
table alone.

## 9. Delivery state

| item | state |
|---|---|
| integration | branch `w4a8-vendor-v1`, merged into `gfx90a` (fast-forward, no new merge commit; the 8 commits are GPG-signed) and pushed to `git@github.com:aviallon/vllm.git` |
| wheel | `vllm 0.31.1rc0+987685cbd8` from `gfx90a`-lineage tree `987685cbd8` |
| image to USE | `v0.31.1rc0-987685cbd8-justai124@sha256:1957b55fc0e9137c126e2b1d459fed3e6999f44aa7629f8176bcc9c4d8b7ab2b` (also tagged `w4a8-wave12-e2e-987685cbd8`) |
| image NOT to use | `v0.31.1rc0-c8af9ecc87-justai122` (also `w4a8-wave12-e2e-c8af9ecc87`) — same kernel and layout, but built before the `orjson`/`tilelang` pins: `vllm serve` cannot import it. Its wheel is otherwise identical; it is left in the registry only because deleting a tag is the operator's call, and it must be treated as superseded |
| sessions | `w4a8-e2e-{w4a8-4,w4a8-p2,bf16-1,bf16-p2}` — all `done`, claims deleted, results on the node under `/srv/gpu-test-sessions/` and copied to `~/.local/share/w4a8-e2e-evidence/` |
| regression gate for a future kernel | serve once with `VLLM_W4A8_WEIGHT_LAYOUT=v1` and once with the default `v5`: a wrong layout is silent numeric nonsense, so the gate is the greedy `Paris` probe, not the throughput |
