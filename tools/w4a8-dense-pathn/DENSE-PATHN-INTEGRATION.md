# Path N in the dense-linear dispatcher — integration record

Branch `dense-pathn-integration-v1` → `gfx90a`. Every number below is quoted
from the session log named beside it, archived under
`tools/w4a8-dense-pathn/evidence-*/`.

The kernel is not mine and is not modified: it is `kernel/dense_gemm_bf16.hip`
from `w4a8-moe-gfx90a` branch `dense-mfma-nopad-v1` (the five commits on
`a1d5692`), vendored byte for byte, and `DENSE-MFMA-NOPAD-REPORT.md` is the
measurement this integration exists to collect on.

## 1. What was vendored

| | |
|---|---|
| source | `w4a8-moe-gfx90a` branch `dense-mfma-nopad-v1` @ `a1d5692` + `a1c1e56` `6255436` `c4e657f` `a492be5` `cba94e6` |
| file | `kernel/dense_gemm_bf16.hip` (1923 lines) |
| sha256 | `e7b39c00c4b469dd49fc4a34bbf60f1186ad57966a462ba11ea5f1ca765f8c4d` |
| landed as | `csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip` (verbatim; the copy's sha256 is the same number, re-checked by the image build — `path-N kernel gates OK (sha256 + dense_gemm_n_kernel + the measured plan table)`) |

One structural change was made **to the wrapper, not the file**: the harness
carries a global `main()`, and this extension already includes a second vendored
campaign kernel whose harness carries one too (`moe_w4a8_gfx90a_kernel.hip`,
from the BM=1 wave). Two global entry points is a link error —

```
ld.lld: error: duplicate symbol: main
>>> defined at CMakeFiles/_rocm_C_w4a8.dir/csrc/rocm/moe_w4a8_gfx90a.hip.o
>>>            CMakeFiles/_rocm_C_dense_gemm.dir/csrc/rocm/dense_gemm_bf16_gfx90a.hip.o:...
```

— so the wrapper renames the symbol for the duration of the include
(`#define main dense_gemm_bf16_standalone_main`), which leaves the file bytes
untouched and only affects a symbol nothing in the wheel can call. Proven on the
object file, not assumed: `nm` on the compiled TU shows
`T dense_gemm_bf16_standalone_main(int, char**)` and no second `T main`.

## 2. The dispatch

### 2.1 Where

`vllm/model_executor/layers/utils.py`, `rocm_unquantized_gemm_impl` — the
function the model's dense linears actually go through
(`dispatch_unquantized_gemm` selects it for every ROCm build). The path-N block
sits **ahead of the whole GEMM fall-through** (aiter triton gemm, swmmac,
wvSplitK, LLMM1, the unit-output reduction, tgemm, `F.linear`) and **behind** only
the gfx950 skinny path, which is n ≥ 10 and a different arch. So what path N
replaces is unambiguous: the fall-through that §3 of the gate report measured at
67–918 GB/s from n = 6.

```
if (envs.VLLM_ROCM_DENSE_GEMM_PATH_N and on_gfx90a() and bias is None
        and bf16 x and bf16 weight and weight is contiguous and (m, k) in the table):
    if 6 <= n <= 8: -> ops.dense_gemm_bf16_gfx90a(x_view, weight)
    else:           -> size the split-K workspace once, then the shipped path
```

### 2.2 The rule is the measured table

`_PATH_N_SHAPES` is `DENSE-MFMA-NOPAD-REPORT.md` §1.4's fourteen families minus
§6's three exclusions — eleven `(weight.shape[0], weight.shape[1])` pairs:

| routed | family | | not routed | why |
|---|---|---|---|---|
| `(272, 8192)` | `hc.inject` | | `(124160, 2048)` `lm_head` | 19 % of the step's bytes, 1.04× slower |
| `(8192, 256)` | `hc.up` | | `(10240, 2048)` `ple.kv_proj` | 1.04–1.05× slower at every n |
| `(256, 2048)` | `mlp.gate` | | `(256, 8192)` `mixer.down` | 1.02–1.10× slower |
| `(1, 2048)` | `shared_expert_gate` | | | |
| `(512, 2048)` | `shared_expert.gate_up` | | | |
| `(2048, 256)` | `shared_expert.down` | | | |
| `(6144, 2048)` | `gdn.in_proj_qkvz` | | | |
| `(32, 2048)` | `gdn.in_proj_ba` | | | |
| `(2048, 2048)` | `out_proj` | | | |
| `(4608, 2048)` | `qsa.qkv_proj` | | | |
| `(640, 2048)` | `qsa.index_qk_proj` | | | |

The band is n = 6, 7, 8 — the only token counts the campaign measured. An
unlisted shape keeps the shipped path, which is why the table is a rule and not
an inference: a shape nobody measured is a shape nobody has a number for.

`VLLM_ROCM_DENSE_GEMM_PATH_N` defaults **OFF**, so the anchor is the shipped
dispatcher bit for bit and the A/B is one image and one env var.

### 2.3 The workspace

Path N's split-K writes partials to a scratch buffer and reduces them through a
per-row-block counter, both process-global and grown on demand by the vendored
`ensure_scratch()` (`hipMalloc` + `hipMemset`) — which is illegal inside a graph
capture. The integration therefore sizes it **before any capture**: the first
call for a routed shape whose `n` is outside the band — i.e. the profile run's
prefill — calls `dense_gemm_bf16_gfx90a_prewarm(weight, n=8)`, which runs the
kernel's own `plan_n` to compute the exact need and floors the allocation at
8 MiB (the measured table's largest routed need is ~300 kB; `lm_head`'s 3880-
workgroup plan is one of the three families that is not routed). Every path-N
call afterwards finds the buffer grown, so `ensure_scratch` is a size compare.

The kernel's own scratch protocol (zeroed once, self-resetting, one launch at a
time on one stream) is untouched, and the counter buffer is the same one.

### 2.4 Proof of use, not of enablement

`dense_gemm_bf16_gfx90a_stats()` returns `(MT, split-K, burst depth, grid)` read
straight from the vendored file's own `g_last_n*` reporting variables — the
wrapper duplicates no plan logic. §4.3 below is the `rocprofv3` kernel-name
trace, which is the doctrine's actual requirement.

## 3. The image

| | |
|---|---|
| tag | `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-42b3d6bea7-justai127` |
| descriptor tag | `w4a8-pathn-e2e-42b3d6bea7` |
| manifest digest | `sha256:b82e22547031546555d39397948b29b725f4ab9f17143a3646576384ad4f265c` |
| config digest (= local image id) | `sha256:a9130ed8d94c3f07e07750f5f6ecd32581f3f8afad3df3f2d7eeb5446df89851` |
| size | 47 layers / 16.93 GB |
| base | `docker.io/vllm/vllm-openai-rocm@sha256:94e39a6e8237e21877efb70c8a33485557c051eac892cdee425483a7f5c0257f` |
| wheel | `0.31.1rc0+42b3d6bea7` |

Built on the workstation from `42b3d6bea7` with `tools/w4a8-dense-pathn/build-pathn.sh`
(git-archive context, one-arch wheel, uninstall+install swap). The registry proof
checks that both tags resolve to the manifest above and that its sha256 is the
body the registry served. `justai126` is untouched; `justai127` had never been
used (the tag allocation loop asked the registry first).

The version string is read **inside** the image, not from the build arguments:
the identity gate prints `vllm version OK: 0.31.1rc0+42b3d6bea7`, then the three
path-N op schemas, the routing table (11 shapes, band 6..8, exclusions absent),
the switch's OFF default and the python surface — all on the installed package,
GPU-less.

Two later commits (`make_sessions.py`, `session/*.py`, this file) are harness
only: they are not packaged in the wheel, so the served runtime is byte-identical
to `42b3d6bea7`.

## 4. Gates

### 4.1 The artifact, rebuilt in-pod (`evidence-num-2/`)

* the vendored `.hip` is carried into the session as xz+base64 and its sha256 is
  checked there — `dense_gemm_bf16.hip: OK` — so what compiles is the campaign's
  file, not a copy of it;
* `hipcc -x hip --offload-arch=gfx90a -O3 -std=c++17` with the **image's own**
  hipcc (`AMD clang 23.0.0git`): `BUILD_RC=0`, 19 `nodiscard` warnings from the
  harness's `hipFree` calls, no error;
* the kernel's own `--selftest --path n` against its in-kernel fp64 reference:
  **140 cells, 0 FAIL** (14 families × n = 1,2,3,4,5,6,7,8,16,32 against the
  campaign's 6e-3 / 0.9999 / 1e-2 gates; worst cell rel 3.47e-3, worst cosine
  0.9999981), and the same 140 cells with
  `--no-scratch` — the split-K fallback, i.e. the branch that only runs when the
  workspace cannot be allocated — also **0 FAIL**.

### 4.2 The production dispatch, both arms, against fp64 (`seam-numerics.log`)

`rocm_unquantized_gemm_impl` — the function the model's linears go through — on
14 shapes × n = 4, 6, 7, 8, both arms, with `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`
(the deployment baseline):

* **cosine ≥ 0.9999981 and max|y−y_fp64|/max|y_fp64| ≤ 3.4e-3 on all 56 cells**,
  both arms. The campaign's own figure for path N is 3.2–3.6e-3 against a 1.95e-3
  bf16 store bound — reproduced here, through the vLLM seam.
* the **negative controls hold**: `lm_head`, `ple.kv_proj` and `mixer.down` are
  bit-identical between the arms at every n (they are not routed), and every
  shape is bit-identical at n = 4 (the band is real).
* the **positive direction is only counted, and it is a finding**: 23 of the 33
  routed `(shape, n)` cells change between the arms, 10 do not. Two kernels that
  are both fp32-accurate to ~1e-7 round to the same bf16 most of the time, so a
  byte comparison cannot prove path N ran — which is exactly why §4.3 exists.
  (The first version of the seam script asserted the opposite and failed on
  those 10 cells; the assertion was wrong, not the path, and it is now a count.)

### 4.3 Proof of use: the kernel name, both arms (`trace-flag{0,1}-kernel_trace.csv`)

`rocprofv3 --kernel-trace`, external, same script (`probe_once.py`: three routed
calls at n = 8 — `(2048,2048)`, `(256,2048)`, `(6144,2048)`), one variable:

| `VLLM_ROCM_DENSE_GEMM_PATH_N` | 0 | 1 |
|---|---|---|
| `dense_gemm_n_kernel<2,1,4>` | — | 1 (grid 64 × 4, i.e. gm 64, split-K 4) |
| `dense_gemm_n_kernel<1,1,4>` | — | 1 (grid 16 × 4) |
| `dense_gemm_n_kernel<2,1,8>` | — | 1 (grid 192 × 1) |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x16x64_MI16x16x1…` | 2 | — |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x32x64_MI16x16x1…` | 1 | — |
| `__amd_rocclr_fillBufferUnAligned` | 1 | 1 |
| total dispatches | 19 | 19 |

The three Tensile/hipBLASLt solutions the shipped dispatcher falls through to are
**gone**, replaced one for one by the three path-N instantiations — and the
instantiations are the plan table's: `(2048,2048)` → `(MT 2, U 4, split-K 4)`,
`(256,2048)` → `(1, 4, 4)`, `(6144,2048)` → `(2, 8, 1)`, exactly `kPlanN`'s rows.
`dense_gemm_bf16_gfx90a_stats()` reports the same plan from inside the kernel
(`[2, 4, 4, 64]` after the `(2048,2048)` call, `[2, 1, 8, 192]` after
`(6144,2048)`), and `[0, 0, 0, 0]` in the flag-0 arm, where no path-N launch
happened at all.

## 5. Serving A/B

Qwen4-35B-A3B at TP=2 on 2×MI210, one pod, both arms **back to back**, two passes
a form, `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1` in both arms, and only
`VLLM_ROCM_DENSE_GEMM_PATH_N` differing. Serve flags, aiperf pin
(`aiperf==0.14.0`), seed and forms are the campaign's `speed-f3-1` set, unchanged,
so these numbers sit beside the previous campaigns rather than beside themselves.

Clocks were **not** locked (`lock_clocks=false`, the campaign's condition); the
5 s sampler shows both cards at sclk 1700 MHz / mclk 1600 MHz through the
measurement windows, 100 % GPU use, edge temperature ≤ 71 °C, and the two arms
alternate within one pod, so they share whatever the node was doing.

### 5.1 bf16 arm (`pathn-serve-bf16-2`, 34 min)

| form | metric | anchor (flag 0) | path N (flag 1) | anchor / path N |
|---|---|---:|---:|---:|
| **F2 c=8** | out tok/s | 277.87 / 285.50 | **319.26 / 332.77** | **0.864 → 1.157×** |
| | tok/s/user | 39.26 / 39.64 | **45.86 / 45.83** | 0.860 → **+16.2 %** |
| | ITL (ms) | 25.54 / 25.26 | **21.86 / 21.84** | 1.162 → **−3.4 ms/step** |
| F1 c=1 | out tok/s | 99.24 / 99.29 | 98.58 / 98.56 | 1.007 (parity) |
| | ITL (ms) | 9.719 / 9.707 | 9.723 / 9.763 | 0.997 |
| F2 c=32 | out tok/s | 757.5 / 763.1 | 757.3 / 758.8 | 1.003 (parity) |
| F3 prefill (cold) | TTFT (s) | 99.19 | 99.46 | 0.997 (parity) |

Reading it:

* **the win is at c = 8 and only at c = 8**, which is the band: c=8 decodes with
  n = 8 tokens a rank, c=32 with n = 32 and prefill with thousands, and neither
  is routed. The two c=8 passes agree to 1.5 %, and both are 16 % above the
  anchor's two passes, which agree to 2.7 %.
* **c=1 does not regress** (0.997 on ITL, within the 1–2 % run-to-run spread of
  the form). That is the llm_head row the operator asked about: at n = 1
  `lm_head` is 19 % of the step's bytes and stays on LLMM1 — path N is not in the
  n = 1 band at all, by construction.
* **F3's second pass is not a prefill** (TTFT 2.47 s against 99.19 s): the
  prefix cache holds the prompt from pass 1. Only pass 1 is quoted, and it is
  the cold number for both arms.

The step saving is real and attributable: 3.41 ms off a 25.5 ms inter-token
latency at c = 8, i.e. 13.4 % of the decode step, against 3.2 ms of the 9.04 ms
the campaign attributed to the whole dense-GEMM replay at n = 8.

### 5.2 W4A8 arm (`pathn-serve-w4a8-3`, 34 min)

Same pod discipline, same flags, W4A8 checkpoint (77 GB) — and the same
tokenizer, byte for byte (`tokenizer_config.json` `905ca410…` in both), so the
two checkpoints decode the same text. The dense linears are bf16 in both arms of
this comparison and in both checkpoints, which is why both gain.

| form | metric | anchor (flag 0) | path N (flag 1) | anchor / path N |
|---|---|---:|---:|---:|
| **F2 c=8** | tok/s/user | 42.24 / 42.21 | **47.87 / 48.36** | 0.878 → **+14.0 %** |
| | ITL (ms) | 23.71 / 23.72 | **20.93 / 20.72** | 1.139 → **−2.8 ms/step** |
| | out tok/s | 305.5 / 305.9 | 319.2 / 345.0 | 0.921 |
| F1 c=1 | out tok/s | 86.30 / 86.03 | 87.27 / 87.08 | 0.988 |
| | ITL (ms) | 11.262 / 11.280 | 11.126 / 11.133 | 1.013 |
| F2 c=32 | out tok/s | 692.6 / 778.2 | 775.1 / 776.8 | see below |
| F3 prefill (cold) | TTFT (s) | 104.41 | 103.81 | 1.006 (parity) |

* **the c=8 row reproduces the bf16 arm's shape**: −2.8 ms on a 23.7 ms step and
  +14 % per-user throughput, from families that are bf16 in this checkpoint too.
  Two arms, two checkpoints, 13.9 % and 12.2 % off inter-token latency — the
  effect is the dense dispatcher's, not a checkpoint's.
* **c=32 is not a path-N result**: the anchor's two passes are 692.6 and 778.2
  (12 % apart, the first a straggler), while path N's are 775.1 and 776.8. Read
  against the anchor's second pass the form is at parity, which is what a band
  ending at n = 8 predicts. The ratio printed from the pair averages (0.948)
  would otherwise be read as a 5 % win that is not there.
* c=1 is 1.2 % *ahead* rather than at parity, which is inside the form's
  run-to-run spread and not a claim.
* F3's pass 2 is again a cache hit (1.79 s TTFT), so only pass 1 is quoted.

### 5.3 Greedy coherence, both arms in one pod (`evidence-coh-4/`)

8 prompts, temperature 0, 64 tokens, served twice from the same checkpoint:
**6 of 8 completions are byte-identical between the arms**, and the 2 that differ
diverge after a token that both arms agree on:

* `17 * 23 =` → both ` 391`, then the anchor writes "so 391 is divisible by 17
  and 23", path N "so 17 and 23 are factors of 391";
* "Write one sentence about the ocean:" → both open "The ocean is a vast body of
  saltwater that covers about 71% of the Earth's surface…", then the wording
  parts.

That is the expected behaviour of a reordered fp32 summation and not a defect:
the arithmetic answers (391, the primes, the capitals, both code prompts) are
identical, and the free-form prose diverges by phrasing. Bit-exactness is not a
criterion here (the campaign's, and the operator's); §4.2's fp64 comparison is
what fixes the numerics, and this battery says the model still answers the same
questions the same way.

## 6. What this does not establish, and what is left

* **n > 8 is not routed.** The campaign measured 6, 7 and 8 and nothing else; the
  dispatcher's band is those three, which is why c = 32 and prefill are at
  parity rather than gaining. Extending the band means measuring it first — the
  kernel's own `--tune-n` sweeps `(MT, U, split-K)` per n, so it is a session and
  a rule, not a guess.
* **the routing table is shape-keyed, and that is the whole rule.** A different
  model whose (M, K) collides with one of the eleven would take path N without
  anyone having measured it there. The way out is not an allowlist on model
  names; it is running `--tune-n` on that model's families.
* **no claim about another card.** The kernel is gfx90a-only by construction (the
  vendored file `#error`s on any other target).
* **the 25–30 % left on the byte-carrying families is untouched** — §5.2/§5.3 of
  the campaign report says what it would take (LDS staging with a swizzle: a
  fourth design, ~1.3 ms a step, not built).
* the `stats()` op is reporting-only; nothing in the dispatch reads it.

## 7. Merge

`gfx90a` fast-forwarded to this branch's tip and pushed over SSH (`git push
git@github.com:aviallon/vllm.git gfx90a`) — the OAuth https token has no
`workflow` scope, so https cannot push this repository.

### 7.1 The record

```
$ git log --oneline origin/gfx90a -9
5bc0432ea7 docs(w4a8): the numbers the gate actually printed, and one wrong subject
849ae13142 docs(w4a8): commit the numerics spec that actually ran
9cf5bd5264 chore(w4a8): drop a path-N spec rendered with a placeholder image
0d047a43b6 docs(w4a8): the served A/B on both checkpoints, and the greedy battery
9c7cf66369 docs(w4a8): the path-N integration record, and its first two gates
42b3d6bea7 build(w4a8): the path-N session generator
b90f04c2c0 build(w4a8): the path-N image harness and its artifact gates
f99ba367c8 perf(rocm): route the n=6..8 dense bf16 linears to path N
109301b2e5 feat(rocm): vendor the gfx90a dense bf16 MFMA kernel, path N
```

The tip at hand-over is `5bc0432ea7`; `git ls-remote origin gfx90a` returned it
and `git rev-list --left-right --count origin/gfx90a...HEAD` → `0  0` at the
moment of the push. (A `git log` transcription in a document is stale as soon as
it is written — the check to re-run is the two commands, not this block.)
`42b3d6bea7` is what the image was built from; the two commits after it touch
only `tools/w4a8-dense-pathn/` (`git diff --stat 42b3d6bea7..HEAD -- vllm csrc
cmake CMakeLists.txt setup.py requirements.txt` is empty), so the served runtime
is the one measured.

## 8. Harness notes (found the hard way, for the next campaign)

* **a payload written without its decompression step looks like a corrupt
  script.** The first numerics session wrote `base64 -d > file.py` for payloads
  that are xz+base64, so four helper scripts started with `0xfd` and every
  section after the kernel build died on `SyntaxError`. It was caught in one
  minute because the kernel checks its own sha256 *before* anything else — keep
  that ordering.
* **the two served sessions ran that pre-fix spec.** Their `identity.py` and
  `summarize.py` payloads are the only casualties (the routing evidence and every
  aiperf run are plain shell), so the A/B tables in §5 were produced by
  `session/summarize.py` **locally, from the exported JSON** fetched off the node.
  The committed `sessions/pathn-serve-*.toml` are the specs that ran, bug
  included, so the evidence directory and the spec agree.
* **rocprofv3 writes its CSVs one directory deeper than you think**
  (`<outdir>/<session>-<pod>/<pid>_kernel_trace.csv`), so the trace-grep matched
  nothing on the first run; the traces were recovered from the node's results
  directory and are committed, and the script's glob is fixed.
* **one commit subject in §7.1 is wrong and is not rewritten.** `9cf5bd5264`
  says it drops "a spec rendered with a placeholder image"; the file actually
  named the real digest, and what made it unrunnable was that its session name
  was already consumed. The file it deleted was replaced by the spec that ran in
  `849ae13142`, which is the commit that matters; rewriting a pushed branch to
  fix a subject is not worth it.
* **a shape-keyed rule needs the shapes the SERVED model has, not the ones the
  kernel table lists.** They agreed here (11 families × 2 workers = the 22
  `dense GEMM path N ACTIVE` lines per TP=2 pod), but that line is printed
  precisely so a mismatch is visible in the first minute of a session.
