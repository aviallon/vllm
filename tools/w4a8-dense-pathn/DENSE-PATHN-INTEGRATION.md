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
  campaign's 6e-3 / 0.9999 / 1e-2 gates), and the same 140 cells with
  `--no-scratch` — the split-K fallback, i.e. the branch that only runs when the
  workspace cannot be allocated — also **0 FAIL**.

### 4.2 The production dispatch, both arms, against fp64 (`seam-numerics.log`)

`rocm_unquantized_gemm_impl` — the function the model's linears go through — on
14 shapes × n = 4, 6, 7, 8, both arms, with `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`
(the deployment baseline):

* **cosine ≥ 0.9999983 and max|y−y_fp64|/max|y_fp64| ≤ 3.4e-3 on all 56 cells**,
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

## 6. Merge

(filled at the end)
