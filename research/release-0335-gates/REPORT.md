# Release `v0.35.0+justai1`: five release defects, their repair, the gates, and the gate that now refuses them

The release tree `a9df98d830` carried five defects and could neither be built nor
served. This report records what they were, how four of them were folded into the
release through the project's own pipeline (`c83edda7dc`), how the candidate gate
now refuses that class of defect on every candidate, and the GPU measurements
that follow: the numerics, the kernel censuses, the degeneracy battery, aiperf at
c = 1/8/16/64 and the 16 K prefill, and the shape-targeted probe the n = 8
trace could not answer.

Measured 2026-12-15 on `aragorn`, one node, 8×MI210 `gfx90a`, Kueue queue
`gpu-test`, TP=2 per session, GPU clocks locked by each session's own sidecar,
NUMA 1 in every session (the production service owns NUMA 0 and kept serving).
The grant is verified after the fact from `/sys` — the specs' own pin was
written under a key the renderer does not read (§5.1 item 8). Every throughput
number is read from the pod's own `aiperf` export
(`profile_export_aiperf.json`), never from a parsed log line. `--enforce-eager`
nowhere.

Glossary — **aiperf**: the load generator (pinned 0.14.0). **AR**: all-reduce.
**BF16**: bfloat16. **CDNA2 / gfx90a**: the MI210 architecture. **c=N**: the
number of concurrent streams. **DRA**: Kubernetes dynamic resource allocation
(the GPU claim). **hc / hc-ar**: the *hyperconnection* residual block and its
fused all-reduce seam. **ISL / OSL**: input and output sequence length.
**ITL**: inter-token latency. **Kueue**: the Kubernetes job queue that
arbitrates the GPUs. **MFMA**: matrix fused multiply-add, the CDNA2 tensor core.
**MoE**: mixture of experts. **NUMA**: non-uniform memory access domain.
**prefill**: the prompt-processing phase. **rocprofv3**: AMD's kernel profiler.
**ruff F821**: the lint code for a name used and never imported. **TP**: tensor
parallel. **TTFT**: time to first token. **W4A8**: 4-bit weights, 8-bit
activations. **ULP**: unit in the last place.

---

## 1. Verdict

**The release tree `a9df98d830` cannot be built and cannot serve, as integrated.**
Five defects. Three are lost closers (`endif()`, `#endif`), one is a lost file,
one is a lost import line — all inherited from the fold that produced the release
branch, and none of them visible to the project's own candidate gate:

| # | defect | evidence | consequence |
|---|---|---|---|
| **F1** | `vllm/models/qwen4_exp/amd/ops/hc_ar.py` imports `vllm.kernels.triton.ar_norm_quant` at module level (`:48`, and reads `ar_norm_quant.FUSE_MAX_ROWS` at `:61`), but that module is **not in the tree** — it exists only on the v0.31 campaign lineage (`6842863e69`, `d1e03a04e5`) and the v0.35.0 base never had it. `hyperconnection.py:54` imports `hc_ar` unconditionally, `model.py:82` imports `hyperconnection`, so **no Qwen4 model can be imported**. `VLLM_HC_AR_FUSION` defaults to 1, so the fused seam is the default path: this is an `ImportError` at model load, not a fallback. | `git ls-tree HEAD -- vllm/kernels/triton` lists five modules and not that one; `check` script `missing_modules.py` scanned all 136 `.py` files the thirteen features touch and found exactly this one unresolved submodule import; static proof, no runtime needed (`vllm/kernels/triton/__init__.py` exports only `activation`, and `from pkg import sub` cannot resolve a file that does not exist). | The W4A8 Qwen4 service does not start. |
| **F2** | `CMakeLists.txt` does not configure: `cmake` reports `CMakeLists.txt:1900 (if): Flow control statements are not properly nested`. Two `endif()` are missing — after the W4A8 OBJECT-library block's `message(STATUS "W4A8 gfx90a TU compile options: …")` (line 1930) and after `target_link_libraries(_rocm_C PRIVATE _rocm_C_w4a8)` (line 2009) — so the dense-path-N block was folded in without closing the two W4A8 blocks it sits inside. Both closers are present on the feature branch the release was folded from (`dense-pathn-integration-v1`, `CMakeLists.txt:1403` and `:1484`). | `check_cmake_nesting.py` names the two openers; the raw cmake error is in `tools/w4a8-release-0335/evidence-cffc173495/build-cffc173495.log:5067`. | `python3 setup.py bdist_wheel` fails in `build_ext → configure`. No image can be built from the release tree at all — on any base. |
| **F3** | `csrc/rocm/torch_bindings.cpp` does not compile: `:100: error: unterminated #ifdef`, then `:59: expected '}' at end of input`. The `#ifdef VLLM_ROCM_RDNA_ATTN` opened at line 100 loses its `#endif` when the W4A8 MoE registration is inserted after `rdna_prefill_attn`, so every later `#endif` closes one block too few. The same file on the feature branch has the closer at `:138`. | `check_sources_nesting.py` names the opener; clang names only the file's first line. Log: `evidence-5fe91ad4e1/build-5fe91ad4e1.log:5619-5625`. | Same as F2: the `_rocm_C` translation unit fails, the wheel fails. Found only after F2 was repaired, because the configure error stops the build before any compile. |
| **F4** *(minor, inherited from the base)* | `vllm/utils/numa_wrapper.sh` is in the tree and `vllm/utils/numa_utils.py:632` resolves it, but the v0.35.0 `setup.py` `package_data` does **not** ship it (the campaign lineage's does: `d1e03a04e5:setup.py:1648`). `--numa-bind` is therefore unusable in this image. Nothing in the production flag set asks for it. | the installed-identity gate prints `numa_wrapper packaged: NO (--numa-bind unusable)` | a flag we do not use; recorded so it is not discovered later as a surprise. |
| **F5** | `compressed_tensors_moe_w4a8_int8.py:274` calls `set_kernel_parameter(...)` without importing it, so `process_weights_after_loading` raises `NameError: name 'set_kernel_parameter' is not defined. Did you mean: 'retire_parameter'?`. The function exists in this tree (`vllm/model_executor/utils.py:326`); only the import line is missing (the production lineage's copy imports it at `:40`). | first seen on the GPU: `evidence/census/serve-census-n8.log:292`. `ruff --select F821` over the whole `vllm/` tree reports exactly these two call sites and nothing else. | the W4A8 model loads its weights and then dies — **no serve starts**, even with the wheel built. |

**The release now carries the four repairs and the gate that would have refused
it.** The fixes were folded into `release/v0.35.0+justai1` through the project's
own pipeline rather than bolted beside it, as two features (§1.2), and
`integrate_release.py` now runs three checks on every candidate that no declared
selection could have run (§1.3). The member left alone is F4.

Every defect of this class is reproduced by instruments cheaper than the failure
it causes: the three lost closers by a conditional walk over 413 files in 0.1 s,
the lost module by an import scan over the touched files in 1.8 s, the lost
import by `ruff --select F821` in 0.4 s.

### 1.1 Why the candidate gate did not see them

`docker/integration/Dockerfile` (commit `9103db63bb`, "prove a candidate inside a
container") is a CPU-only Python image carrying `requirements/common.txt` and a
CPU `torch`. Its own header says the design:

> The compiled extensions (`vllm._C`) are absent on purpose — importing vllm
> tolerates their absence, and a selection that needs them declares `needs_gpu`
> and is skipped here.

So the gate proves **the pytest selections the manifest declares**, and nothing
else. Two things are therefore unproven by construction, and the release fell
through both holes:

* **it never runs cmake** → F2 is invisible;
* **it never imports a GPU model module** (the Qwen4 chain is behind
  `needs_gpu`, and `hc_ar` is only reached from the model) → F1 is invisible.

A third observation follows from the same design: `import vllm` succeeds with no
extensions, so "importable" in that container means much less than "importable in
the image that will serve". The two checks added here (`check_cmake_nesting.py`,
`missing_modules.py`) are CPU-only, take a second, and are exactly the shape of
test that image could run.

### 1.2 What was done about it, and what was not

The four repairs first existed on a branch **bolted to the release, not into
it** — `fix/v0.35.0-justai1-restore-ar-norm-quant` @ `679121cad5`, pushed and kept
as the record of what they were found on. They are now **folded into the
release** by the pipeline, as `feat/build/justai1-defects` (order 140, cut from
the release tip because the three closers only mean anything beside the two
features that lost them). Each commit is one of:

* `fix/v0.35.0-justai1-restore-ar-norm-quant` @ `679121cad5`:
  - `cffc173495` `fix(kernels): restore the AR+norm+quant kernel the hc-ar seam imports`
    — `vllm/kernels/triton/ar_norm_quant.py` copied **verbatim** from
    `d1e03a04e5`, sha256 `65c4fdd556b5b0ceebbfa5bbe352f79e08d39a17883e377ce2d7347c6f135549`;
    its only imports are `torch`, `triton`, `vllm.logger`, `vllm.utils.torch_utils`.
  - `5fe91ad4e1` `fix(build): close the two W4A8 blocks the integration left open`
    — two `endif()`, verbatim from `dense-pathn-integration-v1`;
  - `f34e12e7c9` `fix(rocm): close the RDNA-attention block the W4A8 registration cut open`
    — one `#endif` in `csrc/rocm/torch_bindings.cpp`, verbatim from the same branch;
  - `679121cad5` `fix(quant): import the helper the W4A8 seam calls`
    — `set_kernel_parameter,` in the import block of
    `compressed_tensors_moe_w4a8_int8.py`, verbatim from `d1e03a04e5:…:40`.

### 1.3 The fold, and what the gate now refuses

| what | where |
|---|---|
| release after the repairs | `release/v0.35.0+justai1` @ **`c83edda7dc`** (signed), pushed |
| the repairs as a feature | `feat/build/justai1-defects` @ `f1275b3298`, four commits, `merged` |
| the gate hardening as a feature | `feat/ci/release-checks` @ `d095f7347b`, `merged` |
| the candidate the fold produced | `d17d5673c5` (tree `4210df9d`), green; re-signed squash by squash as `e544bc1372` then `588938d4c8`, same tree; then `c83edda7dc`, which only adds the manifest's `merged` marking (tree `0c81e9c9`) |
| the shipped code tree | **byte-identical to `679121cad5`** — `git diff` over `vllm/`, `csrc/`, `cmake/`, `CMakeLists.txt`, `rust/`, `setup.py`, `pyproject.toml`, `requirements/`, `docker/` is empty. Only `branches.yaml`, `docs/BRANCHING.md`, `scripts/` and the workflow differ |

The fold is `scripts/integrate_release.py --apply --no-push`, green:

```text
- build conditionals: PASS
- missing modules: PASS
- undefined names: PASS
- import vllm: PASS
- ModelRegistry: SKIP (no --model given)
GREEN: release/v0.35.0+justai1 moved 23f93d50f0 -> d17d5673c5, not pushed
proven by 0/0 declared selections passing, 4/5 candidate checks passing
```

The three checks are the ones this release needed and did not have. They run in
`integrate_release.py` **before any declared selection, whatever the manifest
declares**, from the tool's own copies of the scripts and against the candidate,
so a candidate cannot weaken the gate that judges it:

| check | what it refuses | this release | cost |
|---|---|---|---|
| `scripts/check_conditionals.py` | any `#if/#ifdef/#ifndef` of `csrc/` or `if()/endif()` of the cmake files that does not close | **3 findings** on `0ffc3c77df` (`CMakeLists.txt:1699`, `:1900`, `torch_bindings.cpp:100`) | 413 files, 0.1 s |
| `scripts/check_missing_modules.py` | a `from vllm.<pkg> import <name>` the touched files name and the tree does not have | **1 finding** (`vllm.kernels.triton` has no `ar_norm_quant`, imported by `hc_ar.py`) | 137 files, 1.8 s |
| `ruff check --select F821` | a call to a name nothing imports | **2 findings** (`set_kernel_parameter` at `:274` and `:275`) | 0.4 s |

They run outside the integration image because the import scan reads the range's
own diff and the candidate is a linked worktree mounted alone, so its `.git` file
points outside the mount; none of them imports vllm, so the image buys nothing.
`ruff` is not in the gate venv of a bare machine: the check then reports SKIP
with that reason rather than passing, and the CI candidate job installs the same
pin the pre-commit hook runs (`ruff==0.17.2`).

Each of the three is proved by **mutation**: the check was run on the same tree
with its fix reverted, and had to go red.

| mutation | check | result |
|---|---|---|
| revert `797cb717f3` (the two `endif()`) | conditionals | red, `CMakeLists.txt:1699`, `:1900` |
| revert `1fc3f297e8` (the `#endif`) | conditionals | red, `torch_bindings.cpp:100` |
| revert `e994fadba5` (`ar_norm_quant.py` deleted) | missing modules | red, `vllm.kernels.triton` has no `ar_norm_quant` |
| revert `f1275b3298` (the import) | undefined names | red, 2 errors |
| a feature landing an unterminated `#ifdef` plus an import of a missing module plus an undefined name | all three, **through the tool** | `RED`, 3 reasons: `smoke build conditionals: FAIL`, `smoke missing modules: FAIL`, `smoke undefined names: FAIL` |

The last row is the one that matters: it is not the script that refuses, it is
`integrate_release.py` on a candidate. On the same tool with nothing mutated, the
candidate is `GREEN` and the report says what that green rests on.

### 1.4 What was not done

The production service was not touched (`justai150`, namespace `vllm`, revision
9, still serving before and after), nothing was applied to the cluster beyond
one-shot `gpu-test` jobs, and no rollout was proposed. F4 is not repaired (§7).

---

## 2. The image

### 2.1 The base is not the campaign base, and it cannot be

`pyproject.toml` pins `torch == 2.14.0`, and the campaign base
(`vllm-openai-rocm@sha256:94e39a6e…`, 2026-10-12, vllm 0.31.1rc0) carries
**torch 2.12.0**. A v0.35.0 tree cannot compile its `_C` against that ABI.

The base used is the 2026-12-13 nightly,
`docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce74fc4fa5a71a2921312188826c0f66593c33d289f4c6de79616a3e93`:
`vllm 0.35.0rc1.dev892+g5a571ad7f`, **torch 2.14.0+rocm10.1.0**, triton
3.8.0+git669b31ac, Python **3.14.10**, Ubuntu 22.04 (glibc 2.35), and it is the
same image family the three-image benchmark used as its `bf16-upstream` arm.

**This is a confound the numbers in §4 inherit and it is not hidden there:** the
image differs from `justai150` in *two* dimensions — the thirteen features, and
the base (torch 2.12 → 2.14, Python 3.12 → 3.14, ROCm 10.0 → 10.1). There is no
arm in this run that separates them (§5).

Requirements delta, measured against the base's own 306 installed distributions
rather than assumed. **`orjson` is the only one of the tree's 78 declared
requirements the base lacks entirely** (`amd-quark 0.12.post1`,
`mooncake-transfer-engine-rocm 0.3.14`, `conch-triton-kernels 1.2.1`,
`numba 0.65.0` all already match). Three are present at versions **outside** the
tree's declared range, and pip says so on install:

| package | tree declares | base has | what this image ships |
|---|---|---|---|
| `transformers` | `>=5.16.1,<5.26.0` | 5.27.0 | **inside the tree's range** — the qwen4 model and its tool parser sit on it |
| `tilelang` | `==0.1.10` | 0.1.15 | the base's 0.1.15 |
| `apache-tvm-ffi` | `==0.1.11` | 0.1.12 | the base's 0.1.12 |

`tilelang`/`tvm-ffi` keep the base's versions because the campaign's seam
decision pinned 0.1.15 + 0.1.12 and every image since ships them; moving them
here would change a second thing in the same measurement. `transformers` is the
one installed back inside the declared range, because 5.27 is outside it and the
model/parser path is exactly what this release changes. The wheel itself is
installed `--no-deps`, plus `orjson==3.13.0` — the pin the previous images
carried.

### 2.2 `vllm-rs`

Rebuilt from **this tree's** `rust/` in an `ubuntu:22.04` stage (the nightly has
no cargo), rust 1.95 per the tree's `rust-toolchain.toml`, `--features
native-tls-vendored`, glibc requirement proven ≤ 2.35 by `readelf` before the
binary is allowed into the final image, then installed where
`envs._resolve_rust_cli_path()` looks (`<pkg>/vllm-rs`). It reports
`vllm-rs 0.35.0+a9df98d830`. The tree's `feat/build/rust-frontend` changed the
frontend's output protocol, so the binary the previous image ships is not this
one — the reason a rebuild was mandatory rather than optional.

### 2.3 The build gates (all fail before the compile)

| gate | what it refuses |
|---|---|
| kernel artifacts | `moe_w4a8_gfx90a_kernel.hip` sha256 `6fe54103…`, `dense_gemm_bf16_gfx90a_kernel.hip` sha256 `07050040…`, `moe_gemm_w4a8_kernel`, `dense_gemm_n_kernel`, `static const NPlanRow kPlanN[]` |
| release content | `hc_ar.py` present with `_hc_combine_norm_ar_kernel` **and its `ar_norm_quant` import**, `ar_norm_quant.py` present with `_norm_quant_int8_kernel`, `fused_seam.py`, `fused_sigmoid_gate_mul.py` with `_fused_rowgate_sigmoid_mul_kernel`, `qwen4_engine_tool_parser.py`, `VLLM_CUSTOM_ALLREDUCE_ALGO` / `VLLM_ROCM_DENSE_GEMM_PATH_N` / `VLLM_RUST_FRONTEND_PATH`, `VLLM_MHC_FUSED_SEAM`, the `Qwen4MoeForConditionalGeneration` registration |
| build wiring | `_rocm_C_dense_gemm OBJECT`, `VLLM_ROCM_HAS_DENSE_GEMM_GFX90A ON`, the W4A8 TU in the arch gate, `dense_gemm_bf16_gfx90a_prewarm` in `_custom_ops`, `moe_w4a8_moe_gfx90a` in `torch_bindings.cpp` |
| **CMake nesting** | the tree's `CMakeLists.txt` balances — *added because of F2*; it fires on `a9df98d830` (rc=1, two openers named) and passes on the repaired tree (rc=0) |
| **source nesting** | every `#if/#ifdef/#ifndef` in `csrc/`, `cmake/` and `CMakeLists.txt` closes — *added because of F3*; **413 files, one finding on the repaired-minus-F3 tree, zero after** (the check was run on the tree before the `torch_bindings.cpp` repair and named exactly that one opener) |
| installed identity | 20 files of the thirteen features hashed from `git cat-file blob HEAD:<path>` and compared against the **installed** wheel; the four `_rocm_C` op schemas; the path-N routing table (11 shapes, three exclusions absent, band 6..8); the hc-ar seam's kernel and entry point; `VLLM_ROWGATE_FUSION` default 1; the qwen4 model + parser importable; `_resolve_rust_cli_path()` resolving the rebuilt binary, which then runs |

The two nesting gates above run in the **image build**, which is to say too late
to decide anything: they exist because the release's own CMake and C++ did not
balance, and they are what named F2 and F3 after the wheel had already failed to
build. The candidate gate now runs the same walk on every candidate, before a
build is attempted at all (§1.3) — `scripts/check_conditionals.py` in the
release tree, one script for both file kinds, where the campaign needed two.

### 2.4 The built image

| | |
|---|---|
| tag | `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.35.0-a9df98d830-justai2` |
| manifest digest | `sha256:0aad9522ab515e42684493ed98fbe0cd063a76bbc481ec22ae60eae54ac01283` (proved from the registry: both tags resolve to it) |
| config digest | `sha256:ca8cdcbbb9b527345a51cd417de8712cf61574ba92b87055f0afb3d178e1c00c` |
| descriptor tag | `release-a9df98d830-justai2` (same manifest) |
| size | 30 361 990 729 B uncompressed, 41 layers, 11 810 793 627 B on the wire |
| `justai1` (kept, superseded) | `v0.35.0-a9df98d830-justai1` @ `sha256:964ecaca7ec8…99f6` — identical build, **before F5 was repaired**: it loads the model's weights and dies in `process_weights_after_loading`. It is not deleted (it is the artifact that carries the only GPU-side evidence for F5) and it is not what the gates ran on. |
| next free number on the registry | this tag was free; the highest `justaiNN` before it was **151** (`v0.31.1rc0-d1e03a04e5-compat-justai151`), and no `v0.35.0` tag existed |
| in-image identity gate | `RELEASE IDENTITY PASS: 0.35.0+a9df98d830` — 20 files matching `git cat-file`, the four `_rocm_C` op schemas, the path-N table, the hc-ar seam's kernel and entry point, the row-gate default, the qwen4 model + parser, `vllm-rs 0.35.0+a9df98d830` resolved through `envs.py` |

**`justai3` is the image of the release as it now stands** — built from
`release/v0.35.0+justai1` @ `c83edda7dc`, 7 minutes on the workstation (the
nightly base is cached; the wheel, the `vllm-rs` stage and the identity gate are
the whole build). The bench numbers of §3.4 are `justai2`'s: its build tree is
byte-identical to the release's shipped paths (§1.3), and `justai3` prints the
same per-file sha256 for every one of the 13 feature surfaces. `justai3` is the
image §3.5 and §7 rest on.

| | `justai3` |
|---|---|
| tag | `…/brio/vllm-gfx90a:v0.35.0-c83edda7dc-justai3` |
| manifest digest | `sha256:edb1250847d73e179cd8728bf591871c07b763c85cf1a226a956f7619f922c36` (both tags resolve to it) |
| config digest | `sha256:10c495982560d092a1fb18a7cd04fd8aceba44074c0073c1a89f3837761106de` |
| descriptor tag | `release-c83edda7dc-justai3` (same manifest) |
| size | 30 361 990 737 B uncompressed, 41 layers, 11 810 762 959 B on the wire |
| in-image identity gate | `RELEASE IDENTITY PASS: 0.35.0+c83edda7dc` — the same 20 files, the same four op schemas, the same routing table; `numa_wrapper packaged: NO` unchanged (F4) |
| proved to serve | §3.5's session loaded it, reported `SERVE_HEALTH_OK=1`, `GPU KV cache size: 3,703,823 tokens`, answered `PROBE_HTTP_CODE=200`, and its log carries `hc_combine_norm_ar path ACTIVE (one-shot; shape=(8, 2048))` on both ranks |

---

## 3. The gates

### 3.1 The numerics gates (in-process, on the GPU)

| gate | what it asserts | result |
|---|---|---|
| fused row gate vs the eager chain it replaces | bit identity (not a tolerance), bf16, hidden 2048, M = 1..32, two seeds | **PASS** — `bit-identical=True differing=0` on every shape, both seeds |
| hc-ar fused seam vs the two-launch chain | `out` bit-identical; `y` within 1 ULP with the count reported | **PASS** — 48 cases, `out` bit-identical in all, `y` 1-ULP-differing **0 of 4 096+** elements, and the tool's own mutation (`injection × 1.05`) moves `y` by 2 592 ULP, so the comparator discriminates |
| W4A8 MoE kernel, external reference | `verify_numeric_bf16.py` against a reference built from the format definition | **NOT RUN** — it consumes artifacts the campaign's bench harness dumps from a device run, and this image ships no harness (§5) |

### 3.2 The census (rocprofv3 `--kernel-trace`, two traced serves)

Two traced serves, one loading 8 concurrent decodes and one 16, each with the
production flag set; the census checks a written expectation list per shape
(`census_expected.py`), because a census that only lists what it saw cannot prove
absence.

**At n = 16 — the shape the production census was taken at — every expectation holds:**

| kernel | verdict | dispatches | median |
|---|---|---|---|
| `_hc_combine_norm_ar_kernel` (**the hc-ar fused seam**) | present | **120** | 11.52 µs |
| `_fused_rowgate_sigmoid_mul_kernel` | present | 249 | 2.56 µs |
| `moe_gemm_w4a8_kernel` (3 instantiations) | present | 258 | 136.96 / 100.80 / 1 015.77 µs |
| `moe_prep_decode_kernel` | present | 120 | — |
| `cross_device_reduce_1stage` | present | 290 | — |
| `_hc_combine_norm_kernel` (the two-launch chain) | present, **down** | 371 | 7.52 µs |
| `dense_gemm_n_kernel` (path N) | **absent — correctly** | 0 | — (n = 16 is outside the 6..8 band) |
| `sigmoid_kernel_cuda` / `nocast<MulFunctor` (the eager row gate) | absent | 0 | — |

The seam's own log agrees: `hc_combine_norm_ar path ACTIVE (one-shot; shape=(2,
2048))` on **both ranks**, and `two-launch chain above the fused regime (one-shot;
shape=(4096, 2048)): cells 16384 > comm cells 128` for the chunked prefill — the
regime gate does what it says, in both directions.

**At n = 8 the fused seam did not appear, and path N did not appear.** Section
§3.5 is the shape-targeted probe that was promised here: it happens that the
trace itself was the defect (three of its four CSVs are empty), and both
predicates do take the 8-row shape on an eager call.

### 3.3 The degeneracy battery (TP=2, greedy, n = 1,2,4,8,16, three reps)

`decprobe --mode stats`, three reps so n=8 is scored out of **24** — the
denominator the production figure is quoted in. Every request asks a different
checkable product and is scored on its own answer.

| n | score | production reference | what the misses are |
|---|---:|---|---|
| 1 | **3/3** | 2/2 (justai150) | — |
| 2 | **6/6** | — | — |
| 4 | **9/12** | 6-7/8 (justai149, out of 16) | 3 × the same product |
| **8** | **23/24** | **21-23/24 (justai150)** | 1 × the same product |
| 16 | **43/48** | 28-30/32 (justai149) | 4 × the same product, 1 × `409.5` |

Every single miss is the **same** arithmetic product, `19 * 21` answered `409`
instead of `399` — the W4A8 quantisation-level difference against bf16 that the
three-image benchmark already documented for both W4A8 images ("both W4A8 images
miss the same single product at n=4 and n=16, deterministic, not a batch bug").
**No answer is charabia**: the texts are well formed (`'\n\n409\n\nWhat is 19 *
'`), which is what distinguishes this release from `first-prod`, whose n=8
collapse produced word salad (`'\n\n124  1\n inform\n\n\n'`).

The loop check agrees: a 700-token prose generation has per-window distinct
4-grams `[1.0, 1.0, 1.0]`, overall `distinct_4grams=0.998`, and the tool's own
synthetic-loop control flags at `0.252` — so the check discriminates and the
generation is **COHERENT** (`LONGGEN_VERDICT COHERENT (loop=False flat=False
charabia=False shape=False)`; the process' exit code was 1, the verdict line is
what the tool prints before it).

This is the gate the mission asked to keep at "~21-23/24". It is 23/24, and the
one miss is the known quantisation product, not a batch-shape defect.

### 3.4 aiperf (c = 1, 8, 16, 64 and the 16 K prefill, two passes)

Ten passes, one session, one serve per batch size, `aiperf==0.14.0` in a **3.12**
venv (§5.1 item 5 — the previous attempts died in `dataset_manager` under the
image's 3.14). The recipe is `BENCH-THREE-IMAGES.md` §6.2 unchanged: `--endpoint-type
chat`, `--use-server-token-count`, `--export-level records`, and the production
flag set of §6.1, with `--max-num-batched-tokens 4096` for the decode forms and
`16384` for the prefill. Every number below is read from the pod's own
`profile_export_aiperf.json`, never from a log line. Error rate 0 on every pass;
`err_frac avg=0.0` in all ten summaries.

| form | pass 1 | pass 2 | median | spread |
|---|---:|---:|---:|---:|
| c=1 `tok/s/user` | 100.19 | 100.15 | **100.17** | 0.04 |
| c=8 `tok/s/user` | 54.86 | 55.16 | **55.01** | 0.30 |
| c=16 `tok/s/user` | 38.80 | 38.90 | **38.85** | 0.10 |
| c=64 `tok/s/user` | 29.76 | 29.77 | **29.76** | 0.01 |
| 16 K prefill, prompt tok/s | 9 874 | 9 878 | **9 876** | 4 |
| 16 K prefill, TTFT p50 (ms) | 1 662 | 1 661 | **1 661** | 1 |

| form | ITL p50 / p99 (ms) | TTFT p50 (ms) | aggregated out tok/s | prompt tok/s |
|---|---|---:|---:|---:|
| c=1 | 9.98 / 10.10 | 194 | 99 | 1 463 |
| c=8 | 18.23 / 18.55 | 420 | 432 | 676 |
| c=16 | 25.77 / 26.27 | 645 | 613 | 440 |
| c=64 | **33.60 / 34.27** | **1 432** | 1 861 | 198 |
| prefill | 10.10 / 10.15 | 1 662 | 22 | 9 874 |

Both passes agree to 0.01-0.30 tok/s (0.01-0.5 %), which is the resolution the
three-image bench measured for the same harness (0.03 % on `latest`, 0.9 %
between batches). The prefill's `avg` is not quoted as the rate: pass 1's first
request pays the cold code path (2 322 ms against 1 661 ms for the other two),
the same warmup the three-image bench documented, which is why the metric is
`p50`.

Three conditions differ from the three-image bench and are not folded into the
numbers: this session's cards were on NUMA 1 (granted BDFs `0000:c3:00.0`,
`0000:e3:00.0`, verified from `/sys`, clock lock acked `6 7`), production held
NUMA 0 throughout, and the base is the 2026-12-13 nightly rather than the
campaign base (§2.1).

---

### 3.5 The shape-targeted probe: what the n = 8 decode trace could not say

§3.2 recorded that at n = 8 neither the fused seam nor path N appeared, and left
two explanations open: the predicates refuse at that shape, or the tracer does
not see what it did not launch itself. The probe separates them, and it also
explains the trace.

First, the n = 8 census was **one-sided and thin**. Its per-rank counts are
`[67, 0, 0, 0]` for the row gate, `[134, 0, 0, 0]` for `moe_gemm_w4a8_kernel`,
`[57, 0, 0, 0]` for the all-reduce and `[133, 0, 0, 0]` for the two-launch chain:
three of the four CSVs hold nothing, and the fourth holds tens of dispatches
where the n = 16 trace holds tens of thousands. So the n = 8 "absent" verdicts
are facts about the trace files, not about the engine — the same defect §5.1
item 3 already named for that trace.

Then the probe asks both predicates where the tracer can see the answer. One
serve with `--max-num-batched-tokens 8` and `--max-num-seqs 8`, so **every
prefill chunk is exactly 8 rows and chunked prefill is never captured**, one
`/v1/completions` request (`PROBE_HTTP_CODE=200`), rocprofv3 on. The census over
that trace, both ranks:

| kernel | wanted | dispatches (both ranks) | per rank |
|---|---|---:|---|
| `dense_gemm_n_kernel` (path N) | ≥1 | **7 918** | 3 959 / 3 959, agree |
| `_hc_combine_norm_ar_kernel` (the fused seam) | ≥1 | **1 920** | 960 / 960, agree |
| `_hc_combine_norm_kernel` (the two-launch chain) | ≥1 | 1 872 | 936 / 936, agree |

`CENSUS probe: PASS`, and the serve log agrees in its own words, on **both**
ranks: `hc_combine_norm_ar path ACTIVE (one-shot; shape=(8, 2048))`, plus the
path-N router's eleven `dense GEMM path N ACTIVE … routed at n=6..8` lines.

**Verdict: the predicates do not refuse the 8-row shape.** Path N dispatches
3 959 times per rank and the fused seam 960 times per rank on an eager call of
exactly 8 rows, so the absence recorded at n = 8 is not a refusal. What is left
open is a narrower question: whether the *decode* step at n = 8 takes those
sites, which only a two-way trace of that serve would say, and no such trace
exists in this campaign — the one that was taken had three empty CSVs. What the
probe refuses is the reading that the release does not reach these kernels at
this shape.

---

## 4. Comparison against `justai150`

`justai150` is the production image (`v0.31.1rc0-…-justai150`, torch 2.12, ROCm
10.0, Python 3.12). Its figures are the ones the release brief quotes and
`BENCH-THREE-IMAGES.md` measured with the same recipe; they are typed into the
comparison as the reference, not re-measured in this run.

| form | metric | release (`justai2`/`justai3` code) | `justai150` | delta |
|---|---|---:|---:|---:|
| c=1 | `tok/s/user` | 100.17 | 102.0 | **−1.8 %** |
| c=8 | `tok/s/user` | 55.01 | — | — |
| c=16 | `tok/s/user` | 38.85 | 36.84 | **+5.5 %** |
| c=64 | `tok/s/user` | 29.76 | 25.78 | **+15.5 %** |
| c=64 | ITL p50 / p99 (ms) | 33.60 / 34.27 | 38.78 / 39.15 | **−13.4 %** |
| c=64 | TTFT p50 (ms) | 1 432 | 896-1 049 | **+36…+60 %** |
| 16 K prefill | prompt tok/s | 9 876 | 9 937 | **−0.6 %** |
| 16 K prefill | TTFT p50 (ms) | 1 661 | 1 651 | +0.6 % |
| 16 K prefill | decode after it, `tok/s/user` | 99.29 | — | — |

What can and cannot be read out of that table, in the instrument's own terms:

* **The delta is two changes, not one.** The base differs as well as the code:
torch 2.12 → 2.14, Python 3.12 → 3.14, ROCm 10.0 → 10.1 (§2.1). No arm here
separates them, and the split is not guessable from these numbers: at c=64 a
15 % step is larger than anything the thirteen features measured individually
(the campaign's own accounting is a few percent at c=8 and neutral at c=16/64,
`BENCH-THREE-IMAGES.md` §2), so the base is the likelier explanation but the
run does not say so.
* **The c=64 TTFT moved the other way, and by more.** 1 432 ms against 896-1 049
is the one cell where the release is materially worse, at the batch size where
its throughput is best, and its step latency is 13 % better in the same passes
(33.60 ms against 38.78). Both figures come from the same ten passes, so the
release admits more streams faster and still makes a request wait longer for its
first token; this run does not attribute the second to a mechanism. Its p99 is
2 316 ms (pass 1) and 2 358 ms (pass 2), against a p50 of 1 432, so the tail is
longer than the median says as well.
* **c=1 is a small regression, in the direction the fused seam predicted.**
`BENCH-THREE-IMAGES.md` recorded −12 % per decode step at c=1 after a long
prompt for the seam's own image against the first production one; here the c=1
form is −1.8 % against `justai150`, and the prefill form's decode rate (99.29)
sits below the plain c=1 rate (100.17) exactly as the long-prompt effect
predicts.
* **The prefill is flat.** 9 876 against 9 937 prompt tok/s, TTFT within 0.6 %,
both passes agreeing to 4 tok/s. That is the firmest cell in the table: it is a
cold 16 K prompt, a different seed per pass so pass 2 cannot be a prefix-cache
hit of pass 1, and the two passes' TTFT differ by 1 ms.
* **The c=8 form has no reference.** The release brief quotes c=16/c=64/prefill
and a c=1 figure; nothing was measured at c=8 on `justai150`. The figure is
reported so a later arm can be compared to it, not as a delta.

---

## 5. What this run does not establish

* **The base confound (§2.1).** A delta against `justai150` mixes the thirteen
  features with torch 2.12 → 2.14, Python 3.12 → 3.14 and ROCm 10.0 → 10.1. No
  arm in this run separates them. The control that would is an image of the
  *previous* lineage rebuilt on the *new* base, or this tree on the old one —
  neither exists and neither is cheap (F2 blocks the second outright, since the
  old base cannot carry torch 2.14).
* **The external W4A8 reference.** `verify_numeric_bf16.py` needs artifacts the
  campaign's bench harness dumps (`--dump-router`, `--dump-mid`, `--dump-out`)
  from a device run of the kernel harness; the image ships no harness and this
  session did not build one. Its `--selftest` mode checks the tool against
  itself, which is not a device check. So the W4A8 MoE kernel's numerics are
  covered here only end-to-end (§3.3 degeneration battery) and through the
  in-process gates of §3.1.
* **The `ranks` the census sees.** TP=2 means two ranks; the census is reported
  per rank and the two must agree, which is the two-way requirement — it is not
  a statement about TP=1 or TP=4.
* **The Rust frontend as a server.** `vllm-rs` is proven to be this tree's
  binary, to run at the image's glibc, and to resolve through `envs.py`
  (the production flag set does not set `VLLM_USE_RUST_FRONTEND`, whose default is 0). It is *not*
  proven to serve: on the previous lineage the frontend declared it could serve
  and then could not decode, and this release's `feat/build/rust-frontend` is
  exactly the protocol change meant to fix that. Verifying it needs its own
  session.
* **The decode step at n = 8 was never traced two-way.** §3.5 shows both
  predicates take the 8-row shape on an eager call, and the n = 8 decode trace
  that was taken has three empty CSVs. So the release's decode at n = 8 is
  covered by §3.3's battery (23/24 and coherent) and by the n = 16 census, not by
  a kernel census of its own.
* **c = 8 has no production reference.** `justai150`'s figures are c = 1, c = 16,
  c = 64 and the prefill; nothing at 8 streams was ever measured on it, so §4's
  c=8 row is a number for a later arm, not a delta.

---

## 5.1 The instrument's own record

Seven things were wrong before a number was trusted, and each was fixed by fixing
the instrument, never by bending a claim:

1. **The first image died at model load** (§1, F5). The census session's own serve
   log is the evidence — which is why the failing image (`justai1`) is kept.
2. **`rocprofv3`'s parent survives `SIGTERM` to its process group**, so a traced
   serve cannot be followed by another serve in the same session until VRAM is
   released; the harness waits up to 15 minutes. Measured twice; the campaign
   records it too.
3. **The trace directory accumulates attempts, and one rank's CSV is partial.**
   `trace-census-n8/` holds the failed first attempt's files *and* the good run's,
   and rank 1's CSV holds 126 387 dispatches with **no model kernels at all** —
   only KV-cache fills and copies. So the two-way requirement ("both ranks must
   agree") **cannot be claimed for this campaign**; the census below is one-sided
   (rank 0, 140 038 dispatches, 175 distinct kernels) and says so.
4. **The expectation list's first version named the previous lineage's kernels.**
   `moe_prep_decode_kernel` was taken from the `justai143` census; at n = 8 it is
   absent here and at n = 16 it is present 120 times, so its absence was a fact
   about the list, not about the release. The list now names this tree's chain
   (`topkGating` → `moe_hist/schedule/scatter` → `moe_gemm_w4a8` →
   `moe_silu_mul_quant` → `moe_reduce`).
5. **`aiperf`'s `dataset_manager` service died** (`Required service
   dataset_manager died before registering (exit code 1)`) when the eager probe
   asked for `--isl 8 --osl 1 --extra-inputs min_tokens:1` on the completions
   endpoint; the probe was redesigned around `--max-num-batched-tokens 8` instead
   of a request shape. The bench uses the arguments `BENCH-THREE-IMAGES.md`
   measured with, unchanged.
6. **`/v1/completions` answered `400 Bad Request`** for a request carrying
   `prompt_token_ids`, so the first shape probe produced no request at all
   (`PROBE_N8_RC=22` is curl's HTTP error, not a kernel result).
7. **The bench template's per-form aiperf args were never substituted**: the
   placeholder sat inside a bash `for` loop as a literal `@<ARGS_$form>@`. Caught
   by rendering the spec and grepping it for leftovers, before any session spent
   an hour on it.
8. **The NUMA pin was declared under a key the renderer does not read.** The
   session specs carried `numa_node = 1`; `gpu-test-session.sh` reads `numa`, so
   the DRA claim requested "two cards on the same NUMA, whichever", unpinned. The
   granted BDFs of every session of this campaign are on NUMA 1 (`0000:83:00.0`,
   `0000:a3:00.0`, `0000:c3:00.0`, `0000:e3:00.0`, each `numa_node` = 1 in
   `/sys/bus/pci/devices/`), so the numbers of §3 hold — but by the scheduler's
   choice, not by construction. The renderer now emits `numa = 1`.
9. **Nothing in these pods can read VRAM or the clocks**, and the guard built on
   that read was the wrong test besides. `rocm-smi: command not found` in the
   image, so `clocks-before.txt`/`clocks-after.txt` hold nothing and the 5 s
   sampler was killed with an empty file (measured in this session). The clock
   lock itself is the session sidecar's and every session logged
   `clock lock acked: 6 7`. And `vram_released()` compared the **maximum** VRAM
   across all eight cards with 2 GiB — which production's 67 GB on NUMA 0 defeats
   for the whole campaign, so every `stop_serve` paid its full 15 minutes
   (`FATAL: VRAM not released after 15 min` between the 4 096 and 16 384 serves
   of §3.4). Replaced by a per-card baseline captured before the session: proved
   on four cases (loaded → HELD, exited → RELEASED, one card still held → HELD,
   all back → RELEASED), where the old rule answered HELD on the second.
10. **The shape-targeted probe had been written and never wired.** `--form probe`
   rendered the superseded body — the `aiperf --isl 8 --osl 1` one that dies in
   `dataset_manager` (item 5) — while the eager `bnb=8` probe sat in the file as
   dead code, so the session §3.5 needed would have failed the way the first two
   attempts did. The probe form now renders that body, refuses to render without
   `--bnb` (it *is* the shape the probe asks for), and the serve it renders keeps
   `--max-num-seqs` and `--max-cudagraph-capture-size` at the same 8.
11. **`compare_vs_justai150.py` would have printed an empty prefill row.** It read
   `prompt_tokens_per_ttft_p50`, a key `summarize.py` never writes (the key is
   `prefill_tok_s_p50`), and joined both passes into one cell. Both fixed before a
   number was quoted; the two tables of §3.4 and §4 are that tool's output.

## 6. Artifacts

| what | where |
|---|---|
| the build tool | `tools/w4a8-release-0335/` — `Dockerfile.release`, `build-release.sh`, `verify_release_identity.py`, `check_cmake_nesting.py`, `missing_modules.py`, `make_gate_session.py`, `payload/census_expected.py`, `compare_vs_justai150.py` |
| the gate hardening | `release/v0.35.0+justai1` @ `c83edda7dc`: `scripts/check_conditionals.py`, `scripts/check_missing_modules.py`, the `default_checks` of `scripts/integrate_release.py`, `docs/BRANCHING.md`, the candidate job of `.github/workflows/branch-fusion.yml` |
| the bench and the probe | `research/release-0335-gates/evidence/bench3/` (10 passes, `summary-release-*.json`, the serve log, the per-pass aiperf trees) and `evidence/probe2/` (the session log and `census-probe.txt`, the §3.5 verdict). The two kernel-trace CSVs the census reads are 71 MB and live outside git, at `~/.local/share/vllm-c8-evidence/release-0335-probe2/`; `census_expected.py <dir> probe` reproduces the table from them |
| build evidence (per tree commit) | `tools/w4a8-release-0335/evidence-<sha10>/` — provenance, build log, image id, push log, registry digest |
| the failed attempts, kept | `evidence-cffc173495/` — the build log that carries **F2** (`:5067`), and the two earlier rc=125/rc=1 attempts (context path, gate 2) |
| gate sessions | `tools/w4a8-release-0335/specs/` (the rendered TOMLs) and the archived node results under `/srv/gpu-test-sessions/gpu-test-release0335-*` |
| the fetched results | `research/release-0335-gates/evidence/<session>/` |

## 7. The tag

**Not pushed**, and the two things a tag exists to name now both exist:

| | |
|---|---|
| the commit | `release/v0.35.0+justai1` @ `c83edda7dc`, pushed, signed |
| it configures | `CMakeLists.txt` balances and the wheel builds — `justai3`'s build ran the whole `build_ext` from this tree |
| it imports a Qwen4 model | `import vllm.models.qwen4_exp.amd.model` no longer raises `ImportError`; the image's identity gate prints `qwen4 OK (model in the registry, tool parser importable)` |
| it compiles `_rocm_C` | `torch_bindings.cpp` builds; the four op schemas are in the wheel |
| it serves | `justai3` loaded the W4A8 checkpoint, `SERVE_HEALTH_OK=1`, `GPU KV cache size: 3,703,823 tokens`, answered `PROBE_HTTP_CODE=200` (§3.5) |
| the gates | §3.1 numerics PASS, §3.2 census PASS at n = 16, §3.3 23/24 at n = 8, §3.4 measured, §3.5 PASS |
| the artifact | `v0.35.0-c83edda7dc-justai3` @ `sha256:edb1250847d7…922c36`, in Harbor |

What a tag would name that this run cannot vouch for: the W4A8 MoE kernel's
numerics against an external reference (§5), the Rust frontend as a server (§5),
and F4 (`numa_wrapper.sh` still not in `package_data`, so `--numa-bind` is
unusable — inherited from the base, not asked for by the production flag set,
and a `setup.py` change of its own).

Production is untouched: `justai150`, namespace `vllm`, is what serves, and this
release is not deployed by this run.
