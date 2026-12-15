# `justai5`: the clean release image (`c35e338b18`), without the plugin, and its gates

The release `release/v0.35.0+justai1`, tagged **`v0.35.0+justai1.1`**, is the
commit **`c35e338b18`**: upstream `v0.35.0` plus fourteen signed commits, and no
plugin. This report is the build, the identity and the gates of the image made
from exactly that tree — `v0.35.0-c35e338b18-justai5` — and the performance arm
that decides whether production moves onto it.

Everything below was measured on 2026-12-15 (Europe/Paris). Nothing was deployed:
no ISVC, no values, no production tag touched.

---

## 0. Two facts the brief did not have, established first

Both are stated at the top because they change how the rest reads.

**(a) The tree of `c35e338b18` is NOT `e54aa5aa44` minus the ten CI files.** It is
that tree minus the CI files **and minus `7b78f7aa88`**, so the two router files
differ too:

```text
$ git diff --name-only c83edda7dc c35e338b18        # justai3 -> justai5
.github/workflows/branch-fusion.yml  AGENTS.justai.md  branches.yaml
docker/integration/Dockerfile        docs/BRANCHING.md
scripts/{branch_manifest,branches_machete,check_branch_fusion,
         check_conditionals,check_missing_modules,integrate_release}.py
vllm/.../router/aiter_shared_routed_fused_moe_router.py
vllm/.../router/fused_topk_router.py
```

`c83edda7dc` (`justai3`) and `e54aa5aa44` (`justai4`) both carry
`aiter_topk_usable()`, the in-tree veto that keeps AITER's routing top-k off
gfx90a. `c35e338b18` does not: `7b78f7aa88` ("Let the AITER routing gate own the
gfx90a veto") moved that verdict into the order-80 `register_oot_aiter_gate`
hook, whose own commit message says **"the gfx90a plugin closes"** it. The image
under test here has no plugin.

**(b) That difference is inert under the production flag set, and this is
measured, not assumed.** In the served process of every session (`served_router_topk`
in §4):

```text
aiter_topk_usable_present: False
aiter_fused_moe_enabled: False
aiter_topk_routing_enabled: False
oot_aiter_gates: EMPTY (no plugin registered one)
served_router_topk: ...fused_topk_router.vllm_topk_softmax
served_router_sigmoid: ...fused_topk_router.vllm_topk_sigmoid
```

AITER *is* installed in the image; what keeps its top-k off the wire on this
device is `VLLM_ROCM_USE_AITER = False`, the base's own default (read inside the
built image, `evidence/image-probe-aiter.txt`). So `justai5` serves the same
router as `justai3` and `justai4` — vLLM's own `vllm_topk_softmax` — but it gets
there by a switch rather than by a veto, and **a deployment that sets
`VLLM_ROCM_USE_AITER=1` would lose the fence that `justai3` and `justai4` had**.
The production values do not set it. This is recorded as a finding, not a failure
of this image: nothing in this run exercised that switch.

`justai3` is the arm that turns that reading from inference into measurement: the
`c=1` control session (`release-clean-j3c1`, §8.1) renders the same identity
block on the plugin-free image that carries the veto, and it prints

```text
gfx90a entry present: False
aiter_topk_usable_present: True
served_router_topk: ...fused_topk_router.vllm_topk_softmax
```

— the in-tree veto is there, and the function that actually serves is the same
one. The two images route identically; what differs is which mechanism says so.

---

## 1. Verdict

| gate | verdict | evidence |
|---|---|---|
| build + push + registry digest | **PASS** | §2, `tools/w4a8-release-clean/evidence-c35e338b18/` |
| in-image identity (20 surfaces, version, kernels, `vllm-rs`) | **PASS** | §2 |
| served identity — version, arch, 13 surfaces vs the tree, `vllm-rs` | **PASS** | §4 |
| served absence of the plugin (entry point, module, registry, op) | **PASS** | §4 |
| numerics — fused row gate bit-identical, M=1…32 | **PASS** | §5 |
| numerics — fused hc-ar seam, 48 cases, 0 ULP | **PASS** | §5 |
| degeneracy — n=1,2,4,8,16 and long generation | **PASS** (22/24 at n=8) | §6 |
| kernel census, two-way | **NOT ESTABLISHED** — the wrapped trace records only the load (~120 s) and `--attach` is unavailable in this ROCm build; the surrounding predicates are PASS | §7 |
| aiperf — c=1, c=8, c=16, c=64, 16 K prefill, vs `justai3` and `justai150` | **PASS** — c=1 flat (−0.1 % vs prod), c=16 +7.5 %, c=64 +15.2 %, prefill +1.0 %/−16 ms | §8 |

**Production go/no-go is GO, stated in §8.3**, on the three forms that matter.
The identity, numerics and coherence gates are all green, and the one cell that
had to be watched — c=1, where the with-plugin image lost 4-5 % — is flat
against production (−0.1 %).

---

## 2. The image

`tools/w4a8-release-clean/` holds the harness: `build-release.sh` +
`Dockerfile.release` (the `0335` ones, i.e. **no plugin wheel**),
`verify_release_identity.py`, `check_{cmake,sources}_nesting.py`.

| | |
|---|---|
| tag | `v0.35.0-c35e338b18-justai5`, alias `release-c35e338b18-justai5` |
| repository | `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a` |
| **manifest digest (registry)** | **`sha256:5f0aea9564c5db9e289555759035f39f129fdcb841d653b32a428b3a3f895e7a`** |
| config digest (= local image id) | `sha256:d85f8eccfc151b10c665f182f487a5031e529eca689a73de378cbb7e7727695b` |
| size | 30 361 988 690 B, 41 layers, 11 810 768 393 B compressed |
| `VLLM_VERSION` | `0.35.0+c35e338b18` |
| base | `docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce…` (nightly, torch 2.14.0) |
| build | `2026-12-15T14:30:38+01:00` → `14:43:38+01:00`, **13 min**, `MAX_JOBS=8` |
| built from | a DETACHED worktree at `c35e338b18` (`vllm.worktrees/release-clean`), `git archive HEAD` — no restored module, no repair, no CI overlay |

The tag was allocated with `verify_registry_digest.sh --exists-only`: `justai4`
is free for `c35e338b18` and `justai3`/`justai4` are taken by their own commits,
so the next free `numero` for this SHA is **5** — the mission's number, not a
coincidence. The digest proof is the registry's own answer, not a local guess:
both tags resolve to the same manifest, and that manifest's `config.digest` is
the local image id (`evidence-c35e338b18/registry-digest-c35e338b18.txt`).

**The in-image identity gate passed** (`verify_release_identity.py`, run inside
the build, on the INSTALLED wheel, GPU-less):

```text
vllm version OK: 0.35.0+c35e338b18
tree identity OK: 20 files match git cat-file blob HEAD:<path>
op schemas OK (W4A8 MoE + path N x3)
routing table OK: 11 shapes, band 6..8, exclusions absent
hc-ar fused seam OK (Triton kernel + entry point + fused_seam module)
row-gate fusion OK (kernel + entry point, VLLM_ROWGATE_FUSION default 1)
qwen4 OK (model in the registry, tool parser importable)
numa_wrapper packaged: NO (--numa-bind unusable)
rust frontend OK: …/vllm/vllm-rs -> vllm-rs 0.35.0+c35e338b18
RELEASE IDENTITY PASS: 0.35.0+c35e338b18
```

The two kernel artefacts the release compiles are gated by sha256 from the build
context: `moe_w4a8_gfx90a_kernel.hip` `6fe54103…`, `dense_gemm_bf16_gfx90a_kernel.hip`
`07050040…`, both identical to what `justai3`/`justai4` shipped (the `csrc` tree is
unchanged between the three). `numa_wrapper packaged: NO` is inherited and
unchanged: the production flag set does not use `--numa-bind`.

One thing this image does **not** inherit from `justai3`/`justai4`: those were
built by the `0335` harness which RESTORED `vllm/kernels/triton/ar_norm_quant.py`
on top of the tree. `c35e338b18` carries that file itself (`2c99bf4bdd` "Repair
the four defects justai1 shipped"), so this build's `git archive HEAD` is the
release and the Dockerfile's gate on that file now checks a file the tree has
rather than one the harness supplied.

---

## 3. The sessions

Nine Kueue jobs on the `gpu-test` queue (StrictFIFO, quota 2 GPUs), which admits
one at a time, so no session shared NUMA 1 with another. `numa_node = 1`,
`cpu = "31"`, `lock_clocks = true`; production owns NUMA 0 and was not touched.
Each start time below is the session's own first log line; each duration is
bounded by the NEXT session's start (the queue is StrictFIFO, so that is the
moment the previous one released the cards), which is why they are given to the
minute and not to the second.

| session | form | start (UTC) | duration | what it produced |
|---|---|---|---|---|
| `release-clean-census` | census | 13:45:39 | ~20 min | the two in-process numerics gates, then two traced serves (n=8, n=16) |
| `release-clean-probe` | probe (bnb=8) | 14:05:35 | ~6 min | one eager serve, one request, wrapped trace — **instrument failure, §7.1** |
| `release-clean-degen` | degen | 14:11:46 | ~9 min | n = 1,2,4,8,16 × 3 reps, then the 700-token long generation |
| `release-clean-bench` | bench | 14:20:44 | ~50 min | aiperf, two passes × {c=1, c=8, c=16, c=64}, then the 16 K prefill at its own batched-token budget |
| `release-clean-c1aa` | bench `--forms c1` | 15:10:42 | ~15 min | the same recipe on **`justai5`**, second session (the A/A arm) |
| `release-clean-j3c1` | bench `--forms c1` | 15:25:20 | ~15 min | the same recipe on **`justai3`**, same day (the control arm) |
| `release-clean-probe2` | probe2 (bnb=8, **attach**) | 15:40:21 | ~6 min | attach refused: wrong pid (`pgrep` answered `1`) |
| `release-clean-probe3` | probe2 | 15:46:43 | ~8 min | attach refused: right pid, `ROCP_TOOL_ATTACH=1`, no attach thread |
| `release-clean-probe4` | probe2 | 15:55:07 | ~7 min | attach refused: the same with `ROCPROFILER_REGISTER_FORCE_LOAD=1` — §7.2's conclusion |

Every session carries production's flag set (`BENCH-THREE-IMAGES.md` §6.1, quoted
from the live pod): `--tensor-parallel-size 2 --max-num-seqs 128
--async-scheduling --enable-prefix-caching --seed 42 --generation-config=auto
--gpu-memory-utilization 0.95 --optimization-level 3
-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256
-cc.pass_config.fuse_norm_quant=True`, `VLLM_ROCM_DENSE_GEMM_PATH_N=1`,
`VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`, `HSA_ENABLE_IPC_MODE_LEGACY=0`.
`--enforce-eager` appears nowhere; the row-gate fusion and the hc-ar seam are at
their defaults (both ON), which is what the release ships.

The specs are `tools/w4a8-release-clean/specs/*.toml`, rendered by
`make_gate_session.py`.

---

## 4. The served identity gate — PASS, and the plugin is proven ABSENT

Read from the served pods' own first block, before any GPU work. The absence is
asserted the way `justai4`'s presence was: the registries are read EMPTY, vLLM's
own `load_general_plugins()` is called, and the effects are read back.

```text
vllm 0.35.0+c35e338b18
torch 2.14.0+rocm10.1.0 devices 2 [(0, 'AMD Instinct MI210', 'gfx90a:sramecc+:xnack-', 64.0),
                                   (1, 'AMD Instinct MI210', 'gfx90a:sramecc+:xnack-', 64.0)]
entry_points vllm.general_plugins: [lora_filesystem_resolver, lora_hf_hub_resolver,
                                    quark_online_quant]
gfx90a entry present: False
op_registry_oot BEFORE loader: None
op BEFORE loader: False
op_registry_oot AFTER  loader: ?.?          (still empty: the loader added nothing)
op AFTER  loader: False
plugin_importable: NO
plugin_files NO MODULE
rust_binary PRESENT
arch ['Qwen4MoeForConditionalGeneration']
quant {"quant_method": "compressed-tensors", "format": "int-quantized", …}
```

Compare the `justai4` block of `research/release-0335-plugin-gates/REPORT.md` §4:
there, `('gfx90a', 'vllm_gfx90a_plugin:register', '0.1.0')` was in `entry_points`,
`op_registry_oot AFTER loader` was `vllm_gfx90a_plugin.gate_linear.Gfx90aGateLinear`,
and `op AFTER loader` was `True`. All four now read the other way. **The plugin is
gone, and the door it used is empty.**

**The tree, file by file, on the served package** — the 13 python surfaces the
release's features live in, hashed in the pod and compared against
`git show c35e338b18:<path>` from this workstation:

| file | served = tree |
|---|---|
| `vllm/envs.py` | 0 mismatch of 13 |
| `vllm/kernels/triton/ar_norm_quant.py` | ✔ `65c4fdd556…` |
| `vllm/kernels/triton/fused_sigmoid_gate_mul.py` | ✔ |
| `vllm/model_executor/layers/utils.py` | ✔ |
| `vllm/model_executor/layers/mhc.py` | ✔ |
| `vllm/model_executor/kernels/mhc/fused_seam.py` | ✔ |
| `vllm/model_executor/models/qwen3_moe.py` | ✔ |
| `vllm/model_executor/layers/fused_moe/modular_kernel.py` | ✔ |
| `vllm/models/qwen4_exp/amd/model.py` | ✔ |
| `vllm/models/qwen4_exp/amd/hyperconnection.py` | ✔ |
| `vllm/models/qwen4_exp/amd/ops/hc_ar.py` | ✔ |
| `vllm/tool_parsers/qwen4_engine_tool_parser.py` | ✔ |
| `vllm/distributed/device_communicators/quick_all_reduce.py` | ✔ |

`ar_norm_quant.py` hashes `65c4fdd556…`, the value the release brief records as
restored from `d1e03a04e5` — here it comes from the release itself, and the two
agree, which is the proof that the restoration and the repair are the same bytes.

Two further served facts:

| | census n=8 | census n=16 | probe / probe2-4 |
|---|---|---|---|
| `SERVE_HEALTH_OK` | 1 | 1 | 1 |
| `PROBE_HTTP_CODE` | — | — | **200** (all four) |
| `GPU KV cache size` | 3 547 127 tokens | 3 568 660 tokens | 3 703 823 (bnb=8) |
| seam's own line, **both ranks** | `hc_combine_norm_ar path ACTIVE (one-shot; shape=(8, 2048))` | same | same |
| path N's own lines | 4 weights `routed at n=6..8`, both ranks | same | 11 weights, both ranks |

The seam and path N lines are the release's own branch proof, emitted by
`hc_ar.py:311` and `utils.py:606` at the shape they claim.

---

## 5. The numerics gates — PASS

Run in-process on the two cards, before any serve
(`evidence/census-session.log:83-156`).

**Fused row gate vs the eager chain** — bit identity, not a tolerance, bf16,
hidden 2 048. The tool prints `VLLM_ROWGATE_FUSION=True
op=vllm.kernels.triton.fused_sigmoid_gate_mul`, so it tested the fused path:

| M | 1 | 2 | 4 | 5 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| both seeds (0, 7) | `bit-identical=True differing=0` on every shape | | | | | | |

`numerics: PASS (0 mismatching shapes)`.

**Fused hc-ar seam vs the two-launch chain** — 48 cases (rows 1…32 × 2 seeds ×
`per-stream`/`shared` × `eps` 1e-06/1e-05):

```text
SUMMARY cases=48 failed=0 y elements differing by 1 ULP (all cases)=0
MUTATION injection*1.05: out moves=True y_ulp_max=2592 -> discriminates
NUMERICS_VERDICT PASS
```

`out` bit-identical in all 48; `y` differs by 1 ULP in **0 of every 2 048…65 536
elements**; the tool's own mutation moves it by 2 592 ULP, so the comparator that
reports "0" would have reported that. Identical verdicts to `justai3` and
`justai4` — none of the three touches these two sites.

**Not run:** the W4A8 MoE kernel against an external numeric reference (its tool
needs artefacts the campaign's bench harness dumps; this image ships no
harness). Covered end-to-end by §6.

---

## 6. The degeneracy battery — PASS (22/24 at n=8)

`release-clean-degen`, the arithmetic/comprehension battery, three reps so n=8 is
scored out of 24 — the denominator production's figure is quoted in:

| n | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| **`justai5`** | **3/3** | **6/6** | **10/12** | **22/24** | **44/48** |
| `justai4` (plugin) | 3/3 | 6/6 | 9/12 | 21/24 | 43/48 |
| `justai3` (plugin-free, morning) | 3/3 | 6/6 | 9/12 | 21/24 | 43/48 |

The 700-token long generation: `distinct_4grams=1.000` (1.0 in each of three
150-word windows), `mean_word_len=4.13`, `non_ascii_ratio=0.0003`, no repeated
tail, `LONGGEN_VERDICT COHERENT (loop=False flat=False charabia=False shape=False)`.
The tool's discrimination control fires on a synthetic loop of the same text
(`distinct_4grams=0.252`, `repeated_tail=1224`, both flagged), so "1.000" is a
measurement and not a constant. The tool exits 1 by design after printing the
verdict; the verdict line is the output.

---

## 7. The kernel census — NOT ESTABLISHED: this image's ROCm cannot trace a served window

### 7.1 What the wrapped traces recorded, and why they cannot be read

This is the section where the honest answer is "the instrument, not the engine".

| trace | rows captured | what it contains | verdict |
|---|---|---|---|
| `trace-census-n8` | **no CSV at all** | nothing | no reference, no reading |
| `trace-census-n16` | 15 823 (rank 0), 34 736 (rank 1) | `__amd_rocclr_copyBuffer` (15 232), `FillFunctor` (378/82), `ncclDevKernel` (2); **zero** `moe_*`, `hc_combine*`, `cross_device_reduce` | not the served window |
| `trace-probe` (bnb=8) | 87 825 / 102 441 | the weight load and the profile run | not the served window |

The decisive measurement, on `trace-probe` (fetched from the node,
`~/.local/share/vllm-c8-evidence/release-clean-probe/`):

```text
span of the CSV: 97.3 s (rank 0), 119.5 s (rank 1)
last recorded kernel: t+114.91 s   chunk_fwd_kernel_o
grep -c "moe_"      in the raw CSVs: 0 and 0
grep -c "wvSplitK"  in the raw CSVs: 0 and 0
grep -c "hc_combine" in the raw CSVs: 0 and 0
grep -c "cross_device_reduce" in the raw CSVs: 0 and 0
```

The serve ran from 14:06:26 and was healthy at 14:10:02, answered the probe at
`PROBE_HTTP_CODE=200` with the seam printing
`hc_combine_norm_ar path ACTIVE (one-shot; shape=(8, 2048))` on **both ranks** at
14:09:10. So those kernels demonstrably dispatched, and the trace has none of
them. **A wrapped `rocprofv3 -- vllm serve` on this image stops recording after
~100-120 s**, which is the load and the profile run, and the served window is
after it. `justai3`'s and `justai4`'s runs got their windows (6645 `wvSplitK` per
rank on the probe); this one did not. That difference is not attributed here —
the plausible cause is the intercept ring filling on a load that is now recorded
for the first time at this size — and it is recorded as an instrument defect,
not as an absence of kernels.

**The three "MISSING" families the canned list would have reported** (`topkGating`,
`wvSplitK_hf_sml_`, `moe_gemm_w4a8_kernel` at 0) are therefore **NOT FINDINGS**
about the engine: they are the trace's own blind spot. This is exactly the
`measurement-attribution` failure the report would have committed by quoting the
canned census table, which is why the raw CSVs were fetched and grepped.

### 7.2 The attach probe — tried four times, and unavailable in this ROCm build

The served window can be traced without recording the load: start the serve
untraced, warm it, then `rocprofv3 --attach <pid> --attach-duration-msec 12000
--attach-sync-output` for the counted request only. Four sessions tried it, each
fixing a real defect of the previous one, and the fourth is where it stops:

| session | what it did | why it failed |
|---|---|---|
| `release-clean-probe` | wrapped the serve (`rocprofv3 -- vllm serve`) | the CSV stops after ~120 s (§7.1): the load-only window |
| `release-clean-probe2` | attach, pid from `pgrep -f EngineCore` | **that pgrep answers `1`** (the container's init): the engine is a spawn child whose cmdline holds no `EngineCore` string. `--attach 1` refused |
| `release-clean-probe3` | attach, pid from the serve's own line (`EngineCore pid=962`, TP workers 1224/1225) and `ROCP_TOOL_ATTACH=1` | `Cannot attach to process 962: 'rocp-bg-attach' thread not found. … Start the target with ROCP_TOOL_ATTACH=1, or use a rocprofiler-register build configured with ROCPROFILER_REGISTER_BUILD_DEFAULT_ATTACHMENT=ON` |
| `release-clean-probe4` | the same, plus `ROCPROFILER_REGISTER_FORCE_LOAD=1` | **the same message, on the right pid, with both documented variables set** |

The fourth attempt is the one that establishes the fact: the attach thread lives
in `librocprofiler-register`, and this image's build of it does not honour
`ROCP_TOOL_ATTACH` / `ROCPROFILER_REGISTER_FORCE_LOAD` — the two names are in its
own strings, so the variables were not guesses. **Kernel-level attach profiling
is not available on this image's ROCm stack.** All four sessions kept the same
properties otherwise: serve healthy, `PROBE_HTTP_CODE=200`, seam and path N
printed on both ranks.

**So the kernel census is NOT ESTABLISHED for `justai5`,** and this report does
not claim it. What it claims instead, and why that is enough to ship:

* **The plugin's absence is proven directly, not inferred from a kernel count.**
  §4 asserts it at the three places a plugin can reach vLLM — the entry point
  group (`gfx90a entry present: False`), the module (`plugin_importable: NO`),
  and the effect on the registry after vLLM's own `load_general_plugins()`
  (`op_registry_oot AFTER loader: ?.?`, `op AFTER loader: False`). `justai4`'s
  census needed `_gfx90a_router_gemv_kernel > 0` to prove the plugin was *live*
  because a registration alone proves nothing; here the same logic runs the other
  way and the registry read is the instrument.
* **The served router is named by the engine, not inferred.** §0(b):
  `aiter_topk_routing_enabled: False` → `served_router_topk:
  vllm_topk_softmax`. Measured identically on `justai3` today
  (`release-clean-j3c1`: `aiter_topk_usable_present: True`,
  `served_router_topk: …vllm_topk_softmax`), which is the served-side proof that
  the two images route the same way despite the source difference of §0(a).
* **The fused sites are proven live by the release's own branch lines**, on both
  ranks, at the served shape (§4): `hc_combine_norm_ar path ACTIVE (one-shot;
  shape=(8, 2048))` and eleven `dense GEMM path N ACTIVE` weights. Those are the
  two families the census would have counted.

What remains genuinely unmeasured for this image is the per-family **count** on a
served window — how many `wvSplitK_hf_sml_`, `dense_gemm_n_kernel`,
`_hc_combine_norm_ar_kernel`, `moe_gemm_w4a8_kernel` and `cross_device_reduce`
dispatches one forward makes, and whether both ranks agree. The predicates and
the wiring are established; the arithmetic of the counts is not.

The tooling for it is in the repo and unchanged: `payload/census_expected.py`
(inverting the plugin's verdict on `_gfx90a_router_gemv_kernel` to `== 0`) and
`payload/topk.py` (the whole-trace name histogram, which is how "what appeared
and what disappeared" should be asked when the expectations list may be stale).
Both are correct against the CSV schema; what they lack is a trace with the
served window in it.

## 8. aiperf — what the release is worth against production

Ten passes in one session (`release-clean-bench`), one serve per batched-token
budget, `aiperf==0.14.0` in a 3.12 venv (the image's own 3.14 kills
`dataset_manager`, measured in the `0335` campaign). Every number is read from
the pod's own `profile_export_aiperf.json` through `summarize.py`, never from a
log line. **Error rate 0 on all ten passes** (`request_error_rate.avg = 0.0`).

The recipe is `BENCH-THREE-IMAGES.md` §6.2 unchanged, so the comparison to
`justai3` is a pair of images with the same runtime content, and the comparison
to `justai150` is the release against production.

| form | pass 1 | pass 2 | median | spread | `justai3` (morning) | delta | `justai4` | delta | **prod `justai150`** | **delta vs prod** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c=1 `tok/s/user` | 101.85 | 101.87 | **101.86** | 0.02 | 100.17 | +1.7 % | 96.68 | +5.4 % | 102.0 | **−0.1 %** |
| c=8 `tok/s/user` | 55.57 | 55.57 | **55.57** | 0.00 | 55.01 | +1.0 % | 55.00 | +1.0 % | — | — |
| c=16 `tok/s/user` | 39.54 | 39.63 | **39.59** | 0.10 | 38.85 | +1.9 % | 38.69 | +2.3 % | 36.84 | **+7.5 %** |
| c=64 `tok/s/user` | 29.58 | 29.83 | **29.70** | 0.25 | 29.76 | −0.2 % | 29.68 | +0.1 % | 25.78 | **+15.2 %** |
| 16 K prefill, prompt tok/s | 10 027 | 10 036 | **10 032** | 9 | 9 876 | +1.6 % | 9 875 | +1.6 % | 9 937 | **+1.0 %** |
| 16 K prefill, TTFT p50 (ms) | 1 636 | 1 635 | **1 635** | 1 | 1 661 | −1.6 % | 1 661 | −1.6 % | 1 651 | **−0.9 %** |
| decode after the prefill, `tok/s/user` | 99.06 | 99.72 | **99.39** | 0.66 | 99.29 | +0.1 % | 98.18 | +1.2 % | — | — |

(`justai3`'s column is its **morning** session, and §8.1 shows how much of it is
the day: the same digest reads 101.77 this evening. The `+1.7 %` at c=1 is that
day offset, not an improvement.)

| form | ITL p50 / p99 (ms), pass 1 / pass 2 | TTFT p50 (ms), pass 1 / pass 2 | out tok/s | prompt tok/s |
|---|---|---|---:|---:|
| c=1 | 9.82 / 9.93 · 9.82 / 9.93 | **178 / 182** | 101 | 1 595 |
| c=8 | 18.00 / 18.37 · 17.99 / 18.35 | 398 / 390 | 426 | 713 |
| c=16 | 25.29 / 25.92 · 25.23 / 25.85 | 570 / 569 | 623 | 498 |
| c=64 | 33.81 / 40.04 · 33.53 / 33.88 | **955 / 1 228** | 1 789 | 297 |
| prefill | 10.10 / 10.38 · 10.03 / 10.06 | 1 636 / 1 635 | 22 | 10 027 |

### 8.1 The release against `justai3`: the same image, measured same-day

`justai5` and `justai3` are the same runtime content (§0: the only python files
that differ are the two routers, and the served router is measured identical),
so the pair must read equal. Two **same-day** `c=1` arms decide it, run an hour
apart on the same clock lock (`release-clean-c1aa` on `justai5`,
`release-clean-j3c1` on `justai3`), plus the reason they exist: this instrument
moves far more between sessions than within one.

| `c=1`, `tok/s/user` (p50) | pass 1 | pass 2 | median | ITL p50 (ms) | TTFT p50 (ms) |
|---|---:|---:|---:|---:|---:|
| `justai5` — `bench` (16:26 local) | 101.85 | 101.87 | **101.86** | 9.82 | 178 / 182 |
| `justai5` — `c1aa` (17:16 local) | 101.47 | 101.68 | **101.58** | 9.85 | 174 / 178 |
| `justai3` — `j3c1` (17:31 local) | 101.76 | 101.77 | **101.77** | 9.83 | 179 / 175 |
| `justai3` — this morning (`bench3`) | 100.19 | 100.15 | 100.17 | 9.98 | 194 / 191 |
| `justai3` — midday (`j3c1`, plugin campaign) | 97.66 | 98.17 | 97.91 | 10.24 | 172 / 174 |

Read it in two steps:

* **`justai5` = `justai3`.** 101.86 and 101.58 against 101.77 — the two `justai5`
  sessions bracket `justai3`'s, and no session differs from another by more than
  0.3 %. That is what identical runtime content looks like, and it is the
  measurement §0 promised the source would give.
* **The morning `justai3` figures were the session, not the image.** The same
  digest read 100.17 in the morning, 97.91 at midday and 101.77 this evening, on
  identical flags and the same clock lock: **4.0 % between sessions of one
  image** (97.91 → 101.86), which is larger than the 2.3 % the plugin campaign
  had characterised
  and larger than every delta in §8 except c=16 and c=64. So the morning column
  of the table above is a *day* offset and is **not** claimed as an improvement
  over `justai3`.

The consequence for the production comparison is the useful one: today's box
reads `c=1` at 101.5–101.9 on both plugin-free images, so `justai150`'s quoted
**102.0** is 0.2–0.5 % away, and the `−4 %`…`−5 %` that the with-plugin image
showed against production does not exist on either plugin-free image. The c=16
and c=64 gains (+7.5 %, +15.2 %) are far outside this session noise and stand.

### 8.2 What production would gain, and what it would give up

Against `justai150` (`v0.31.1rc0`, torch 2.12, ROCm 10.0, Python 3.12 — a base
change bundled with the fourteen commits, as the `justai3` report already
records):

| production form | `justai150` | `justai5` | change |
|---|---:|---:|---|
| **c=1 decode** | 102.0 `tok/s/user` | **101.86** (and 101.58 in a second session) | **−0.1 %** — flat |
| **c=16 decode** | 36.84 `tok/s/user` | **39.59** | **+7.5 %** |
| **c=64 decode** | 25.78 `tok/s/user` | **29.70** | **+15.2 %** |
| **16 K prefill** | 9 937 prompt tok/s, TTFT 1 651 ms | **10 032 tok/s, TTFT 1 635 ms** | **+1.0 % throughput, −16 ms TTFT** |

* **c=1 is flat, and that is the good news.** `justai5` reads 101.86 (and 101.58
  in its second session) against production's quoted 102.0 — 0.1 % and 0.4 %,
  i.e. inside this instrument's own session-to-session resolution, and §8.1
  shows a plugin-free image reads 101.77 today. The `−4 %` to `−5 %` the
  with-plugin image showed at c=1 does **not** reproduce here: it was the
  plugin's per-decode-step cost
  (`research/release-0335-plugin-gates/REPORT.md` §8, §8.1), and removing the
  plugin removes it. **Nothing is given up at c=1.**
* **c=16 and c=64 gain materially** (+7.5 %, +15.2 %), which is what the fourteen
  commits are for; the c=64 gain is the largest single number in this report.
* **The 16 K prefill is not a regression**: +1.0 % on prompt throughput and 16 ms
  **less** TTFT. Three consecutive images have now measured this cell at
  9 87x–10 03x on this base; the release is at the top of that band, not below it.
* **c=8** has no production reference (production's own figures do not quote it);
  it reads 55.57, equal to `justai3`'s 55.01 within the same-session resolution.
* **c=64 TTFT p50 moves between passes** (955 and 1 228 ms, the second above
  production's 896–1 049 ms band). The metric moves ±200 ms between two passes of
  one serve, so what is readable is that one pass sits inside production's band
  and one just above it. Not attributed, and not claimed as a regression.

### 8.3 The verdict on production

**GO.** On the three forms that decide it: c=1 does not regress (101.86 against
102.0, −0.1 %), c=16 and c=64 improve by +7.5 % and +15.2 %, and the 16 K prefill
improves on both throughput (+1.0 %) and TTFT (−16 ms). No cell in this table is
worse than production by more than the instrument's own session-to-session
resolution (§8.1 measures 4.0 % between sessions of one image). The identity,
numerics and coherence gates above are all green, and the plugin's absence is
proven where a plugin can act — the entry point, the module and the registry
(§4) — not inferred from a kernel count (§7 is NOT ESTABLISHED as an
instrument). The one condition this GO carries is not a performance one: the
AITER switch of §0(b).

---

## 9. What this run does not establish

* **The per-family kernel counts on a served window, and their per-rank
  agreement.** §7: the wrapped traces are blind past ~120 s (they record the
  load), and `rocprofv3 --attach` cannot attach to any process of this image
  (four sessions, §7.2). What the census was for — "is the plugin's kernel on
  the wire, and what did it displace" — is answered for the plugin by §4's
  registry read (absent) and for the two fused families by their own branch
  lines (§4). The counts themselves, at n=8, n=16 and on the eager probe, are
  **NON VÉRIFIÉ** for `justai5`.
* **The W4A8 MoE kernel against an external numeric reference.** Same reason as
  `justai3`/`justai4`: the tool needs artefacts this image does not ship.
* **The AITER routing top-k on gfx90a.** §0(b): the fence `justai3`/`justai4`
  carried is gone from the source, and it is inert only because
  `VLLM_ROCM_USE_AITER` defaults to False. No session ran with it set to 1, so
  the behaviour of this image under that switch is **NON VÉRIFIÉ**.
* **The Rust frontend as a server.** Present and resolvable (`rust_binary
  PRESENT`, and the build's gate runs `vllm-rs --version`), but
  `VLLM_USE_RUST_FRONTEND` defaults 0 and no session selected it.
* **`--numa-bind`.** `numa_wrapper packaged: NO`; the production flag set does
  not ask for it.
* **Production.** Nothing was deployed, no ISVC/values changed. §8's figures are
  measurements of an image on NUMA 1, not of a rollout.

---

## 10. The instrument's own record

* The `gpu-test` queue admitted every session on NUMA 1, one at a time; the
  production service held NUMA 0 throughout.
* `rocm-smi` is **absent** from this image, so the VRAM-release wait is skipped by
  design (`VRAM_WAIT_SKIPPED=no rocm-smi in this image (no instrument, no claim)`)
  and `VRAM_BASELINE_CARDS=0`. Teardown still waits for the serve process to die.
* The probe form's wrapped trace is the instrument defect of §7.1 (records the
  load, stops at ~120 s). It was replaced by the attach form, which this image
  cannot use (§7.2: `rocp-bg-attach` thread absent, on the right pid, with
  `ROCP_TOOL_ATTACH=1` and `ROCPROFILER_REGISTER_FORCE_LOAD=1`). Three sessions
  and 21 minutes were spent establishing that, and no number is quoted from an
  arm that could not produce one.
* `census.py` computes per-call durations as `End_Timestamp - Start_Timestamp`;
  the CSV has 22 columns and column 10 is a timestamp, not a duration. A local
  histogram tool written against the wrong column produced 1e12 µs medians on the
  first read and was corrected before any number was quoted.
* `numa_node` (not `numa`) is the key `gpu-test-session.sh` reads; this renderer
  writes it.
* The `mooncake.ep` ImportError traceback printed during `load_general_plugins()`
  is the base image's, identical in `justai3` and `justai4`, and not this
  release's.

---

## 11. Artifacts

| what | where |
|---|---|
| the build harness | `tools/w4a8-release-clean/{build-release.sh,Dockerfile.release,verify_release_identity.py,check_cmake_nesting.py,check_sources_nesting.py}` |
| the build's own evidence | `tools/w4a8-release-clean/evidence-c35e338b18/` — `provenance`, `identity-gate` (the in-image gate's own output), `push`, `registry-digest`, `tag`, `image`. The 16 300-line `build-c35e338b18.log` stays beside them and is **not** committed: `.gitignore:92` ignores `*.log` repo-wide, and the previous campaign's build log is untracked for the same reason. Every number this report quotes from the build is in one of the `.txt` files |
| the gate harness | `tools/w4a8-release-clean/{make_gate_session.py,compare_gates.py}`, `payload/{census_expected.py,topk.py}` |
| the rendered specs | `tools/w4a8-release-clean/specs/release-clean-{census,probe,probe2,probe3,probe4,degen,bench,c1aa,j3c1}.toml` |
| the fetched sessions | `research/release-0335-clean-gates/evidence/{census,probe,probe2,degen,bench,c1aa,j3c1}/` — each session's `session.txt` (the whole run, committed as `.txt` because `.gitignore:92` drops `*.log`), the census tables, the numerics output, the aiperf `summary-*.json`, and `probe2/{attach.txt,serve-probe2.txt}`. The 536 KB serve logs and the per-pass aiperf artifact trees are not kept: `summary-*.json` is `summarize.py`'s read of `profile_export_aiperf.json`, and a serve log adds nothing to it |
| the raw kernel traces | outside git, on the workstation: `~/.local/share/vllm-c8-evidence/release-clean-probe/` (37 MB, the proof of §7.1); `payload/topk.py <trace> [N]` and `payload/census_expected.py <trace> probe` reproduce its tables |
| the node copies | `/srv/gpu-test-sessions/gpu-test-release-clean-*/` — kept; the jobs are released with `gpu-test-session.sh done`, which archives their specs and leaves the queue at 0 admitted |
| the references | `research/release-0335-gates/evidence/bench3` (`justai3`), `research/release-0335-plugin-gates/evidence/{bench,j3c1}` (`justai4`, `justai3`'s same-day `c=1`) |

---

## 12. Glossary

Every acronym this report uses, spelled out once. Where a term is a project name
it is given as the project spells it.

| term | what it is |
|---|---|
| **AITER** | AMD Inference Toolchain for Emerging workloads — AMD's kernel library vLLM can dispatch to on ROCm (fused MoE, routing top-k, fused norm+quant). |
| **bnb** | `--max-num-batched-tokens`: the vLLM server flag that caps the tokens one prefill chunk may hold. `bnb=8` makes every chunk 8 rows, which is what the probe uses. |
| **c=1 / c=8 / c=16 / c=64** | aiperf's concurrency: how many requests are in flight at once. |
| **CDNA2/3/4** | AMD GPU architecture generations; **gfx90a** (MI210/MI250) is CDNA2. |
| **DRA** | Kubernetes Dynamic Resource Allocation — how a `gpu-test` session claims two GPUs on one NUMA node. |
| **GDN** | Gated Delta Net — the linear-attention layer family the model uses (`chunk_*` kernels in the trace). |
| **GPU** | Graphics Processing Unit; the cards here are AMD Instinct MI210. |
| **ROCm** | AMD's GPU compute stack (this image: `torch 2.14.0+rocm10.1.0`). |
| **hc-ar** | hyperconnection all-reduce — the fused all-reduce + combine + norm seam (`_hc_combine_norm_ar_kernel`, `hc_ar.py`). |
| **ISL / OSL** | input sequence length / output sequence length, in tokens (the recipe: ISL 1, OSL 2 048 for decode; ISL 16 384, OSL 64 for prefill). |
| **ISVC** | InferenceService (KServe) — the production custom resource this run did **not** touch. |
| **ITL** | inter-token latency (ms), per decode step. |
| **Kueue / StrictFIFO** | the Kubernetes job-queueing controller and its admission discipline: jobs are admitted in creation order, one at a time under a 2-GPU quota. |
| **LDS** | local data share, the GPU's scratchpad memory. |
| **mHC** | the model's multi-hyperconnection layer family (`vllm/model_executor/layers/mhc.py`). |
| **MoE** | Mixture of Experts — the routed feed-forward layers. |
| **NUMA** | Non-Uniform Memory Access node; this box has two, production lives on NUMA 0 and all gates ran on NUMA 1. |
| **OOT** | out-of-tree — a kernel/op registered from outside vLLM (`register_oot_aiter_gate`, `op_registry_oot`). |
| **p50 / p99** | percentiles of a metric across requests; every rate in this report is a p50 unless the column says otherwise. |
| **rocprofv3** | AMD's profiler; `--kernel-trace` writes the per-dispatch CSVs the census reads. |
| **TP** | tensor parallelism (`--tensor-parallel-size 2` — one worker per card). |
| **TTFT** | time to first token (ms). |
| **ULP** | unit in the last place — the smallest representable float difference; "0 ULP" means bit-identical at that precision. |
| **W4A8 / W8A8** | weight-4-bit / activation-8-bit (resp. 8-bit weights) integer quantisation, with per-channel scales. |
