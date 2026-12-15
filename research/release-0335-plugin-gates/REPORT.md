# `justai4`: the release image with the router-bf16 plugin, and its GPU gates

`v0.35.0-e54aa5aa44-justai4` is the release tree `release/v0.35.0+justai1` @
`e54aa5aa44` — which is `c83edda7dc`, the `justai3` image, plus two documentation
files — built with `vllm-gfx90a-plugin` @ `14fe5779af` installed. The build, the
push and the **static** identity gate were already PASS
(`tools/w4a8-release-plugin/evidence-e54aa5aa44/README.md`), and that evidence
records one thing it could not prove: *"The bf16 router kernel actually launching
on gfx90a is NOT verified by this evidence — needs a GPU run."*

This report is that GPU run. Five `gpu-test` sessions on `aragorn`, NUMA 1, TP=2,
GPU clocks locked by each session's own sidecar, production (NUMA 0) untouched
throughout; the plugin's own kernel is on the wire, counted per rank, and its
arrival is paired against the `justai3` image built from the same tree without the
plugin.

Measured 2026-12-15, 10:49 → 12:00 UTC and then the bench session (Europe/Paris
11:49 → …), one Kueue job at a time on the two cards of NUMA 1 (`0000:c3:00.0`,
`0000:e3:00.0`, both `numa_node=1` in `/sys`, verified after the fact; clock lock
acked `6 7`).

Glossary — **aiperf**: the load generator (pinned 0.14.0). **AR**: all-reduce.
**BDF**: the PCI bus/device/function address of a card. **bf16**: bfloat16.
**c=N**: the number of concurrent streams. **CDNA2 / gfx90a**: the MI210
architecture. **DRA**: Kubernetes dynamic resource allocation, the GPU claim.
**hc / hc-ar**: the *hyperconnection* residual block and its fused all-reduce seam.
**ISL / OSL**: input and output sequence length. **ITL**: inter-token latency.
**Kueue**: the Kubernetes job queue that arbitrates the GPUs. **MoE**: mixture of
experts. **NUMA**: non-uniform memory access domain. **prefill**: the
prompt-processing phase. **rocBLAS**: AMD's BLAS. **rocprofv3**: AMD's kernel
profiler. **router GEMV**: the gate that picks the 8 experts per token, the kernel
this plugin replaces. **TP**: tensor parallel. **TTFT**: time to first token.
**ULP**: unit in the last place. **W4A8**: 4-bit weights, 8-bit activations.

---

## 1. Verdict

**Every gate that can be passed on this image is PASS, and the plugin's kernel is
proven on the wire two-way.** One gate is one-sided for an instrument reason
(`n=16` decode trace, rank 1 captured nothing — the same defect `justai3`'s trace
had), and the two-way proof is taken where the instrument works: the `bnb=8` probe.

| gate | verdict | the number it rests on |
|---|---|---|
| **served identity** | **PASS** | `vllm 0.35.0+e54aa5aa44`, `SERVE_HEALTH_OK=1`, `GPU KV cache size: 3 547 127 tokens`, `PROBE_HTTP_CODE=200` |
| **plugin loaded in the serve** | **PASS** | entry point `gfx90a -> vllm_gfx90a_plugin:register` (0.1.0); registries EMPTY before `load_general_plugins()`, `GateLinear -> Gfx90aGateLinear` after; `ON_GFX90A=True`, shape `(2048, 256)` supported |
| **numerics: fused row gate** | **PASS** | M = 1…32, both seeds, `bit-identical=True differing=0` on every shape |
| **numerics: hc-ar fused seam** | **PASS** | 48 cases, `out` bit-identical, `y` 1-ULP-differing **0 of 2 048…65 536**, mutation `× 1.05` moves `y` by 2 592 ULP (the comparator discriminates) |
| **census: plugin kernel on the wire** | **PASS (two-way)** | `_gfx90a_router_gemv_kernel` **960 per rank**, both ranks, = `topkGating` 960 per rank = 24 forwards × 40 MoE layers |
| **census: the families it displaced** | **PASS, exact** | `wvSplitK_hf_sml_` 6 645 → **6 045** (−600) and `dense_gemm_n_kernel` 3 959 → **3 599** (−360) per rank; −600 − 360 = **−960 = the router's own calls** |
| **census: the release's other kernels** | **PASS** | `_hc_combine_norm_ar_kernel` present both ranks (960), `moe_gemm_w4a8_kernel` 720, `cross_device_reduce` 838, `_hc_combine_norm_kernel` still present (936), the eager row-gate kernels **absent** (0) |
| **census at n=16 (the production shape)** | **PASS, one-sided** | router 120 > 0, `dense_gemm_n_kernel` 0 (correct: outside the 6..8 band), seam 120, absences correct; rank 1 captured nothing (instrument) |
| **degeneracy** | **PASS** | n=1 3/3, n=2 6/6, n=4 9/12, **n=8 21/24**, n=16 43/48; every miss is the same product `19 × 21 → 409`; long generation `LONGGEN_VERDICT COHERENT` |
| **aiperf c=1/8/16/64 + 16 K prefill** | **PASS / measured** | c=8 −0.0 %, c=16 −0.4 %, c=64 −0.3 %, prefill −0.0 % vs `justai3`; **c=1 −1.3 % on a same-day pair** (96.68 vs 97.91), −3.5 % against the morning session |
| **NOT verified** | — | the Rust frontend as a server; the W4A8 MoE kernel against an external numeric reference; per-rank agreement on the `n=16` decode trace; the plugin's effect on `justai150` in this run (that was the plugin repo's own milestone 6, TP=1) |

Production was not touched: `justai150`, namespace `vllm`, is what serves, and
nothing was applied to the cluster beyond the five one-shot `gpu-test` jobs.

---

## 2. The image, and what makes it a pair with `justai3`

| fact | value |
| --- | --- |
| tag | `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.35.0-e54aa5aa44-justai4` |
| alias | `…:release-e54aa5aa44-justai4` (same manifest) |
| **manifest digest** | `sha256:02c1a70fbf7f8a0e706dda09a6aa31ae5a2a0bc54f5d1012ade454900ba17ef7` |
| release | `release/v0.35.0+justai1` @ `e54aa5aa449a43010c635ac9c2f8ee8862e277ea` |
| `VLLM_VERSION` | `0.35.0+e54aa5aa44` (the session's own first line of evidence) |
| plugin | `vllm-gfx90a-plugin` 0.1.0 from `14fe5779af`, wheel sha256 `76f6063f…` |
| size | 30 365 270 814 B, 43 layers |
| reference 1 (the pair) | `v0.35.0-c83edda7dc-justai3` @ `sha256:edb12508…922c36` — the same tree, no plugin |
| reference 2 (production) | `justai150` @ `sha256:0904e22b…` — v0.31.1rc0, torch 2.12, ROCm 10.0, Python 3.12 |

`e54aa5aa44` is `c83edda7dc` plus `AGENTS.justai.md` and `branches.yaml` (2 files,
61 insertions, 1 deletion, documentation only). No Python surface differs, so
`justai4 − justai3` is **the plugin and nothing else** — which is what makes the
paired claims below readable, in a campaign whose report had to open with "the
delta is two changes, not one" (base and features confounded).

The session's own digest table (13 feature surfaces, `sha256` printed by the
identity block from the **installed** package) is in
`evidence/census/session.log:57-69`; `rust_binary PRESENT`;
`arch ['Qwen4MoeForConditionalGeneration']`.

---

## 3. The sessions

Five jobs, submitted in this order and admitted one at a time by `gpu-test`
(StrictFIFO, quota 2 GPUs), so no session ever shared NUMA 1 with another.

| session | form | duration | what it produced |
|---|---|---|---|
| `gpu-test-release-plugin-census` | `census` | 41 min | the two in-process numerics gates, then two rocprofv3-traced serves (n=8 and n=16 decode loads) and their censuses |
| `gpu-test-release-plugin-probe` | `probe` | 6 min | one **eager** serve at `--max-num-batched-tokens 8` (every prefill chunk is exactly 8 rows), one request, traced; the two-way census |
| `gpu-test-release-plugin-degen` | `degen` | 7 min 26 s | the arithmetic battery n = 1,2,4,8,16 × 3 reps and the 700-token loop/distinctness check |
| `gpu-test-release-plugin-bench` | `bench` | 49 min | aiperf, two passes of c=1, c=8, c=16, c=64 and the 16 K prefill |
| `gpu-test-release-plugin-probe2` | `probe` | 5 min 57 s | the same 8-row probe again, rendered from the corrected census tool — the reproduction of §6.3 |
| `gpu-test-release-plugin-j3c1` | `bench --forms c1` | 14 min | the `c=1` control: the SAME recipe on the `justai3` image, same day (§8.1) |

Every session carries production's flag set (quoted from the live pod,
`BENCH-THREE-IMAGES.md` §6.1): `--tensor-parallel-size 2`,
`--max-num-seqs 128 --async-scheduling --enable-prefix-caching --seed 42
--generation-config=auto --gpu-memory-utilization 0.95 --optimization-level 3
-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256
-cc.pass_config.fuse_norm_quant=True`, `VLLM_ROCM_DENSE_GEMM_PATH_N=1`,
`VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`, `HSA_ENABLE_IPC_MODE_LEGACY=0`.
`--enforce-eager` nowhere. The row-gate fusion and the hc-ar seamless are left at
their defaults (both ON) — that is what the release ships, so that is what runs.

The specs are `tools/w4a8-release-plugin/specs/*.toml`, rendered by
`make_gate_session.py` (a copy of the `0335` renderer, so that the `justai3` gates
keep rendering the bytes their evidence means).

---

## 4. The served identity gate — PASS

Everything below is the session's first block, printed before any GPU work
(`evidence/census/session.log:13-56`).

```text
vllm 0.35.0+e54aa5aa44
torch 2.14.0+rocm10.1.0 devices 2 [(0, 'AMD Instinct MI210', 'gfx90a:sramecc+:xnack-', 64.0),
                                   (1, 'AMD Instinct MI210', 'gfx90a:sramecc+:xnack-', 64.0)]
rocprofv3: /usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/bin/rocprofv3
entry_points vllm.general_plugins: [('lora_filesystem_resolver', …),
                                    ('lora_hf_hub_resolver', …),
                                    ('gfx90a', 'vllm_gfx90a_plugin:register', '0.1.0'),
                                    ('quark_online_quant', …)]
gfx90a entry present: True
op_registry_oot BEFORE loader: None
op BEFORE loader: False
op_registry_oot AFTER  loader: vllm_gfx90a_plugin.gate_linear.Gfx90aGateLinear
op AFTER  loader: True
plugin ON_GFX90A: True MAX_TOKENS: 8 shape (2048, 256) supported: True
plugin_files ['__init__.py', 'gate_linear.py', 'router_gemv.py', 'topk_routing.py']
```

That is the served proof the static gate could not give, and it is asserted the
way the build's own gate asserts it: the **registries are read EMPTY first**, then
vLLM's own `load_general_plugins()` is called, then the three effects are read
back — the layer substitution, the custom op definition, and (for the other half
of the plugin) the AITER top-k gate. Registration alone would not prove it.

Two further facts from the serves themselves:

| | n=8 trace | n=16 trace | probe |
|---|---|---|---|
| `SERVE_HEALTH_OK` | 1 | 1 | 1 |
| `GPU KV cache size` | 3 547 127 tokens | 3 580 398 tokens | — (bnb=8) |
| `PROBE_HTTP_CODE` | — | — | **200** |
| seam's own line, **both ranks** | `hc_combine_norm_ar path ACTIVE (one-shot; shape=(2, 2048))` | same | `… shape=(8, 2048)` |
| chunked prefill above the regime | `two-launch chain above the fused regime (one-shot; shape=(4096, 2048)): cells 16384 > comm cells 128` | same | — |
| path N's own lines | 4 weights `routed at n=6..8`, both ranks | same | 11 weights, both ranks |

**The plugin's own log line does not appear in the serve log, and that is not a
missing proof.** `Gfx90aGateLinear`'s `logger.info(...)` is a logger outside vLLM's
`vllm` hierarchy (`vllm_gfx90a_plugin.gate_linear`), so vLLM's handler never
receives the record. What proves the plugin live in the *serve* process is the
kernel census of §6: `_gfx90a_router_gemv_kernel` dispatches can only come from
`Gfx90aGateLinear.forward`. This is recorded here rather than papered over,
because the first draft of this run grepped for that line and found nothing.

---

## 5. The numerics gates — PASS, and unchanged against `justai3`

Run in-process on the two cards, before any serve, against the eager chains the
releases replace (`evidence/census/rowgate-numerics.log`,
`evidence/census/hc-ar-numerics.log`).

**Fused row gate vs the eager chain** — bit identity, not a tolerance, bf16,
hidden 2 048:

| M | 1 | 2 | 4 | 5 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| both seeds | `bit-identical=True differing=0` on every shape | | | | | | |

`numerics: PASS (0 mismatching shapes)`; the tool prints
`VLLM_ROWGATE_FUSION=True op=vllm.kernels.triton.fused_sigmoid_gate_mul`, i.e. it
tested the fused path and not a fallback.

**Fused hc-ar seam vs the two-launch chain** — 48 cases (rows 1…32 × 2 seeds ×
`per-stream`/`shared` × `eps` 1e-06/1e-05):

```text
SUMMARY cases=48 failed=0 y elements differing by 1 ULP (all cases)=0
MUTATION injection*1.05: out moves=True y_ulp_max=2592 -> discriminates
NUMERICS_VERDICT PASS
```

`out` is bit-identical in all 48; `y` differs by 1 ULP in **0 of every 2 048…65 536
elements**; the tool's own mutation (scaling the injected `y` by 1.05) moves it by
2 592 ULP, so the comparator that reports "0" would have reported that. These are
the same verdicts `justai3` produced — the plugin touches neither site.

**Not run:** the W4A8 MoE kernel against an external numeric reference
(`verify_numeric_bf16.py` needs artifacts the campaign's bench harness dumps from
a device run; this image ships no harness). Its numerics are covered end-to-end by
§7 and by the W4A8 row of §6.

---

## 6. The census — the plugin's kernel is on the wire, and what it displaced

Two instruments, used for what each can say:

* the **probe** session (`--max-num-batched-tokens 8`, one request, traced) is the
  decisive arm: every prefill chunk is exactly 8 rows, which is the router kernel's
  own cap (`MAX_TOKENS = 8`), so **every forward** must route through the plugin;
* the **decode traces** at n=8 and n=16 (production shapes) say what runs at 8 and
  16 streams, where prefill chunks above 8 rows legitimately take the `torch.mm`
  fallback.

`census_expected.py` writes the expectation down per shape, so a kernel that must
be absent is an expectation too, and a kernel that must have *moved* is one as
well. Both arms are judged by the same file (`payload/census_expected.py`).

### 6.1 The probe: exact, two-way, and the pairing is 1:1

| kernel | `justai3` (per rank) | `justai4` (per rank) | reading |
|---|---:|---:|---|
| `_gfx90a_router_gemv_kernel` | **0** | **960** | 24 forwards × 40 layers, **both ranks identical** |
| `topkGating` | 960 | 960 | the router's own gate, same multiplicity, same window |
| `wvSplitK_hf_sml_` (all specialisations) | 6 645 | **6 045** | −600 |
| `dense_gemm_n_kernel` (path N) | 3 959 | **3 599** | −360 |
| `_hc_combine_norm_ar_kernel` (seam) | 960 | 960 | unchanged |
| `_fused_rowgate_sigmoid_mul_kernel` | 960 | 960 | unchanged |
| `moe_gemm_w4a8_kernel` | 720 | 720 | unchanged |
| `cross_device_reduce_1stage` | 838 | 838 | unchanged |
| `_hc_combine_norm_kernel` (two-launch chain) | 936 | 936 | still used off the AR sites |
| `sigmoid_kernel_cuda` / `nocast<MulFunctor` (eager row gate) | 0 | 0 | correctly absent |
| `moe_silu_mul_quant_kernel`, `moe_reduce_kernel` | **0** | **0** | absent in BOTH arms — an 8-row single request fuses them into `moe_gemm_w4a8_kernel`; naming them here was the list's defect, not the image's |

`CENSUS probe: PASS -- every rank captured`, every family identical across the two
ranks, and the two arithmetic claims land exactly:

```text
_gfx90a_router_gemv_kernel       960  = 24.00 x 40
topkGating                       960  = 24.00 x 40
wvSplitK_hf_sml_ 6645 (justai3) -> 6045 (-600)
dense_gemm_n_kernel 3959 (justai3) -> 3599 (-360)
-> the router took 960 per rank; those two families lost 960 (600+360)
```

**That is the mechanism, measured: the router's bf16 GEMM was split between
`wvSplitK_hf_sml_` (600 calls) and path N (`dense_gemm_n_kernel`, 360 calls)
depending on the shape's split-K need, and the plugin's kernel took 960 calls
while those two families lost exactly 960.** The plugin repo's own milestone 6
measured the same substitution on `justai150` at TP=1 (1 040 router, 880 off
`wvSplitK`); here it is TP=2, two ranks, and it closes.

### 6.2 The decode traces at production shapes

`n=8` — both ranks captured:

| kernel | dispatches (rank 0 / rank 1) | verdict |
|---|---|---|
| `_gfx90a_router_gemv_kernel` | 662 / 120 = **782** | PRESENT |
| `topkGating` | 1 502 / 741 | PRESENT |
| `wvSplitK_hf_sml_` | 6 272 / 1 209 | PRESENT (no `justai3` reference exists at n=8: that trace captured nothing) |
| `_hc_combine_norm_ar_kernel` | 822 / 120 | PRESENT |
| `_fused_rowgate_sigmoid_mul_kernel` | 1 503 / 741 | PRESENT |
| `dense_gemm_n_kernel` (path N) | 401 / **0** | PRESENT on rank 0, **not seen on rank 1** |
| `moe_gemm_w4a8_kernel` | 1 760 / 1 242 | PRESENT |
| `moe_silu_mul_quant_kernel`, `moe_reduce_kernel` | 80 / 80 each | PRESENT |
| `cross_device_reduce` | 815 / 290 | PRESENT |
| `_hc_combine_norm_kernel` | 2 144 / 1 344 | PRESENT-LE 44 635 (production's count) |
| `sigmoid_kernel_cuda`, `nocast<MulFunctor` | 0 / 0 | ABSENT, as expected |

One finding, and it is about the instrument: **path N is present on rank 0 (401)
and not seen on rank 1**. The probe settles what the decode trace cannot: on the
same image, both ranks dispatch path N **3 599 times each** at 8 rows. So the
predicate takes the shape on both ranks; what the n=8 trace shows is a coverage
asymmetry between the two ranks' windows (rank 0 also runs the engine's own
warm-up/compile forwards — 1 502 `topkGating` against rank 1's 741).

`n=16` — **one-sided**: rank 1's CSV holds **zero** matched dispatches (the same
defect `justai3`'s n=16 trace had), so per-rank coverage is not established and
the census says so. Rank 0's numbers, with the seam's own median duration:

| kernel | count | median per call | verdict |
|---|---:|---:|---|
| `_gfx90a_router_gemv_kernel` | **120** | **4.80 µs** (p99 6.08) | PRESENT |
| `topkGating` | 344 | 12.96 µs | PRESENT |
| `wvSplitK_hf_sml_` | 1 209 | 6.4–12.96 µs per specialisation | PRESENT-LE (`justai3` 1 329) |
| `_hc_combine_norm_ar_kernel` | **120** | **11.44 µs** (`justai3` 11.52) | PRESENT |
| `_fused_rowgate_sigmoid_mul_kernel` | 344 | — | PRESENT |
| `dense_gemm_n_kernel` (path N) | **0** | — | ABSENT, **correct**: n=16 is outside the 6..8 band |
| `moe_gemm_w4a8_kernel` (3 instantiations) | 446 | 63.7 / 97.8 / 1 066.7 µs | PRESENT |
| `moe_silu_mul_quant_kernel`, `moe_reduce_kernel` | 80, 80 | — | PRESENT |
| `cross_device_reduce` | 290 | — | PRESENT |
| `_hc_combine_norm_kernel` | 558 | 7.52 µs | PRESENT-LE (`justai3` 371 in its own window) |
| `sigmoid_kernel_cuda`, `nocast<MulFunctor` | 0, 0 | — | ABSENT, as expected |

At n=16 the two windows differ in size (`topkGating` 249 on `justai3` against 344
here, i.e. 6.2 forwards against 8.6), so the `wvSplitK` row is indicative and not
a paired claim; the paired claim is §6.1. What stands at n=16 without a pairing:
the router kernel runs at the production shape, path N is correctly absent there,
the seam runs, and the eager row-gate kernels are gone.

**A kernel expected and not seen would be a finding.** There is one such case in
this run, path N on rank 1 at n=8 (§6.2), and the probe shows it is the window, not
the engine. No other expected kernel is missing in any arm.

### 6.3 The probe again, from the corrected tool: what reproduces

`release-plugin-probe2` re-ran the 8-row probe, rendered from the census tool's
final revision, so that the `PASS` of §6.1 also exists **in-session** and not only
as a re-read. rocprofv3 captured a much thinner window this time — 223 router
calls on one rank (5.58 forwards) and **2** on the other — so the two arms are not
comparable per family, and the tool now refuses that comparison instead of
printing it (a 5.58-forward window against a 24-forward reference would have read
as "those families lost 8 368"). What it does reproduce is the claim the plugin
actually makes:

| | probe (11:34) | probe2 (12:41) |
|---|---|---|
| `_gfx90a_router_gemv_kernel` (busiest rank) | 960 | **223** |
| `topkGating` (same rank) | 960 | **223** |
| ratio router / gate | **1.000** | **1.000** |
| both ranks saw the router kernel | yes (960 / 960) | yes (2 / 223) |
| `wvSplitK_hf_sml_` per router call, same rank | 6.30 | 6.47 |

The strict pairing — **one router GEMV per MoE layer per forward, i.e. every
router call in the window, on both serves** — reproduces. probe2's one FINDING is
that rank 0 captured 0.05 forwards and therefore shows no `wvSplitK` at all: a
fragment of a window, not a kernel that stopped running.

---

## 7. The degeneracy battery — PASS (21/24 at n=8)

TP=2, greedy, three reps per n so n=8 is scored out of 24 — the denominator the
production figure ("~21-23/24") is quoted in. Every request asks a different
checkable product and is scored on its own answer.

| n | `justai4` | `justai3` | production reference | misses |
|---|---:|---:|---|---|
| 1 | **3/3** | 3/3 | 2/2 (justai150) | — |
| 2 | **6/6** | 6/6 | — | — |
| 4 | **9/12** | 9/12 | 6-7/8 (justai149, out of 16) | 3 × `19 × 21 → 409` |
| **8** | **21/24** | 23/24 | **21-23/24 (justai150)** | 3 × `19 × 21 → 409` (one per rep) |
| 16 | **43/48** | 43/48 | 28-30/32 (justai149) | 5 × `19 × 21 → 409` |

Every single miss, in all five rows, is the **same** product: `19 * 21` answered
`409` instead of `399` — the W4A8 quantisation-level difference against bf16 that
the three-image benchmark already documented for both W4A8 images ("both W4A8
images miss the same single product at n=4 and at n=16, deterministic, not a batch
bug"). No answer is word salad: the texts are well formed
(`'\n\n409\n\nWhat is 19 * '`), which is what separates this from `first-prod`,
whose n=8 collapse produced `'\n\n124  1\n inform\n\n\n'`.

At n=8 the image scores **21/24 against `justai3`'s 23/24** — the low end of the
gate, and inside the battery's own noise: the plugin repo's A/A control (two serves
of `justai150` with no plugin at all) measured **22/24 both times**, and the paired
arms there were 23/24 → 22/24. Greedy on this deployment is not reproducible
(the bf16 router GEMM it replaced was a split-K kernel that does not reproduce
itself, measured in the plugin repo §6), so a single rep of this battery is not a
gate on its own.

Long generation (700 tokens, loop/flatness/distinctness):

```text
per-150-word-window distinct_4grams: [1.0, 1.0, 1.0]
distinct_4grams=0.998  mean_word_len=4.15  non_ascii_ratio=0.0000
discrimination: a synthetic loop of this text -> distinct_4grams=0.252 (flagged=True)
LONGGEN_VERDICT COHERENT (loop=False flat=False charabia=False shape=False)
```

The check discriminates (its synthetic-loop control flags at 0.252) and the
generation is coherent. The tool's exit code is 1 by design after printing the
verdict; the verdict line is the output.

---

## 8. aiperf — the plugin's own throughput effect, on the release image

Ten passes, one session, one serve per batched-token budget, `aiperf==0.14.0` in a
3.12 venv (the image's own 3.14 kills `dataset_manager`, measured in the `0335`
campaign). Every number is read from the pod's own
`profile_export_aiperf.json`, never from a log line. **Error rate 0 on all ten
passes** (`request_error_rate.avg = 0.0`).

The recipe is `BENCH-THREE-IMAGES.md` §6.2 unchanged, so the comparison to
`justai3` is a pair: same tree, same flags, same harness, the plugin the only
difference.

| form | pass 1 | pass 2 | `justai4` median | `justai3` median | **delta vs `justai3`** | prod (`justai150`) | delta vs prod |
|---|---:|---:|---:|---:|---:|---:|---:|
| c=1 `tok/s/user` | 96.68 | 96.68 | **96.68** | 100.17 | **−3.5 %** | 102.0 | −5.2 % |
| c=8 `tok/s/user` | 55.18 | 54.82 | **55.00** | 55.01 | −0.0 % | — | — |
| c=16 `tok/s/user` | 38.73 | 38.64 | **38.69** | 38.85 | −0.4 % | 36.84 | +5.0 % |
| c=64 `tok/s/user` | 29.73 | 29.63 | **29.68** | 29.76 | −0.3 % | 25.78 | **+15.1 %** |
| 16 K prefill, prompt tok/s | 9 888 | 9 863 | **9 875** | 9 876 | −0.0 % | 9 937 | −0.6 % |
| 16 K prefill, TTFT p50 (ms) | 1 659 | 1 663 | **1 661** | 1 661 | 0.0 % | 1 651 | +0.6 % |
| decode after the prefill, `tok/s/user` | 98.16 | 98.19 | **98.18** | 99.29 | −1.1 % | — | — |

| form | ITL p50 / p99 (ms), pass 1 / pass 2 | TTFT p50 (ms), pass 1 / pass 2 | out tok/s | prompt tok/s |
|---|---|---|---:|---:|
| c=1 | 10.34 / 10.45 · 10.34 / 10.46 | **168 / 169** | 96 | 1 693 |
| c=8 | 18.12 / 18.42 · 18.24 / 18.43 | 386 / 394 | 436 | 736 |
| c=16 | 25.82 / 26.03 · 25.88 / 26.10 | 585 / 590 | 613 | 485 |
| c=64 | 33.64 / 33.96 · 33.75 / 34.06 | **871 / 1 097** | 1 874 | 326 |
| prefill | 10.19 / 10.23 · 10.18 / 10.18 | 1 659 / 1 663 | 22 | 9 888 |

What can and cannot be read out of that, in the instrument's own terms:

* **The prefill is flat, and it is the firmest cell.** 9 875 against 9 876
  prompt tok/s and TTFT within 0 ms of `justai3`; two distinct seeds, so pass 2
  cannot be a prefix-cache hit of pass 1. This is the third image in a row to
  measure 16 K prefill at 9 87x-9 88x on this base.
* **c=8, c=16 and c=64 are flat against `justai3`** (−0.0 %, −0.4 %, −0.3 %),
  inside the 0.01-0.5 % resolution the three-image bench measured for this
  harness. **The plugin does not move them.** The +4.8 % the plugin repo measured
  at c=8 on `justai150` is a different recipe (isl 1 024 / osl 256, TP=1,
  `justai150`'s own kernel set) and is not reproduced here at isl 1 / osl 2 048,
  TP=2, on this tree.
* **c=1 is the one cell that moved, and the control of §8.1 divides it.** Against
  the morning's `justai3` session it reads −3.5 %; against `justai3` replayed
  *today with the same recipe* it reads **−1.3 %** (96.68 against 97.91). ITL p50
  9.98 → 10.34 ms (+3.6 % against the morning, **+1.2 % against today's pair**)
  while TTFT *improved* (194 → 168 ms), so the plugin's share is per decode step,
  not per request: ~0.12 ms per step, ~3 µs per router call. What the remaining
  1.3 % is *not* is a mechanism: the plugin's kernel costs 4.80 µs per call in the
  engine (§6.2), and what it replaced at M=1 is not measured here (at 8 rows it
  replaced a 600/360 split between `wvSplitK_hf_sml_` and path N, and path N does
  not route below 6 rows).
* **c=64 TTFT p50 moved the *other* way, and on both passes**: 871 and 1 097 ms
  against `justai3`'s 1 432 and 1 204 ms. The metric moves ±200 ms between the
  two passes of one serve, so it is the *ordering* that is readable (both
  `justai4` passes are below both `justai3` passes), not the 25 %. This matters
  for the release's record: the `justai3` report calls c=64 TTFT (+36…+60 %
  against `justai150`'s 896-1 049 ms) "the one cell where the release is
  materially worse", and on this image it sits at 871 and 1 097 ms — one pass
  below and one pass just above production's own range, against 1 204 and 1 432.
  Not attributed, and not claimed as the plugin's doing.
* **The c=1 delta is measured against `justai3`, not against the day.** Passes
  within a session agree to 0.001-0.7 %, but cross-serve variance on this stack
  is larger (the plugin repo's A/A control measured 1.2 % between two
  plugin-free serves of the same image at c=1). A same-day `c=1` re-run of
  `justai3` is the arm that separates "the plugin" from "the session"; it exists
  as `release-plugin-j3c1` (`--forms c1`, the `justai3` image, the same recipe)
  and its result is in §8.1.

### 8.1 The `c=1` control: the same recipe on `justai3`, same day

A first `bench` session cannot separate the plugin from the day: within one
session the passes agree to 0.001 %, but the same image measured twice on the same
day differs by more than that. So `release-plugin-j3c1` replayed **only** the c=1
form (`--forms c1`, two passes, one serve) on the **`justai3` image**, 45 minutes
after the `justai4` session, same flags, same NUMA, same clock lock.

| c=1, `tok/s/user` (p50) | pass 1 | pass 2 | median | ITL p50 (ms) | TTFT p50 (ms) |
|---|---:|---:|---:|---:|---:|
| `justai3`, this morning (`bench3`) | 100.19 | 100.15 | **100.17** | 9.98 | 194 / 191 |
| `justai3`, today 12:44 (`j3c1`) | 97.66 | 98.17 | **97.91** | 10.24 / 10.19 | 172 / 174 |
| `justai4`, today 11:48 (`bench`) | 96.68 | 96.68 | **96.68** | 10.34 / 10.34 | 168 / 169 |

Read it in two steps, because the numbers are two effects:

* **the image moved 2.3 % between morning and midday** — `justai3` against
  itself, identical image digest, identical flags: 100.17 → 97.91. That is the
  session-to-session variance of this instrument on this box, and it is why the
  morning's `justai3` figures are not a valid pair for a 1-3 % question;
* **the plugin's share of c=1 is −1.3 %** (97.91 → 96.68) on a same-day pair,
  with ITL +1.2 % (10.22 → 10.34 ms). Small, in the direction of a per-step cost,
  and **not attributed**: nothing in this run measures what the router's 40 calls
  per step cost at M=1 before the plugin, and the plugin's kernel is *cheaper per
  call* than the rocBLAS GEMM it took (4.80 µs against 6.4-12.96 µs at n=16,
  §6.2), so a −1.3 % per step is not explained by the kernel's own device time.
* This control exists for **c=1 only**. The c=64 TTFT cell and the c=8/16/64
  throughput cells have no same-day `justai3` arm, and are reported at the
  precision the morning comparison allows.

---

## 9. What this run does not establish

* **Per-rank agreement on the n=16 decode trace.** Rank 1 captured zero
  dispatches. The probe (both ranks, identical counts) is where the two-way
  requirement is met; the n=16 row is one-sided and says so.
* **The `n=8` decode trace's path-N asymmetry.** 401 on rank 0, none on rank 1;
  the probe shows both ranks dispatch it 3 599 times at the same shape, so this is
  a coverage fact about the window, not a refusal. A two-way n=8 decode trace
  would settle which step it is.
* **The W4A8 MoE kernel against an external numeric reference.** Not run: the
  reference tool consumes artifacts the campaign's bench harness dumps from a
  device run, and this image ships no harness. Covered end-to-end (§7) and by the
  census (§6).
* **The Rust frontend as a server.** Its binary is in the image and resolves
  through `envs.py` (the build's identity gate proves it); the production flag set
  does not select it (`VLLM_USE_RUST_FRONTEND` defaults 0), and this run did not
  exercise it.
* **The plugin's throughput effect at TP=1, or on `justai150`.** That is the
  plugin repo's milestone 6 (TP=1, aiperf c=8 +4.8 % paired, +4.1 % against three
  plugin-free serves, A/A control 261.5/260.3). §8 is this image, TP=2, and pairs
  against `justai3`.
* **The plugin's own `MAX_TOKENS = 8` cap on prefill.** Above 8 rows the op
  falls back to `torch.mm`, which is what the >8-row prefill forwards in §6.1 do;
  that fallback is a `torch.mm` on this stack (`wvSplitK_hf_sml_`, a split-K
  kernel that does not reproduce itself), which is also why greedy is not a gate
  (§7).
* **Production.** Nothing was deployed, no ISVC/values changed, no tag pushed.

---

## 10. The instrument's own record

Eight things were wrong before a number was trusted, and each was fixed by fixing
the instrument:

1. **The NUMA pin key.** The `0335` renderer emitted `numa = 1`, a key
   `gpu-test-session.sh` no longer reads (it reads `numa_node`, commit
   `d17b8ca8`). Every session of this run rendered `numa_node = 1`, and the grant
   was verified after the fact: `0000:c3:00.0` and `0000:e3:00.0`, both
   `numa_node=1` in `/sys`.
2. **`stop_serve` paid 15 minutes for a read that cannot answer.** This image
   ships no `rocm-smi` (`rocm-smi: command not found`, measured — the same defect
   the `0335` report records as item 9). The first census session paid it twice
   (`VRAM not released after 15 min`, twice, then proceeded correctly); the three
   later sessions print `VRAM_WAIT_SKIPPED=no rocm-smi in this image` and wait for
   the serve process to die instead, which is what frees the cards.
3. **Per-rank *equality* was the wrong rule.** The census tool's first revision
   required the two ranks to report the same counts and failed the probe with 7
   "findings" that were arithmetic on a summed total (a per-rank reference
   compared against a 2× total) plus two expectations that were wrong for the
   probe shape. The rule is now "every rank must have seen it", the reference is
   compared per rank, and `moe_silu_mul_quant_kernel`/`moe_reduce_kernel` are not
   expected on an 8-row single-request probe (measured ZERO in **both** arms —
   naming them was the same class of defect as the `moe_prep_decode_kernel` line
   the campaign's first list carried). The `census` and `probe` sessions as
   *submitted* ran revision 1; the tables of §6 are revision 2's output on the
   fetched traces (`payload/census_expected.py`, run from the workstation over
   `~/.local/share/vllm-c8-evidence/`), and `probe2` re-ran the same probe
   in-session with revision 2 (§6.3), so the `PASS` is not only a re-read.
7. **A census reference is only a reference for its own window.** A second probe
   captured 5.58 forwards where the first captured 24 (measured), and counting
   `wvSplitK_hf_sml_` against the first one's 6 645 read as "lost 8 368" — a
   statement about the window, not the image. The tool now compares per family
   only when the two arms' `topkGating` agree, and says why when they do not.
8. **The control arm is part of the instrument.** The c=1 delta read −3.5 %
   against a four-hour-old session and −1.3 % against the same image replayed
   the same day (§8.1): on this box the same image, flags and NUMA differ by
   2.3 % between two sessions, so a 1-3 % cell needs the paired arm on the day it
   is measured. That is a fact about this instrument, recorded here so a later
   run does not quote a morning baseline for an afternoon question.
4. **`_gfx90a_router_gemv_kernel` is not one call per layer per *forward*, it is
   one per layer per *decode* forward.** The op refuses more than 8 rows
   (`MAX_TOKENS = 8`) and falls back to `torch.mm`, so on a decode trace the
   router's count is `topkGating`'s minus the prefill forwards; only the `bnb=8`
   probe makes the two strictly equal. Both readings are printed now.
5. **The plugin's registration line is not in the serve log** (§4). The gate
   asserts the loader's *effects* instead, and the census proves the kernel.
6. **The census references were measured, not assumed.** `justai3`'s own traces
   are still on the node and were read for this run: `n=16` rank 0 (`wvSplitK`
   1 329) and the probe, both ranks (`wvSplitK` 6 645, `topkGating` 960). The
   `n=8` reference does not exist (that trace captured nothing), so no reference
   is claimed at that shape.

The campaign's `justai3` report's §5.1 items that still apply here — the trace
directory accumulating attempts, the partial CSV, the expectation list naming the
previous lineage's kernels — are inherited and are why §6 states which arm is
one-sided and why the probe is the decisive one.

---

## 11. Artifacts

| what | where |
|---|---|
| the harness | `tools/w4a8-release-plugin/make_gate_session.py` (renders the forms; `--forms` restricts a bench to a subset, which is how the `c=1` control is one serve instead of two), `payload/census_expected.py` (the two-way census), `compare_gates.py` (the bench table) |
| the rendered specs | `tools/w4a8-release-plugin/specs/release-plugin-{census,probe,probe2,degen,bench,j3c1}.toml` |
| the fetched sessions | `research/release-0335-plugin-gates/evidence/{census,probe,probe2,degen,bench,j3c1}/` — session logs, serve logs, census tables, numerics logs, aiperf summaries (the per-pass aiperf artifact trees are not kept: `summary-*.json` is `summarize.py`'s read of `profile_export_aiperf.json`, and the 22 MB of records add nothing to it) |
| the kernel traces | outside git, on the workstation: `~/.local/share/vllm-c8-evidence/release-plugin-census/trace-census-{n8,n16}/` (89 MB, 51 MB), `…-probe/trace-probe/` (71 MB) and `…-probe2/trace-probe/`; `census.py <trace> …` and `payload/census_expected.py <trace> <n8\|n16\|probe>` reproduce every table of §6 |
| the node copies | `/srv/gpu-test-sessions/gpu-test-release-plugin-{census,probe,probe2,degen,bench,j3c1}/` — kept; the jobs themselves were released with `gpu-test-session.sh done`, which archived their specs to `~/Programing/Pro/aragorn/gpu-test-sessions/done/` and left the queue at 0 admitted |
| the build's own evidence | `tools/w4a8-release-plugin/evidence-e54aa5aa44/` (README, build log, push, digests, plugin manifest) |
| the `justai3` gates | `research/release-0335-gates/REPORT.md` and `tools/w4a8-release-0335/specs/` |
| the plugin's own milestone | `~/Programing/Pro/vllm-gfx90a-plugin/evidence/m6-router-bf16/REPORT.md` |
