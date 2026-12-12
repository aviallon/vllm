# int8 dense weights, and "int8 convrot" — what the term is, what it costs, and what is missing

Operator (2026-12-12), twice and verbatim: **« int8 convrot »**. This file answers
that literally first (§1-§3), then answers the engineering question behind it —
*can the dense linears of the c=8 step be int8 instead of bf16* (§4-§6), with a
measured probe rather than an estimate (§5).

Companion to `REPORT.md` (the c=8 profile and the prep-band wave) and
`REPORT-PATHL.md` (the LDS-staged dense kernel, which is the other half of the
same 73 tok/s/user arithmetic).

---

## 1. « int8 convrot » is **ConvRot**, a rotation-based quantisation method — not a conversion

It is a paper, and `convrot_int8` is the name of its 8-bit variant in vLLM-Omni.

**Paper** — arXiv:2512.03673v1, submitted 2025-12-03, cs.CV.
> **ConvRot: Rotation-Based Plug-and-Play 4-bit Quantization for Diffusion Transformers**
> Feice Huang, Zuliang Han, Xing Zhou, Yihuang Chen, Lifei Zhu, Haoqian Wang

Abstract, verbatim:
> "...we propose ConvRot, a **group-wise rotation-based quantization method that
> leverages regular Hadamard transform (RHT)** to suppress both row-wise and
> column-wise outliers while reducing complexity from quadratic to linear.
> Building on this, we design **ConvLinear4bit**, a plug-and-play module that
> integrates rotation, quantization, GEMM, and dequantization, enabling **W4A4
> inference without retraining** and preserving visual quality. Experiments on
> FLUX.1-dev demonstrate a 2.26× speedup and 4.05× memory reduction ... To our
> knowledge, this is the first application of rotation-based quantization for
> plug-and-play W4A4 inference in diffusion transformers."

Source read this session: `http://export.arxiv.org/api/query?id_list=2512.03673`
(the arXiv API; `arxiv.org/abs/...` does not render through the fetcher).

**Implementation** — vLLM-Omni, docs read this session
(`docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/quantization/convrot/`),
verbatim:
> "ConvRot (arXiv:2512.03673) is a training-free, rotation-based quantization
> method for diffusion transformers. vLLM-Omni implements it as **two online
> methods that quantize a BF16/FP16 checkpoint while loading**"

| Method | Weights | Activations | GEMM |
|---|---|---|---|
| `convrot_int8` | INT8, per output channel | INT8, dynamic per token | vLLM INT8 kernels |
| `convrot_int4` | INT4, per output channel, packed two per byte | INT4, dynamic per token | INT8 tensor cores on the INT4 values |

Mechanism, verbatim:
> "Before quantization, the **input dimension of every linear layer is split into
> groups of `rotation_group_size` channels, and each group of both the activation
> and the weight is multiplied by the same normalized regular Hadamard matrix
> (Kronecker powers of the paper's 4x4 regular Hadamard)**. The matrix is
> orthogonal, so the layer output is unchanged, while channel outliers ... are
> spread across their group before the per-token and per-channel scales are
> taken. Weights are rotated once at load time; activations are rotated with one
> small reshape-matmul per forward."

Options: `rotation_group_size` default **256** ("Power of four. The paper uses
1024 for layers with larger outliers"); `ignored_layers`; `int8_layers`
(int4 only). Their precision claim, verbatim: "on synthetic layers with DiT-like
outlier channels, **rotation cuts the INT8 output error from 10.2% to 1.25%** and
the W4A4 error from 77% to 22%". Limits, verbatim: **"CUDA only (compute
capability 8.0+). Weights are quantized online; ConvRot checkpoints are not
serialized."** and "Rotation, activation quantization ... run as separate
operations around the GEMM; they are not fused." Landed in vLLM-Omni v0.34.0,
PR #9343.

**Second implementation, a checkpoint one** — `Comfy-Org/comfy-model-tools`,
`quant_int8_convrot.py` (kijai, 2026-11-25). Docstring, verbatim:
> "INT8 + ConvRot quantizer for comfy-kitchen ... Recipe: fp32 upcast,
> **block-Hadamard rotation at the per-layer best power-of-4 groupsize,
> per-channel absmax scale**, embedded `<layer>.comfy_quant` config."
and `VALID_GS = (256, 64, 16)  # convrot Hadamard sizes; power-of-4, prefer largest`.
It calls `comfy_kitchen.tensor.int8._build_hadamard` / `_rotate_weight`. So a
checkpoint converter *does* exist for this family — for ComfyUI image models,
outside vLLM.

### 1.1 What it is **not**
It is not a "conversion" of the checkpoint format, not a storage-layout repack,
and not a kernel. It is an **orthogonal transform applied before the scales are
taken**, and the thing it buys is *precision* on activations with outlier
channels. The 8-bit variant is otherwise plain W8A8: int8 per-output-channel
weights, int8 dynamic per-token activations.

## 2. Link with this workstream — and the absence of one, today

* **Precision**: it attacks exactly the risk `REPORT.md` §6.1 localised on the
  hyper-connection (the dense linears that *reconstruct* the residual stream,
  26 % of the bytes): an outlier-heavy activation distribution is what breaks
  plain W8A8, and rotation spreads the outliers before the per-token scale is
  taken. Their measured 10.2 % → 1.25 % is the size of the effect.
* **Code**: `rg -ni convrot` over this tree (vllm/, csrc/) is **0 hits**. The
  upstream implementation is **CUDA-only, cc 8.0+, in vllm-omni (DiT)** — not in
  mainline vLLM for LLMs, and not portable to gfx90a as-is. Using it here means a
  ROCm port of the rotation + quantiser, not a flag.
* **Cost**: they do not fuse the rotation ("separate operations around the
  GEMM"), so it is one small reshape-matmul per linear per forward. At c=8 the
  activations are 8 x K (16-128 kB), so the rotation is cheap but it is ~2 extra
  launches per linear unless fused into the GEMM prologue.

## 3. Verdict on the research leg

**`convrot_int8` is the right answer to "int8 dense weights" and it was *not* what
blocked it — the GEMM was, and §5.1 is the GEMM.** `convrot_int8` is
also the *stronger* of the two int8 recipes available (rotation + per-channel
int8 weights + per-token int8 activations), and it is the one the operator should
decide on if the int8 leg is ever picked up — because it is the only one that
addresses the hyper-connection risk by construction rather than by hoping.

---

## 4. The conversion, priced: three routes, one blocked

The checkpoint (`/srv/models/Qwen4-35B-A3B-W4A8`, 77 GB) quantises **only the
experts**:

```json
{"quant_method":"compressed-tensors","format":"int-quantized",
 "config_groups":{"group_0":{"targets":["re:.*experts\\..*"],
   "weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true},
   "input_activations":{"num_bits":8,"type":"int","strategy":"token","symmetric":true,"dynamic":true}}},
 "ignore":[]}
```

so every dense linear is bf16 — 2.728 GB of the step's bytes.

| route | mechanism | verdict |
|---|---|---|
| **A. repack the checkpoint** | a second `config_groups` entry (`num_bits: 8`, `strategy: channel`, `symmetric`) targeting the dense linears, and a new safetensors file with the int8 weights + per-channel scales. The format is stock compressed-tensors and `CompressedTensorsW8A8Int8` already accepts `CHANNEL` weights with `TOKEN` activations (`compressed_tensors.py:657-680`, `compressed_tensors_w8a8_int8.py:47-90`) | **mechanism is clean and needs no fork change**, but needs 77 GB of new checkpoint: `/srv` has **104 GB free of 978**, so a full copy does not fit. A derived directory (one 1.4 GB int8 file + the unchanged shards symlinked + an updated `model.safetensors.index.json`) fits and is the standard shape for a derived checkpoint |
| **B. online quantiser in the fork** | quantise the bf16 dense weights in `process_weights_after_loading`, keeping the checkpoint untouched | the more invasive route (a new quant method + method selection + tests); it is what vLLM-Omni does for ConvRot |
| **C. ConvRot on top of either** | route A/B plus a block-Hadamard rotation of weights (load time) and activations (per forward) | the precision-strong variant; needs a ROCm port of the rotation. **Not built, not needed to answer the speed question** |

Route A is the one to take if int8 is decided, and it is a storage decision
(the operator's, per the standing rule).

## 5. The measurement that decides it: the kernel does not exist

Session `c8-int8-probe-1` (1 GPU, clocks locked, image `…-justai131`): every
path-N family, at n = 1 and 8, bf16 against int8. The int8 side is the shipping
route (`torch.ops.vllm`'s `triton_scaled_mm` with per-channel int8 weights and
`scaled_int8_quant` per-token activations), i.e. exactly what `--quantization`
would select in this fork.

Sum over the **11 path-N families at n = 8** (the routed dense linears):

| arm | µs | GB/s of weight | note |
|---|---:|---:|---|
| bf16 `torch.nn.functional.linear` (hipBLASLt) | 450.8 | — | the fall-through path N replaces |
| **int8 Triton `scaled_mm`** | **1548.6** | 9-1216 | **3.4x SLOWER than hipBLASLt** |

and against path N itself (which `REPORT.md` §2.1 measures at ~9.5-32 µs a call,
~142 µs for these eleven families):

| arm | µs, 11 families at n=8 | vs path N |
|---|---:|---:|
| path N (bf16, shipped) | ~142 | 1.0x |
| int8 Triton `scaled_mm` | 1548.6 | **~11x slower** |

The failure is a **flat ~140 µs per call at every shape** (`qsa.index_qk_proj`
640x2048: 138 µs; `lm_head` 124160x2048: 209 µs), i.e. the kernel is not even
paying for the bytes: `triton_scaled_mm` has no split-K and its `BM=16` tile
leaves the machine idle at M ≤ 8 (`research/int8-vs-bf16-gemm-gfx90a-2026-10-17.md`
§3.1 predicted this: "2x4 = 8 programmes x 4 waves = 32 waves for ~416 slots").
`AITER gemm_a8w8_CK` is unusable on this image (its `bias` argument does not
match the fork's call), and there is **no int8 asm for gfx90a** in aiter
(`hsa/<arch>/i8gemm/` covers gfx942/gfx950 only, per the 2026-10-17 write-up).

**So "int8 halves the bytes" was true and unreachable through anything the tree
already had: on gfx90a the int8 dense kernels that existed were 3.4-11x slower
than what path N already does.** The dense bucket had to be re-implemented — a
*second* MFMA kernel, with split-K and an M = 1..8 tile — before a single byte
was saved.

### 5.1 That kernel now exists, and it is not W8A8

`path I` (`csrc/rocm/dense_gemm_bf16_gfx90a.cu`, commit `a060728ea8`) is the
re-implementation, and it deliberately does **not** use
`v_mfma_i32_16x16x16i8`: that intrinsic takes int8 on both sides, so W8A8 needs
the activations quantised, i.e. 428 more launches a step, i.e. 3.4 ms to save 3.3.
Path I keeps the activations in bf16, holds the weight in int8, converts
int8 → bf16 in registers (**exact**: every int8 is an integer ≤ 127 and bf16
carries 8 mantissa bits), runs the bf16 MFMA path L already uses, and applies the
per-channel scale to the accumulator. No extra launches, and better precision than
W8A8 because nothing quantises the activations.

Measured (`REPORT-PATHL.md` §2, `REPORT-PATHL-SERVING.md` §3): the kernel
reproduces its own int8 product to 1.8e-3 (pure bf16 accumulation noise) and is
0.84-0.96 % from fp32 — the weight quantisation and nothing else. At n = 1 it
streams **967-1008 GB/s of int8 bytes** against path N's 512-680 GB/s of bf16,
i.e. it does halve the bytes. It does **not** yet have a served number: in the
`c8-ab-5` run its dispatch never fired (`dense_gemm_i_kernel` absent from the
census), which is a defect in the pointer-keyed side table, not in the kernel —
`REPORT-PATHL-SERVING.md` §4.

## 6. Precision, measured on the same probe (and why ConvRot, not plain int8)

Per-channel symmetric int8 on Gaussian weights of the real shapes, and the
end-to-end error of one GEMM with per-token int8 activations:

| quantity | value |
|---|---|
| weight rel. Frobenius error | **0.82-0.90 %** |
| weight cosine | 0.99996 |
| GEMM output rel. error vs fp32 (int8 weights + int8 activations) | **1.17-1.44 %** |
| GEMM output cosine | 0.99993 |

That is 3-4x bf16's own per-op rounding, per linear, in a chain of 444 linears
per step that *adds into a residual stream* — which is why `REPORT.md` §6.1 says
the risk is concentrated on the hyper-connection. Synthetic Gaussian weights and
activations are the optimistic case; real activations have outlier channels, and
that is precisely what their 10.2 % → 1.25 % figure says rotation recovers.

**This is a reading, not an end-to-end result.** No int8 arm was served: the
kernel finding in §5 makes a serving A/B pointless until an int8 kernel exists,
and serving int8 on a 3.4x-slower kernel measures the kernel, not the precision.

## 7. What the int8 leg needs, in order

1. **An int8 MFMA kernel for gfx90a at M = 1..8.** `v_mfma_i32_16x16x16i8` runs at
   the same 256 ops/cycle/SIMD as `v_mfma_f32_16x16x16bf16_1k` (AMD CDNA2 table,
   verified in the 2026-10-17 write-up), so the arithmetic is free; the operand
   mapping is 4 bytes per lane instead of 8, which halves the LDS stage.
   **This is path L's kernel with the weight element type as a template
   parameter**, not a new design: same staging, same grid, same split-K, plus a
   per-channel scale applied on the store. That is the concrete next step, and it
   is why the LDS work is worth doing even though it lands short of 70 on its own.
2. **The dense weights in int8** (route A above): a derived checkpoint directory,
   one 1.4 GB int8 file plus the unchanged shards, an updated index and a
   `config_groups` entry. No fork change for the format.
3. **ConvRot on top**, if plain W8A8 fails the coherence battery: a block-Hadamard
   rotation with `rotation_group_size` ∈ {256, 64, 16} (power of four, largest
   that tiles K; K = 2048 and 8192 both tile 256), weights rotated once at load,
   activations rotated per forward. ROCm port of the vLLM-Omni recipe, not a
   reimplementation of a new idea.
4. **Then** the arithmetic of `REPORT.md` §6 applies: int8 alone −3.3 ms
   (→ 66), int8 **and** the LDS stage −4.6 (→ 73).

Order matters: (1) is the expensive piece and it does not depend on (2). Nothing
in (2) or (3) is worth doing before (1) exists.
