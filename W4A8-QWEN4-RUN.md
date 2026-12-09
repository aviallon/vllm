# Qwen4-35B-A3B in W4A8-int4 on MI210 (gfx90a)

Operator directive: « fait le fonctionner ensuite en W4A8 ». BF16 on the merged
seam was already proven (`gpu-test-qwen4-bf1-1`, wheel `05ebd35c43`, SERVE_OK)
and was not redone here.

Branch `rebase-prep-qwen4-20261208`, worktree
`~/Programing/Pro/vllm-meta/vllm-rebase-prep`. Nothing was pushed to a registry;
nothing was built or imported on the node; no kernel/seam production code was
changed. The deliverable is a checkpoint plus the evidence that the seam serves
it.

## 1. Why llm-compressor is out, and what replaces it

Two independent blockers, both verified:

* the checkpoint is `model_type: qwen4_moe` (`transformers_version
  5.26.0.dev0`); the transformers in the quantisation container (5.19.0) has no
  such config at all (`KeyError: 'qwen4_moe'`);
* Qwen4 represents its experts as **fused rank-3 `nn.Parameter`s**
  (`...mlp.experts.gate_up_proj [256, 1024, 2048]`, `...down_proj [256, 2048,
  512]`), not per-expert `nn.Linear` — and llm-compressor's GPTQ targets
  `Linear`.

So the checkpoint is written by a **direct quantiser**,
`tools/rebase-prep/w4a8-qwen4/quantize_qwen4_w4a8.py` (stdlib + numpy, no torch,
no GPU): it reads the bf16 shards, quantises the 82 fused expert tensors, copies
every other tensor byte for byte, and writes the shards, the index and a
`config.json` carrying the compressed-tensors `quantization_config`.
Twenty-two minutes of `podman` CPU work produced the 33 shards (76.05 GiB).

## 2. The format the seam expects (from the code, not memory)

`FORMAT.md` in the same directory carries the contract with its sources. The
short version:

| item | value | why |
|---|---|---|
| checkpoint layout | fused rank-3, same names as HF | `build_expert_params_mapping(include_fused=True)` maps `experts.gate_up_proj` → `w13_weight`; the fused layout means no re-layout on the node |
| scale tensor names | `...experts.gate_up_proj_scale`, `...experts.down_proj_scale` | the fused mapping entry has no trailing dot, so a `.weight_scale` suffix leaves `w13_weight.weight_scale`, which is not an attribute (`routed_experts.py:load_weights` raises `AttributeError`) |
| weight storage | `int8`, one byte per weight, codes in `[-7, 7]` (`format: int-quantized`) | `create_weights` registers `w13_weight` as full-shape `int8`; packing to nibbles happens at load |
| scales | `fp32`, `[E, N, K/128]` | the gfx90a branch forces `group_size == 128` and fp32 scales |
| activations | none in the checkpoint | `input_activations.strategy = token`, dynamic: quantised inside the kernel, which is exactly what `_is_dynamic_token_w4a8_int` demands |
| quantisation | per row, groups of 128 along K, symmetric, `s = max|w|/7`, `code = clamp(round(w/s), -7, 7)` | the campaign quantiser's rule; error `<= s/2` by construction |
| config target | `re:.*experts\..*` | `CompressedTensorsMoEMethod.get_moe_method` probes with the *unfused* names `<layer>.mlp.experts.0.{gate,up,down}_proj`, matched with `re.match` |

Everything else in the model — the visual tower, the shared expert, the ngram
embedding (41 GB of the checkpoint), PLE, the MTP layer's non-expert tensors —
stays bf16.

## 3. Round-trip proof before writing anything

`quantize_qwen4_w4a8.py roundtrip` quantises ONE expert slice and decodes it
with the kernel's own formula, on the real checkpoint, before the full run
(`roundtrip-qwen4.json`):

* codes in `[-7, 7]`, histogram peaked at 0 with no code `-8` (the kernel's ±7
  clamp keeps that nibble unused);
* packed bytes → kernel nibble convention `nib = code if code >= 0 else
  code + 16` → decoded with `(nib ^ 8) - 8` → **codes recovered exactly**;
* the same codes packed with the W4A16 convention are XOR-8 apart byte for byte,
  and the kernel decode of *those* bytes does **not** return the codes — the trap
  the kernel campaign paid for, re-proved here on real weights;
* dequantised `code * scale` versus the bf16 weights: `max|err| / (scale/2) =
  1.0000002` (i.e. inside half a scale everywhere, as the construction
  guarantees), `max|err|` 0.061 on `down_proj` (scale up to 0.12) and 0.041 on
  `gate_up_proj`;
* the w13 interleave (gate `j` at physical row `2j`, up `j` at `2j+1`) is a
  bijection, is applied to weights and scales alike, and decodes back to the
  logical rows;
* scales and codes are bit-identical to the campaign reference quantiser
  (`tests/quantization/test_w4a8_int8_gfx90a_seam.py:reference_quantize_row`) on
  the rows compared.

## 4. Checkpoint

`/srv/models/Qwen4-35B-A3B-W4A8` on aragorn (33 shards, 76.05 GiB, index +
`config.json` + the model's own tokenizer/PLE files copied verbatim).

`quantize_qwen4_w4a8.py verify` re-opens it and checks the contract:
1548 tensors, 82 expert tensors `I8` with their 82 `F32` `_scale` siblings of
shape `[E, N, K/128]`, index coverage, bf16 passthrough byte-identical on
sampled non-expert tensors, and dequantisation inside half a scale on sampled
experts from layer 0, layer 39 and the MTP layer (`verify-qwen4.json`,
`"ok": true`).

## 5. Contract check against vLLM's own rules

`contract_check.py` (run in the serving image, `CONTRACT_REPORT` in the session
logs):

* `config_resolution` — through `CompressedTensorsConfig`: 123 expert-layer
  lookups (41 layers × gate/up/down) all resolve to weights `int4/group/128/
  symmetric/static` + inputs `int8/token/dynamic`, and 8 sampled non-expert
  layers (`self_attn.q_proj`, `linear_attn.out_proj`, `mlp.gate`,
  `mlp.shared_expert.*`, `visual.*`, `lm_head`) resolve to **no** scheme;
* `tensor_name_mapping` — through `RoutedExperts.build_expert_params_mapping` +
  the loader's matching: `gate_up_proj` → `w13_weight/{w1,w3}`,
  `gate_up_proj_scale` → `w13_weight_scale/{w1,w3}`, `down_proj` →
  `w2_weight/w2`, `down_proj_scale` → `w2_weight_scale/w2`;
* `packing` — the production packer against independent references: kernel
  convention, W4A16 convention, XOR-8 relation, kernel-decode round-trip, w13
  scales permuted by `_w13_interleave_index`, w2 scales not permuted;
* `platform_probe` — `GFX90A_HIP`.

## 6. On MI210

Sessions `gpu-test-qwen4-w4a8-1..4` (2× MI210, TP=2, image
`v0.31.1rc0-05ebd35c43-justai121@sha256:649411d4…8f9f9bf`, i.e. the wheel the
BF16 run used).

Session `qwen4-w4a8-4` (the run whose evidence is committed here;
`gpu-test-qwen4-w4a8-1..3` are the earlier attempts, their logs stay on the node
under `/srv/gpu-test-sessions/`). `sessions/qwen4-w4a8-4.toml` is the session
spec **regenerated from the committed scripts after the lint/expectation fixes**
— i.e. the spec as it would run today, which is not byte-identical to the one
that ran (its harness still had the w2 sharding bug). The run that produced the
evidence below is the pre-fix one; the corrections are what
`evidence/analysis-qwen4-w4a8-4.txt` applies to its captured probe.

* gate 1 — identity: 2× `AMD Instinct MI210 gfx90a`, wheel
  `0.31.1rc0+05ebd35c43`, `orjson 3.13.0`, `tilelang 0.1.15`,
  `torch.ops._rocm_C.moe_w4a8_moe_gfx90a` registered, checkpoint 33 shards /
  77 G.
* gate 2 — contract: `CONTRACT_RC=0`, all four checks (`config_resolution`,
  `tensor_name_mapping`, `headers`, `packing`) green, `platform_probe
  GFX90A_HIP`.
* gate 3 — load and dispatch: the checkpoint **loads in 213.5 s**. The loader's
  own layout report says `moe | 40 | Gfx90aW4A8Int8Experts [w=int4, a=none] |
  language_model.model.layers.[0-39].mlp.experts.routed_experts`, and the
  oracle logged `Using GFX90A_HIP W4A8 Int8 MoE backend out of potential
  backends: ['GFX90A_HIP']`. Read back from the live objects in both workers:
  `quant_method_cls = CompressedTensorsW4A8Int8MoEMethod`,
  `backend = backend_platform = W4A8Int8MoeBackend.GFX90A_HIP`,
  `group_size = 128`, `experts_cls = Gfx90aW4A8Int8Experts`, 40 MoE layers per
  rank, and first MoE layer is layer 0.
* gate 4 — the landmine, proven on the live tensors with the bf16 checkpoint as
  the expectation (`evidence/analysis-qwen4-w4a8-4.txt`, produced from the
  captured probe by `analyze_probe.py`):

  | check | result |
  |---|---|
  | `w1_scale[0]` rows {0,1,2,3,6,7} vs source gate/up rows in interleaved order, rank 0 and 1, experts 0 and 17 | **matches, max_rel_diff 0.0** |
  | `w2_scale` same rows vs source `down_proj` rows, per-rank group columns, rank 0 and 1 | **matches, max_rel_diff 0.0** |
  | control: `w1_scale` vs the UNPERMUTED reading of the same rows | **differs** (4/4) |
  | control: `w2_scale` vs the other rank's group columns | **differs** (4/4) |
  | `w13_weight_packed` first 8 bytes of rows {0,1,2,3,6,7} vs the checkpoint codes packed with the kernel convention + interleave, both ranks | **byte-identical (6/6 rows each)** |
  | `w2_weight_packed` same vs the kernel convention, with rank 1's K columns `[256,512)` | **byte-identical (6/6 rows each)** |

  So the permutation the loader applies is the one the kernel reads, for weights
  *and* scales, on both ranks — the fix is not merely compiled: it is armed.
* gate 5 — coherence (greedy, `enforce_eager`, TP=2): `The capital of France is`
  → `Paris. The capital of Spain is Madrid. …`; `Compute 17*23 step by step:`
  → `… The result of 17*23 is 391.`; the ocean prompt produced one coherent
  sentence. `generations_nonempty`, `generation_0_mentions_paris`,
  `generation_1_mentions_391` all PASS.
* gate 6 — `vllm serve` was **not reached**: the harness exits non-zero on a
  failed gate and two of them failed *on the harness's own expectation bug*,
  described in §7. The offline generation path is what proves W4A8 here; the
  production `vllm serve` entrypoint was proven on this same wheel by the BF16
  session, not re-proven for the quantised checkpoint.


## 7. Findings

1. **The two FAILs in the session gate list are harness bugs, and the corrected
   code re-checks the captured evidence green.** `landmine_scales_interleaved`
   and `packed_bytes_match_source` were computed with a wrong model of `down_proj`
   sharding: w2 is row-parallel, so TP shards its *K* (intermediate) axis, not
   its N (hidden) axis — rank 1 holds the intermediate columns `[256, 512)`, not
   the hidden rows `[1024, 2048)`. Every scale comparison was already exact
   (rel-diff 0.0) in that same report; only the w2 packed-byte comparison of
   rank 1 was compared against rank 0's columns. `analyze_probe.py` now derives
   the expectation per rank and the captured run re-checks all-green
   (`evidence/analysis-qwen4-w4a8-4.txt`). This is why the evidence is a
   *re-analysis of a captured probe* rather than a fifth GPU session: the
   measurement was sound, the expectation was not.
2. **Two of my own earlier sessions died before the GPU did any work worth
   counting**, and both were harness mistakes worth writing down: plain
   `transformers.AutoConfig` cannot read `model_type: qwen4_moe` (vLLM's config
   adapter is the only reader); and `collective_rpc` cannot ship a plain Python
   callable unless `VLLM_ALLOW_INSECURE_SERIALIZATION=1` is set, because vLLM's
   msgpack encoder refuses functions.
3. **A probe must not assume the object graph.** `Gfx90aW4A8Int8Experts` is not
   an `nn.Module` — it hangs off `layer.quant_method.moe_kernel.fused_experts`,
   and `named_modules()` never yields it. `w1_scale` is only reachable through
   the experts object; `layer.w13_weight_scale` is the retired/re-installed
   parameter. The probe tries the paths and reports which one resolved.
4. **The int4-as-int8 checkpoint is twice the size of the packed runtime form
   and still the right choice.** 76.05 GiB on disk (30.75 GiB of expert codes +
   1.0 GiB of fp32 scales + 44.3 GiB of bf16 passthrough, dominated by the
   41 GB ngram embedding table); at load each rank packs its slice to uint8
   nibbles (`w13_weight_packed [256, 512, 1024]`, `w2_weight_packed
   [256, 2048, 128]` per rank). The unpacked storage is what
   `create_weights` registers, so a packed checkpoint would not fit the
   parameter shape — `format: int-quantized` is not a preference here, it is the
   contract.
5. **`...gate_up_proj_scale` is a name the loader dictates, not a convention we
   chose.** With the fused mapping entry (`experts.gate_up_proj`, no trailing
   dot), a `.weight_scale` suffix leaves `w13_weight.weight_scale`, which is not
   an attribute and raises. Per-expert checkpoints use `.weight_scale` because
   their mapping entry carries a trailing dot. Worth knowing before writing
   another quantiser for this loader.
6. **Scale-only checks cannot see the packing convention, and packed-byte checks
   cannot see the scale permutation.** Both were needed: a wrong nibble
   convention would keep the scales exact (they come from the checkpoint
   untouched) and only the codes would be wrong, by XOR-8 per nibble.
7. **Not measured: speed.** Nothing here says how fast W4A8 is versus BF16 on
   this model; the session is functional (`lock_clocks = false`), and the
   kernel campaign's M>8 throughput questions (`INTEGRATION-REPORT.md` §7.3)
   still stand.
8. **The merged `mtp.layers.0` experts were quantised too** (41 fused tensors),
   but the MTP module is only instantiated with speculative decoding, so those
   tensors were not exercised; they are present and contract-checked, nothing
   more.

