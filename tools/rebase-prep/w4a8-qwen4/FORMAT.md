# The W4A8-int4 compressed-tensors checkpoint the gfx90a seam expects

Derived from the code on this branch (not memory). Every claim below names its
source file.

## Where each side of the contract lives

| Question | Source of truth |
|---|---|
| Which checkpoint layout the loader accepts (fused 3-D vs per-expert, scale tensor names) | `vllm/model_executor/layers/fused_moe/routed_experts.py`: `build_expert_params_mapping`, `load_weights` |
| Which parameter shapes/dtypes the MoE method registers | `.../compressed_tensors_moe_w4a8_int8.py`: `create_weights` |
| Which config.json predicate selects the method | `.../compressed_tensors.py`: `_is_dynamic_token_w4a8_int` |
| Which backend + packing the gfx90a path performs at load | `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py`: `convert_to_w4a8_int8_moe_format_gfx90a` |
| int4 nibble / code convention | same file, `_pack_int4_rows_to_uint8` + the module comment; ground truth `kernel/moe_w4a8.hip` (vendored) |

## Checkpoint tensors (per MoE layer `model.layers.N.mlp.experts`)

The Qwen4 checkpoint stores the routed experts **fused, rank-3**:

```
model.language_model.layers.N.mlp.experts.gate_up_proj   [256, 1024, 2048]  bf16
model.language_model.layers.N.mlp.experts.down_proj      [256, 2048,  512]  bf16
```

`safetensors` names carry no `.weight` suffix for these (verified against the
model's own headers, 41 tensors: 40 layers + the MTP layer). The W4A8 checkpoint
keeps those names and layouts and replaces the payload:

```
...mlp.experts.gate_up_proj        I8   [E, 2I, H]      codes in [-7, 7]
...mlp.experts.gate_up_proj_scale  F32  [E, 2I, H/128]  one scale per 128-k group
...mlp.experts.down_proj           I8   [E, H, I]
...mlp.experts.down_proj_scale     F32  [E, H, I/128]
```

Why those exact names (and not `...gate_up_proj.weight_scale`):

* the fused mapping entry is `("experts.w13_weight", "experts.gate_up_proj", …)`
  and `load_weights` resolves a checkpoint name by **substring** match then
  `qual_name.replace(weight_name, param_name)`, taking
  `removeprefix("<layer>.mlp.experts.")`; the remainder must be a plain
  parameter name.
* `experts.gate_up_proj` (no trailing dot in the mapping entry) → a
  `.weight_scale` suffix would leave `w13_weight.weight_scale`, which is not an
  attribute of the layer (`raise AttributeError` in `load_weights`).
  `experts.gate_up_proj_scale` leaves `w13_weight_scale`, which is.
* Per-expert (unfused) checkpoints work with `.weight_scale` because that
  mapping entry carries a trailing dot (`experts.{e}.gate_proj.`). We do not use
  them: the fused layout is the model's own, and 41 tensors stay 41 tensors.

Storage is **unpacked** (`format: int-quantized`): one `int8` byte per weight,
holding the int4 code. The method registers `w13_weight` as `int8` of the full
`[E, 2I, H]` local shape and packs to nibbles itself in
`process_weights_after_loading` — a packed checkpoint would not fit that
parameter shape.

## Quantization

Per row of the weight matrix, along the contraction dimension K, in groups of
128, symmetric:

```
s     = max|w| in the group / 7          (fp32; the kernel's ±7 clamp at
                                          moe_w4a8.hip:1932 rules out code -8)
code  = clamp(round(w / s), -7, 7)       (round-half-to-even, both numpy's rint
                                          and the kernel's lrintf)
w'    = code * s                         error <= s/2 by construction
```

Scale granularity `H/128 = 16` groups for `gate_up_proj`, `I/128 = 4` for
`down_proj` (both divisible by 128; the method enforces `group_size == 128` on
gfx90a). Activations are **not** in the checkpoint: `tokens/dynamic` int8 is
quantized inside the kernel per token, which is exactly why the config must
declare `input_activations.strategy = token, dynamic = true` (and why
`_is_dynamic_token_w4a8_int` requires `weights.dynamic = false`).

## Packing (load time, not checkpoint time)

`convert_to_w4a8_int8_moe_format_gfx90a` emits, for the HIP kernel:

* the **kernel** nibble convention — `nib = code if code >= 0 else code + 16`,
  decoded by `moe_dq4` as `(nib ^ 8) - 8` (NOT the W4A16 `code + 8` / `(nib - 8)`
  convention; the two are XOR-8 apart and one buffer cannot serve both);
* `w13` rows permuted to the kernel's internal interleaved order (gate `j` at
  physical row `2j`, up `j` at `2j + 1`) — `_w13_interleave_index`. `w2` is not
  permuted;
* fp32 scales in the same permuted row order, installed live under
  `w13_weight_scale` / `w2_weight_scale` (the scale-install landmine: without
  it the kernel reads permuted weights against unpermuted scales).

Since the checkpoint is unpacked, none of this is in the file — but the
quantizer must produce codes the kernel's decode accepts, and the round-trip
proof in `quantize_qwen4_w4a8.py roundtrip` decodes with `(nib ^ 8) - 8` and
also applies the interleave to prove the permutation is a pure row permutation.

## config.json

```json
"quantization_config": {
  "quant_method": "compressed-tensors",
  "format": "int-quantized",
  "quantization_status": "compressed",
  "config_groups": {
    "group_0": {
      "targets": ["re:.*experts\\..*"],
      "weights": {"num_bits": 4, "type": "int", "strategy": "group",
                  "group_size": 128, "symmetric": true, "dynamic": false},
      "input_activations": {"num_bits": 8, "type": "int", "strategy": "token",
                            "symmetric": true, "dynamic": true}
    }
  },
  "ignore": []
}
```

* `CompressedTensorsMoEMethod.get_moe_method` probes the scheme with the
  *unfused* names `<layer>.mlp.experts.0.{gate,up,down}_proj`, so the target
  regex must match those (and nothing else — every other layer, including
  `mlp.shared_expert.*`, the visual tower and the ngram embedding, stays bf16).
* `re:` targets are matched with `re.match` against the layer name
  (`config_utils.is_equal_or_regex_match`), hence the leading `.*`.
* Activations `token`/dynamic + weights `group`/static is the only combination
  `_is_dynamic_token_w4a8_int` accepts; on gfx90a that resolves to
  `W4A8Int8MoeBackend.GFX90A_HIP` via `select_w4a8_int8_moe_backend`.
