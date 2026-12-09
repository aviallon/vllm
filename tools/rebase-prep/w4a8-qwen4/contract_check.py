#!/usr/bin/env python3
"""Prove a produced W4A8-int4 checkpoint satisfies the seam's contract.

Three independent checks, all cheap and all verifiable without a GPU:

  1. config.json resolves to the W4A8-int8 MoE scheme for the expert layers and
     to *nothing* everywhere else — through vLLM's own
     CompressedTensorsConfig, not through a re-implementation of its rules.
  2. the checkpoint's tensor names resolve, through the real
     RoutedExperts.build_expert_params_mapping + load_weights matching logic, to
     the parameters the method registers (`w13_weight`, `w13_weight_scale`,
     `w2_weight`, `w2_weight_scale`).
  3. the packing/scale code the loader runs at load time agrees with the
     quantiser: the kernel nibble convention, the XOR-8 relation to the W4A16
     convention, and the w13 row interleave (weights AND scales) — asserted
     against an independent reference, not against the function itself.

Run inside the serving image (it needs torch + compressed_tensors) with
VLLM_TARGET_DEVICE=cpu for the pure-CPU variant, or with a GPU present.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
from typing import Any

CHECKPOINT_LINEAR_NEGATIVES = [
    "model.layers.0.self_attn.q_proj",
    "model.layers.0.linear_attn.out_proj",
    "model.layers.0.mlp.gate",
    "model.layers.0.mlp.shared_expert.gate_proj",
    "model.layers.0.mlp.shared_expert.down_proj",
    "model.visual.blocks.0.mlp.linear_fc1",
    "model.visual.blocks.0.attn.qkv",
    "lm_head",
]
EXPERT_SUFFIXES = ("gate_up_proj", "down_proj")


def _read_json(path: str):
    return json.loads(pathlib.Path(path).read_text())


def read_header(path: str) -> dict[str, Any]:
    with open(path, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        raw = json.loads(fh.read(hlen))
    raw.pop("__metadata__", None)
    return raw


def check_config(ckpt: str, report: dict[str, Any]) -> None:
    from torch import nn

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )

    cfg_json = _read_json(f"{ckpt}/config.json")["quantization_config"]
    cfg = CompressedTensorsConfig.from_config(cfg_json)
    dummy = nn.Module()
    into: dict[str, Any] = {"expert_layers": 0, "negatives": 0}

    index = _read_json(f"{ckpt}/model.safetensors.index.json")
    expert_layers = sorted(
        {
            name.split(".experts.")[0]
            for name in index["weight_map"]
            if ".mlp.experts." in name
        }
    )
    for prefix in expert_layers:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            scheme = cfg.get_scheme_dict(dummy, f"{prefix}.experts.0.{proj}")
            assert scheme is not None, f"{prefix}.{proj}: no scheme"
            w, a = scheme["weights"], scheme["input_activations"]
            assert (w.num_bits, w.type, w.strategy, w.group_size) == (
                4,
                "int",
                "group",
                128,
            ), (prefix, proj, w)
            assert w.symmetric and not w.dynamic, (prefix, proj, w)
            assert (a.num_bits, a.type, a.strategy) == (8, "int", "token"), (
                prefix,
                proj,
                a,
            )
            assert a.dynamic, (prefix, proj, a)
            assert cfg._is_dynamic_token_w4a8_int(w, a), (prefix, proj)
            into["expert_layers"] += 1

    for name in CHECKPOINT_LINEAR_NEGATIVES:
        assert cfg.get_scheme_dict(dummy, name) is None, f"{name}: expected ignored"
        into["negatives"] += 1
    into["format"] = cfg.quant_format
    report["checks"]["config_resolution"] = into


def check_names(ckpt: str, report: dict[str, Any]) -> None:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    index = _read_json(f"{ckpt}/model.safetensors.index.json")
    num_experts = 0
    for name in index["weight_map"]:
        if ".experts." in name and name.endswith("gate_up_proj"):
            shape = read_header(f"{ckpt}/{index['weight_map'][name]}")[name]["shape"]
            num_experts = shape[0]
            break
    assert num_experts, "no fused gate_up_proj tensor found"

    # routed_experts_prefix="" is what get_expert_mapping() passes: the
    # RoutedExperts module *is* `<prefix>.experts`, so the parameter path is
    # `experts.w13_weight`, not `experts.routed_experts.w13_weight`.
    mapping = RoutedExperts.build_expert_params_mapping(
        "gate_proj",
        "down_proj",
        "up_proj",
        num_experts,
        routed_experts_prefix="",
        include_fused=True,
    )
    # The AutoWeightsLoader hands each module its prefix-relative names, so a
    # checkpoint name `...mlp.experts.gate_up_proj` reaches this layer as
    # `gate_up_proj`; `qual` below is what load_weights builds from it.
    layer_name = "model.layers.0.mlp.experts"
    expected = {
        "gate_up_proj": ("w13_weight", {"w1", "w3"}),
        "gate_up_proj_scale": ("w13_weight_scale", {"w1", "w3"}),
        "down_proj": ("w2_weight", {"w2"}),
        "down_proj_scale": ("w2_weight_scale", {"w2"}),
    }
    into: dict[str, Any] = {}
    for suffix, (param, shards) in expected.items():
        qual = f"{layer_name}.{suffix}"  # matches `experts.<suffix>`: layer_name
        # ends with ".experts", which is how the fused mapping entry matches.
        hits: list[str] = []
        for param_name, weight_name, _expert_id, shard_id in mapping:
            if weight_name not in qual:
                continue
            param_path = qual.replace(weight_name, param_name).removeprefix(
                layer_name + "."
            )
            hits.append(f"{param_path}/{shard_id}")
        names = {h.split("/")[0] for h in hits}
        assert names == {param}, f"{suffix}: got {sorted(names)} != {param}"
        assert {h.split("/")[1] for h in hits} == shards, f"{suffix}: {hits}"
        into[suffix] = sorted(hits)
    report["checks"]["tensor_name_mapping"] = into
    report["checks"]["num_experts"] = num_experts


def check_packing(report: dict[str, Any]) -> None:
    import torch

    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        KERNEL_CONVENTION,
        W4A16_OFFSET_CONVENTION,
        _pack_int4_rows_to_uint8,
        _w13_interleave_index,
        convert_to_w4a8_int8_moe_format_gfx90a,
    )

    torch.manual_seed(1234)
    codes = torch.randint(-7, 8, (8, 256), dtype=torch.int8)

    def ref_pack_kernel(rows: torch.Tensor) -> torch.Tensor:
        v = rows.to(torch.int16)
        nib = torch.where(v >= 0, v, v + 16)
        return ((nib[:, 1::2] << 4) | nib[:, 0::2]).to(torch.uint8)

    def ref_pack_w4a16(rows: torch.Tensor) -> torch.Tensor:
        v = rows.to(torch.int16) + 8
        return ((v[:, 1::2] << 4) | v[:, 0::2]).to(torch.uint8)

    def ref_decode_kernel(packed: torch.Tensor) -> torch.Tensor:
        b = packed.to(torch.int16)
        out = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.int16)
        out[:, 0::2] = ((b & 0xF) ^ 8) - 8
        out[:, 1::2] = (((b >> 4) & 0xF) ^ 8) - 8
        return out

    kernel_bytes = _pack_int4_rows_to_uint8(codes, KERNEL_CONVENTION)
    assert torch.equal(kernel_bytes, ref_pack_kernel(codes)), "kernel convention"
    w4a16_bytes = _pack_int4_rows_to_uint8(codes, W4A16_OFFSET_CONVENTION)
    assert torch.equal(w4a16_bytes, ref_pack_w4a16(codes)), "w4a16 convention"
    assert torch.equal(kernel_bytes, w4a16_bytes ^ 0x88), "conventions not XOR-8"
    back = ref_decode_kernel(kernel_bytes)
    assert torch.equal(back, codes.to(torch.int16)), "kernel decode round-trip"
    assert not torch.equal(ref_decode_kernel(w4a16_bytes), codes.to(torch.int16)), (
        "the w4a16 bytes must NOT decode as kernel codes"
    )

    # the load-time packing: interleave w13 rows, permute scales with it
    e, i, h = 2, 128, 256
    w13 = torch.randint(-7, 8, (e, 2 * i, h), dtype=torch.int8)
    w2 = torch.randint(-7, 8, (e, h, i), dtype=torch.int8)
    s13 = torch.rand(e, 2 * i, h // 128, dtype=torch.float32) + 0.5
    s2 = torch.rand(e, h, i // 128, dtype=torch.float32) + 0.5
    packed13, packed2, scale13, scale2 = convert_to_w4a8_int8_moe_format_gfx90a(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=s13,
        w2_weight_scale=s2,
        group_size=128,
    )
    assert packed13.dtype == torch.uint8 and packed13.shape == (e, 2 * i, h // 2)
    assert packed2.dtype == torch.uint8 and packed2.shape == (e, h, i // 2)
    assert scale13.dtype == torch.float32 and scale13.shape == s13.shape
    assert scale2.dtype == torch.float32 and scale2.shape == s2.shape

    idx = _w13_interleave_index(i, w13.device)
    assert torch.equal(scale13, s13[:, idx, :]), "w13 scales not permuted as shipped"
    assert torch.equal(scale2, s2), "w2 scales must not be permuted"
    assert torch.equal(
        packed13,
        ref_pack_kernel(w13.reshape(e * 2 * i, h))
        .reshape(e, 2 * i, h // 2)[:, idx, :]
        .contiguous(),
    ), "w13 bytes: kernel convention or interleave wrong"
    assert torch.equal(
        packed2, ref_pack_kernel(w2.reshape(e * h, i)).reshape(e, h, i // 2)
    ), "w2 bytes wrong"
    decoded = ref_decode_kernel(packed13.reshape(e * 2 * i, h // 2)).reshape(
        e, 2 * i, h
    )
    # decoded is in the kernel's physical row order, so it must equal the
    # logical rows permuted the same way — and must NOT equal them as stored.
    assert torch.equal(decoded, w13[:, idx, :]), (
        "interleaved bytes must decode to the permuted logical rows"
    )
    assert not torch.equal(decoded, w13), "interleave did nothing"
    report["checks"]["packing"] = {
        "kernel_convention": True,
        "w4a16_convention": True,
        "xor8": True,
        "w13_scales_permuted": True,
        "w2_scales_unpermuted": True,
        "interleave_roundtrip": True,
    }


def check_checkpoint_headers(ckpt: str, report: dict[str, Any]) -> None:
    index = _read_json(f"{ckpt}/model.safetensors.index.json")
    headers: dict[str, dict[str, Any]] = {}
    n_expert = 0
    for rel in sorted(set(index["weight_map"].values())):
        if rel not in ("",):
            headers[rel] = read_header(f"{ckpt}/{rel}")
    for name, rel in index["weight_map"].items():
        if not name.endswith(EXPERT_SUFFIXES):
            continue
        n_expert += 1
        t = headers[rel][name]
        assert t["dtype"] == "I8", (name, t["dtype"])
        sn = headers[rel].get(name + "_scale")
        assert sn is not None, f"{name}: no scale sibling"
        assert sn["dtype"] == "F32", (name, sn["dtype"])
        k = t["shape"][-1]
        assert k % 128 == 0 and sn["shape"][-1] == k // 128, (name, sn["shape"])
    report["checks"]["headers"] = {"expert_tensors": n_expert}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--skip-dispatch", action="store_true")
    a = ap.parse_args(argv)
    report: dict[str, Any] = {"checks": {}, "failures": []}
    steps = [
        ("config_resolution", lambda: check_config(a.ckpt, report)),
        ("tensor_name_mapping", lambda: check_names(a.ckpt, report)),
        ("headers", lambda: check_checkpoint_headers(a.ckpt, report)),
        ("packing", lambda: check_packing(report)),
    ]
    for name, fn in steps:
        try:
            fn()
            print(f"OK   {name}", flush=True)
        except Exception as exc:  # a failed gate is a finding, report it
            report["failures"].append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"FAIL {name}: {exc}", flush=True)
    if not a.skip_dispatch:
        try:
            from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
                probe_w4a8_int8_backend,
            )
            from vllm.platforms import current_platform

            backend = probe_w4a8_int8_backend()
            report["checks"]["platform_probe"] = {
                "platform": current_platform.device_name,
                "backend": None if backend is None else backend.value,
            }
            print("platform probe:", report["checks"]["platform_probe"], flush=True)
        except Exception as exc:
            report["failures"].append(f"platform_probe: {exc}")
    report["ok"] = not report["failures"]
    print("CONTRACT_REPORT " + json.dumps(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
