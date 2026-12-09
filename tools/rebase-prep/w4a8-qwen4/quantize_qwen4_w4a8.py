#!/usr/bin/env python3
"""Direct W4A8-int4 quantizer for Qwen4-35B-A3B (no llm-compressor).

llm-compressor cannot quantize this checkpoint: its GPTQ targets `nn.Linear`,
while Qwen4 stores its experts as fused rank-3 `nn.Parameter`s, and the
transformers version in the quantisation container does not know
`model_type: qwen4_moe` at all. This script writes the compressed-tensors
checkpoint the gfx90a W4A8 seam consumes, straight from the bf16 weights
(FORMAT.md in this directory is the contract it implements).

Subcommands:

  roundtrip  Measure the quantiser against its own decode path on ONE expert
             slice before anything is written (codes -> kernel nibbles ->
             `(nib ^ 8) - 8` -> dequant, error <= scale/2, plus the physical
             row interleave). Writes a JSON report.
  quantize   Stream the whole checkpoint: expert tensors -> int8 codes + fp32
             group-128 scales (`_scale` suffix, same fused rank-3 layout);
             every other tensor is copied byte for byte. Emits the shard
             headers, the index and a config.json carrying the
             compressed-tensors quantization_config.
  verify     Re-open the produced checkpoint and check the contract: dtypes,
             shapes, index coverage, bf16 passthrough byte-identity, and a
             dequantisation check against the source bf16 for sampled experts.

Only numpy is required (the weights live on the GPU node; there is no GPU in
this path, and no torch).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

GROUP = 128
CODE_MAX = 7  # symmetric int4 with scale = max|w|/7: the kernel clamps to +-7
EXPERT_RE = re.compile(r"\.mlp\.experts\.(gate_up_proj|down_proj)$")
ST_DTYPE = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "I8": 1, "U8": 1}
NUMPY_DTYPE = {
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "I8": "i1",
    "U8": "u1",
    "I32": "<i4",
    "I64": "<i8",
}

# The nibble conventions (ground truth: oracle/w4a8_int8.py's module comment and
# the vendored moe_w4a8.hip; the test suite pins them in
# tests/quantization/test_w4a8_int8_gfx90a_seam.py).
KERNEL_CONVENTION = "kernel"  # nib = code if code >= 0 else code + 16
W4A16_OFFSET_CONVENTION = "w4a16_offset"  # nib = code + 8


@dataclass
class Tensor:
    name: str
    dtype: str
    shape: list[int]
    start: int  # payload offset in the shard file
    nbytes: int

    @property
    def numel(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1


def _read_json(path: str) -> Any:
    return json.loads(pathlib.Path(path).read_text())


def read_header(path: str) -> tuple[dict[str, Tensor], int]:
    """Return (tensors in payload order, payload start offset)."""
    with open(path, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        raw = json.loads(fh.read(hlen))
    meta = raw.pop("__metadata__", None)
    tensors = [
        Tensor(
            name=name,
            dtype=info["dtype"],
            shape=list(info["shape"]),
            start=info["data_offsets"][0],
            nbytes=info["data_offsets"][1] - info["data_offsets"][0],
        )
        for name, info in raw.items()
    ]
    tensors.sort(key=lambda t: t.start)
    return {t.name: t for t in tensors}, 8 + hlen, meta


def bf16_to_f32(raw: bytes, shape: Iterable[int]) -> np.ndarray:
    """bfloat16 -> float32 by widening the exponent/mantissa by 16 bits."""
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(*shape)


def f32_to_i8_codes(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-`GROUP` int4 quantisation along the last axis.

    w: float32 [..., K]; returns (int8 codes in [-7, 7], fp32 scales [..., K/G]).
    """
    lead = w.shape[:-1]
    k = w.shape[-1]
    assert k % GROUP == 0, k
    wg = w.reshape(*lead, k // GROUP, GROUP)
    scales = np.abs(wg).max(axis=-1) / CODE_MAX
    # all-zero groups: any positive scale quantises them to zeros; 1.0 keeps
    # the checkpoint free of subnormals the kernel would have to multiply by.
    scales = np.where(scales > 0, scales, np.float32(1.0)).astype(np.float32)
    q = np.rint(wg / scales[..., None])
    np.clip(q, -CODE_MAX, CODE_MAX, out=q)
    return q.astype(np.int8).reshape(*lead, k), scales


def pack_kernel_nibbles(codes: np.ndarray) -> np.ndarray:
    """Pack int8 codes two-per-byte along the last axis, kernel convention."""
    v = codes.astype(np.int16)
    nib = np.where(v >= 0, v, v + 16)
    return ((nib[..., 1::2] << 4) | nib[..., 0::2]).astype(np.uint8)


def pack_w4a16_offset_nibbles(codes: np.ndarray) -> np.ndarray:
    v = codes.astype(np.int16) + 8
    return ((v[..., 1::2] << 4) | v[..., 0::2]).astype(np.uint8)


def decode_kernel_nibbles(packed: np.ndarray) -> np.ndarray:
    b = packed.astype(np.int16)
    lo = ((b & 0xF) ^ 8) - 8
    hi = (((b >> 4) & 0xF) ^ 8) - 8
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.int16)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def dequantize(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dense float32 view of the packed codes (the kernel's product)."""
    lead = codes.shape[:-1]
    k = codes.shape[-1]
    groups = k // GROUP
    dq = codes.reshape(*lead, groups, GROUP).astype(np.float32) * scales.reshape(
        *lead, groups, 1
    )
    return dq.reshape(*lead, k)


def interleave_index(i: int) -> np.ndarray:
    """The kernel's w13 physical row order: gate j at 2j, up j at 2j+1."""
    return np.stack([np.arange(i), np.arange(i, 2 * i)], axis=1).flatten()


def is_expert_tensor(name: str) -> bool:
    return EXPERT_RE.search(name) is not None


def scale_name(name: str) -> str:
    return f"{name}_scale"


def quantized_shapes(t: Tensor) -> tuple[list[int], list[int]]:
    """(weight shape, scale shape) of the quantised replacement."""
    *lead, k = t.shape
    assert k % GROUP == 0, (t.name, t.shape)
    return list(t.shape), [*lead, k // GROUP]


def ct_config(group_size: int = GROUP) -> dict[str, Any]:
    """The quantization_config block (see FORMAT.md for why each field)."""
    return {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": [r"re:.*experts\..*"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "strategy": "group",
                    "group_size": group_size,
                    "symmetric": True,
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "int",
                    "strategy": "token",
                    "symmetric": True,
                    "dynamic": True,
                },
            }
        },
        "ignore": [],
    }


# --------------------------------------------------------------------------
# roundtrip
# --------------------------------------------------------------------------


def cmd_roundtrip(args: argparse.Namespace) -> int:
    index = _read_json(os.path.join(args.src, "model.safetensors.index.json"))
    weight_map = index["weight_map"]
    targets = [
        n
        for n in weight_map
        if is_expert_tensor(n) and (args.tensor is None or args.tensor in n)
    ]
    if not targets:
        raise SystemExit("no expert tensor matched")
    # default: the first gate_up and the first down_proj
    picked: list[str] = []
    for suffix in ("gate_up_proj", "down_proj"):
        for n in sorted(targets):
            if n.endswith(suffix):
                picked.append(n)
                break
    if args.tensor:
        picked = targets

    report: dict[str, Any] = {"group": GROUP, "tensors": []}
    for name in picked:
        shard = os.path.join(args.src, weight_map[name])
        header, payload, _ = read_header(shard)
        t = header[name]
        with open(shard, "rb") as fh:
            fh.seek(payload + t.start)
            raw = fh.read(t.nbytes)
        assert t.dtype == "BF16"
        w = bf16_to_f32(raw, t.shape)
        # one expert is enough to prove the arithmetic; the interleave is a row
        # permutation, exercised on the same slice.
        e = args.expert
        we = np.ascontiguousarray(w[e])
        codes, scales = f32_to_i8_codes(we)
        packed = pack_kernel_nibbles(codes)
        decoded = decode_kernel_nibbles(packed)
        codes_ok = bool(np.array_equal(decoded.astype(np.int8), codes))
        deq = dequantize(codes, scales)
        err = np.abs(deq - we)
        tol = np.repeat(scales, GROUP, axis=-1) / 2
        worst_ratio = float((err / tol).max())
        n_codes = np.bincount((codes.astype(np.int16) + 8).ravel(), minlength=16)
        # the w4a16 packing of the same codes is XOR-8 apart, nibble for nibble:
        # one buffer cannot serve both decoders (pinned in the seam tests).
        w4a16 = pack_w4a16_offset_nibbles(codes)
        xor8 = bool(np.array_equal(packed, w4a16 ^ 0x88))
        back = decode_kernel_nibbles(w4a16)
        cross_broken = not bool(np.array_equal(back.astype(np.int8), codes))
        entry: dict[str, Any] = {
            "tensor": name,
            "expert": e,
            "shape": list(we.shape),
            "groups": int(we.shape[-1] // GROUP),
            "codes_in_range": bool(
                codes.min() >= -CODE_MAX and codes.max() <= CODE_MAX
            ),
            "kernel_decode_roundtrip": codes_ok,
            "dequant_max_abs_err": float(err.max()),
            "dequant_mean_abs_err": float(err.mean()),
            "worst_err_over_half_scale": worst_ratio,
            "within_half_scale": worst_ratio <= 1.000001,
            "scale_min": float(scales.min()),
            "scale_max": float(scales.max()),
            "code_histogram_-8..7": [int(x) for x in n_codes],
            "w4a16_pack_is_xor8": xor8,
            "w4a16_bytes_misread_by_kernel": cross_broken,
        }
        if name.endswith("gate_up_proj"):
            n_rows = we.shape[0]
            i = n_rows // 2
            idx = interleave_index(i)
            phys_codes = codes[idx]
            phys_scales = scales[idx]
            phys_back = decode_kernel_nibbles(pack_kernel_nibbles(phys_codes))
            entry["interleave"] = {
                "rows": int(n_rows),
                "internal_rows": int(i),
                "gate_row0_at_physical_0": bool(
                    np.array_equal(phys_codes[0], codes[0])
                ),
                "up_row0_at_physical_1": bool(np.array_equal(phys_codes[1], codes[i])),
                "permutation_is_bijective": bool(len(set(idx.tolist())) == n_rows),
                "physical_roundtrip_ok": bool(
                    np.array_equal(phys_back.astype(np.int8), phys_codes)
                ),
                "permuted_scales_row0_is_gate": bool(
                    np.array_equal(phys_scales[0], scales[0])
                ),
            }
        # reference cross-check against the campaign quantiser as written in
        # tests/quantization/test_w4a8_int8_gfx90a_seam.py (max|w|/7 per group,
        # clamp +-7) on a few rows. That reference divides by a zero scale for
        # an all-zero group (torch yields NaN codes there); compare only the
        # groups where the scale is non-zero — an all-zero group quantises to
        # zero codes under either rule.
        ref_ok = True
        for row in range(min(8, we.shape[0])):
            groups = we.shape[-1] // GROUP
            chunk = we[row].reshape(groups, GROUP)
            row_codes = codes[row].reshape(groups, GROUP)
            s_ref = np.abs(chunk).max(axis=-1) / CODE_MAX
            nonzero = s_ref > 0
            if nonzero.any():
                c_ref = np.clip(
                    np.rint(chunk[nonzero] / s_ref[nonzero, None]), -CODE_MAX, CODE_MAX
                )
                ref_ok = ref_ok and bool(
                    np.array_equal(c_ref.astype(np.int8), row_codes[nonzero])
                )
                ref_ok = ref_ok and bool(
                    np.array_equal(s_ref[nonzero], scales[row][nonzero])
                )
        entry["matches_campaign_reference"] = ref_ok
        report["tensors"].append(entry)
        del w, we, codes, scales, packed, deq, err

    report["ok"] = all(
        t["kernel_decode_roundtrip"]
        and t["within_half_scale"]
        and t["codes_in_range"]
        and t["matches_campaign_reference"]
        and t["w4a16_pack_is_xor8"]
        and t["w4a16_bytes_misread_by_kernel"]
        for t in report["tensors"]
    )
    out = json.dumps(report, indent=2)
    print(out)
    if args.report:
        with open(args.report, "w") as fh:
            fh.write(out + "\n")
    return 0 if report["ok"] else 1


# --------------------------------------------------------------------------
# quantize
# --------------------------------------------------------------------------


def _quantize_shard(job: tuple[str, str, str]) -> dict[str, Any]:
    """Worker: write one output shard; returns the tensors it wrote + its size."""
    src_path, dst_path, rel_name = job
    header, payload, meta = read_header(src_path)
    # Build the output header: expert weights gain a sibling `_scale` tensor.
    # (name, dtype, shape, offset, nbytes) in payload order
    out: list[tuple[str, str, list[int], int, int]] = []
    offset = 0
    entries: list[tuple[str, str, list[int], Tensor | None, str]] = []
    for name in sorted(header, key=lambda n: header[n].start):
        t = header[name]
        if is_expert_tensor(name):
            wshape, sshape = quantized_shapes(t)
            wbytes = int(np.prod(wshape))
            sbytes = int(np.prod(sshape)) * 4
            out.append((name, "I8", wshape, offset, wbytes))
            entries.append(("weight", name, wshape, t, "I8"))
            offset += wbytes
            sno = scale_name(name)
            out.append((sno, "F32", sshape, offset, sbytes))
            entries.append(("scale", sno, sshape, t, "F32"))
            offset += sbytes
        else:
            out.append((name, t.dtype, list(t.shape), offset, t.nbytes))
            entries.append(("copy", name, list(t.shape), t, t.dtype))
            offset += t.nbytes

    st_header: dict[str, Any] = {"__metadata__": meta or {"format": "pt"}}
    for name, dtype, shape, off, nbytes in out:
        st_header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [off, off + nbytes],
        }
    blob = json.dumps(st_header, separators=(",", ":")).encode()
    pad = (8 - len(blob) % 8) % 8
    blob += b" " * pad

    written: dict[str, str] = {}
    pending_scales: np.ndarray | None = None
    with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
        dst.write(struct.pack("<Q", len(blob)))
        dst.write(blob)
        for kind, name, _shape, t, _dtype in entries:
            assert t is not None
            written[name] = rel_name
            if kind == "copy":
                src.seek(payload + t.start)
                left = t.nbytes
                while left:
                    chunk = src.read(min(left, 64 << 20))
                    assert chunk
                    dst.write(chunk)
                    left -= len(chunk)
            elif kind == "weight":
                codes, pending_scales = _quantize_tensor(src, payload + t.start, t)
                dst.write(codes.tobytes())
                del codes
            else:  # the scale payload, right after its weight's codes
                assert pending_scales is not None, name
                dst.write(pending_scales.tobytes())
                pending_scales = None
    assert pending_scales is None
    return {
        "shard": rel_name,
        "tensors": written,
        "bytes": os.path.getsize(dst_path),
    }


def _quantize_tensor(
    src: Any, data_start: int, t: Tensor, chunk_experts: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Quantise a bf16 fused expert tensor [E, N, K] in expert chunks."""
    assert t.dtype == "BF16", (t.name, t.dtype)
    src.seek(data_start)
    e = t.shape[0]
    per_expert = t.numel // e
    codes = np.empty((e, per_expert), dtype=np.int8)
    n_groups = t.shape[-1] // GROUP
    scales = np.empty((e, per_expert // GROUP), dtype=np.float32)
    raw_bytes = per_expert * 2
    for e0 in range(0, e, chunk_experts):
        n = min(chunk_experts, e - e0)
        raw = src.read(raw_bytes * n)
        w = bf16_to_f32(raw, (n, per_expert))
        c, s = f32_to_i8_codes(w)
        codes[e0 : e0 + n] = c
        scales[e0 : e0 + n] = s
    return codes.reshape(*t.shape), scales.reshape(e, -1, n_groups)


AUX_SKIP = re.compile(
    r"^model-\d+-of-\d+\.safetensors$|^model\.safetensors\.index\.json$"
)


def cmd_quantize(args: argparse.Namespace) -> int:
    src, dst = args.src, args.dst
    index = _read_json(os.path.join(src, "model.safetensors.index.json"))
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    partial = bool(args.shards)
    if partial:  # smoke: convert a subset, write no index/config
        shards = [s for s in shards if any(f in s for f in args.shards.split(","))]
        if not shards:
            raise SystemExit("no shard matched --shards")
    os.makedirs(dst, exist_ok=True)

    # aux files verbatim (tokenizer code, preprocessor configs, tiktoken table)
    for entry in sorted(os.listdir(src)):
        if AUX_SKIP.search(entry) or entry in (".cache",) or partial:
            continue
        s_p, d_p = os.path.join(src, entry), os.path.join(dst, entry)
        if os.path.isdir(s_p):
            shutil.copytree(s_p, d_p, dirs_exist_ok=True)
        else:
            shutil.copyfile(s_p, d_p)

    jobs = [(os.path.join(src, rel), os.path.join(dst, rel), rel) for rel in shards]
    out_map: dict[str, str] = {}
    total_bytes = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, res in enumerate(pool.map(_quantize_shard, jobs), 1):
            out_map.update(res["tensors"])
            total_bytes += res["bytes"]
            size = res["bytes"] / 2**30
            print(f"[{i}/{len(jobs)}] {res['shard']} {size:.2f} GiB", flush=True)
    if partial:
        print(
            f"partial run: {len(out_map)} tensors across {len(shards)} shards "
            f"({total_bytes / 2**30:.2f} GiB); no index/config written"
        )
        return 0

    missing = set(weight_map) - set(out_map)
    if missing:
        raise SystemExit(f"tensors not written: {sorted(missing)[:5]}")

    new_index = copy.deepcopy(index)
    new_index["weight_map"] = out_map
    meta = dict(index.get("metadata") or {})
    meta["total_size"] = sum(os.path.getsize(os.path.join(dst, rel)) for rel in shards)
    new_index["metadata"] = meta
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as fh:
        json.dump(new_index, fh, indent=2)

    config = _read_json(os.path.join(src, "config.json"))
    config["quantization_config"] = ct_config()
    with open(os.path.join(dst, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
        fh.write("\n")
    print(
        f"wrote {len(out_map)} tensors across {len(shards)} shards "
        f"({total_bytes / 2**30:.2f} GiB) -> {dst}"
    )
    return 0


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------


def cmd_verify(args: argparse.Namespace) -> int:
    src, dst = args.src, args.dst
    src_index = _read_json(os.path.join(src, "model.safetensors.index.json"))
    dst_index = _read_json(os.path.join(dst, "model.safetensors.index.json"))
    report: dict[str, Any] = {"checks": {}, "failures": []}

    def check(name: str, ok: bool, detail: Any = None) -> None:
        report["checks"][name] = ok if detail is None else {"ok": ok, "detail": detail}
        if not ok:
            report["failures"].append(name)

    cfg = _read_json(os.path.join(dst, "config.json"))
    qc = cfg.get("quantization_config", {})
    check("config.has_quantization_config", bool(qc))
    check(
        "config.format_int_quantized",
        qc.get("format") == "int-quantized",
        qc.get("format"),
    )
    grp = next(iter(qc.get("config_groups", {}).values()), {})
    check("config.weights_group128", grp.get("weights", {}).get("group_size") == GROUP)
    check("config.weights_4bit", grp.get("weights", {}).get("num_bits") == 4)
    check(
        "config.inputs_token_dynamic_int8",
        grp.get("input_activations", {}).get("strategy") == "token"
        and grp.get("input_activations", {}).get("dynamic") is True
        and grp.get("input_activations", {}).get("num_bits") == 8,
        grp.get("input_activations"),
    )

    check(
        "index.covers_source",
        set(src_index["weight_map"]) <= set(dst_index["weight_map"]),
    )
    extra = set(dst_index["weight_map"]) - set(src_index["weight_map"])
    check(
        "index.extra_are_scales",
        all(n.endswith("_scale") for n in extra),
        len(extra),
    )

    # headers: dtype/shape/name contract, per shard
    header_fail: list[str] = []
    total_bytes = 0
    n_expert = 0
    for rel in sorted(set(dst_index["weight_map"].values())):
        header, payload, _ = read_header(os.path.join(dst, rel))
        total_bytes += os.path.getsize(os.path.join(dst, rel))
        for name, t in header.items():
            if is_expert_tensor(name):
                n_expert += 1
                wshape, sshape = quantized_shapes(
                    Tensor(name, "BF16", _source_shape(src_index, src, name), 0, 0)
                )
                if t.dtype != "I8" or t.shape != wshape:
                    header_fail.append(f"{name}: {t.dtype} {t.shape} != I8 {wshape}")
                sno = scale_name(name)
                s = header.get(sno)
                if s is None or s.dtype != "F32" or s.shape != sshape:
                    header_fail.append(f"{sno}: missing/wrong")
            elif t.dtype == "BF16" and name in src_index["weight_map"]:
                pass
    check("headers.expert_dtype_shape", not header_fail, header_fail[:8])
    n_expert_src = sum(1 for n in src_index["weight_map"] if is_expert_tensor(n))
    check(
        "headers.expert_tensor_count",
        n_expert == n_expert_src,
        [n_expert, n_expert_src],
    )

    # bf16 passthrough byte identity on a sample of non-expert tensors
    samples: list[str] = []
    for name in sorted(src_index["weight_map"]):
        if not is_expert_tensor(name) and len(samples) < 6:
            samples.append(name)
    mismatch: list[str] = []
    for name in samples:
        a = _read_payload(os.path.join(src, src_index["weight_map"][name]), name)
        b = _read_payload(os.path.join(dst, dst_index["weight_map"][name]), name)
        if hashlib.sha256(a).digest() != hashlib.sha256(b).digest():
            mismatch.append(name)
    check("passthrough.byte_identical", not mismatch, mismatch)

    # dequantisation against the source bf16, on sampled expert tensors
    expert_names = sorted(n for n in src_index["weight_map"] if is_expert_tensor(n))
    pick = [
        next(n for n in expert_names if n.endswith("gate_up_proj")),
        next(n for n in expert_names if n.endswith("down_proj")),
        next(
            n
            for n in reversed(expert_names)
            if n.endswith("gate_up_proj") and not n.startswith("model.")
        )
        if any(not n.startswith("model.") for n in expert_names)
        else expert_names[-1],
    ]
    pick = sorted(set(pick))
    deq_fail: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for name in pick:
        w = bf16_to_f32(
            _read_payload(os.path.join(src, src_index["weight_map"][name]), name),
            _source_shape(src_index, src, name),
        )
        codes = np.frombuffer(
            _read_payload(os.path.join(dst, dst_index["weight_map"][name]), name),
            dtype=np.int8,
        ).reshape(w.shape)
        scales = np.frombuffer(
            _read_payload(
                os.path.join(dst, dst_index["weight_map"][scale_name(name)]),
                scale_name(name),
            ),
            dtype="<f4",
        ).reshape(*w.shape[:-1], w.shape[-1] // GROUP)
        e = 0
        deq = dequantize(codes[e], scales[e])
        err = np.abs(deq - w[e])
        half = np.repeat(scales[e], GROUP, axis=-1) / 2
        ratio = float((err / half).max())
        details.append(
            {
                "tensor": name,
                "expert": e,
                "max_abs_err": float(err.max()),
                "worst_err_over_half_scale": ratio,
                "codes_in_range": bool(
                    codes.min() >= -CODE_MAX and codes.max() <= CODE_MAX
                ),
                "scales_finite_positive": bool(
                    np.isfinite(scales).all() and (scales > 0).all()
                ),
            }
        )
        codes_ok = codes.min() >= -CODE_MAX and codes.max() <= CODE_MAX
        if not (ratio <= 1.000001 and codes_ok):
            deq_fail.append(details[-1])
    check("dequant.within_half_scale", not deq_fail, details)
    report["disk_bytes"] = total_bytes
    report["ok"] = not report["failures"]
    out = json.dumps(report, indent=2)
    print(out)
    if args.report:
        with open(args.report, "w") as fh:
            fh.write(out + "\n")
    return 0 if report["ok"] else 1


_SHAPE_CACHE: dict[str, dict[str, list[int]]] = {}


def _source_shape(index: dict[str, Any], src: str, name: str) -> list[int]:
    rel = index["weight_map"][name]
    if rel not in _SHAPE_CACHE:
        header, _, _ = read_header(os.path.join(src, rel))
        _SHAPE_CACHE[rel] = {n: list(t.shape) for n, t in header.items()}
    return _SHAPE_CACHE[rel][name]


def _read_payload(path: str, name: str) -> bytes:
    header, payload, _ = read_header(path)
    t = header[name]
    with open(path, "rb") as fh:
        fh.seek(payload + t.start)
        return fh.read(t.nbytes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    rt = sub.add_parser("roundtrip", help="quantise one expert slice and prove it")
    rt.add_argument("--src", required=True)
    rt.add_argument("--tensor", default=None, help="substring filter")
    rt.add_argument("--expert", type=int, default=0)
    rt.add_argument("--report", default=None)
    rt.set_defaults(func=cmd_roundtrip)

    q = sub.add_parser("quantize", help="write the W4A8-int4 checkpoint")
    q.add_argument("--src", required=True)
    q.add_argument("--dst", required=True)
    q.add_argument("--jobs", type=int, default=8)
    q.add_argument(
        "--shards",
        default=None,
        help="comma-separated shard-name substrings (smoke run: no index/config)",
    )
    q.set_defaults(func=cmd_quantize)

    v = sub.add_parser("verify", help="re-open the checkpoint and check the contract")
    v.add_argument("--src", required=True)
    v.add_argument("--dst", required=True)
    v.add_argument("--report", default=None)
    v.set_defaults(func=cmd_verify)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
