#!/usr/bin/env python3
"""Prove which source the `mtp.*` tensors of a W4A8 checkpoint were quantised from.

Two checkpoints live on the GPU node and the node has no Python, so every byte is
read with `tail -c`/`head -c` over ssh and processed here. Nothing is written to
the node.

For each `mtp.*` tensor of the candidate checkpoint:

* a bf16 passthrough tensor must be **byte-identical** to the source bf16 tensor
  of the same name (the quantiser copies every non-expert tensor verbatim);
* an int4 expert tensor must equal, **bit for bit**, what
  `quantize_qwen4_w4a8.py`'s own arithmetic produces from the source bf16
  (group-128, scale = max|w|/7, codes clamped to +-7, one int8 byte per code);
  its `_scale` tensor must equal the fp32 group scales.
  The quantiser is deterministic and pure numpy, so an exact match is proof of
  provenance, not a similarity.

Usage:
  verify_mtp_provenance.py --src DIR --cand DIR [--host aragorn]
                           [--only-experts] [--json out.json]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

QUANTIZER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "rebase-prep",
    "w4a8-qwen4",
    "quantize_qwen4_w4a8.py",
)


def load_quantizer():
    spec = importlib.util.spec_from_file_location("qw4", os.path.abspath(QUANTIZER))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["qw4"] = mod  # dataclasses resolve their module through here
    spec.loader.exec_module(mod)
    return mod


def ssh(host: str, cmd: str, binary: bool = False) -> bytes:
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, cmd],
        check=True,
        capture_output=True,
    )
    return r.stdout if binary else r.stdout


def remote_read(host: str, path: str, start: int, nbytes: int) -> bytes:
    """Bytes [start, start+nbytes) of a remote file, one hop, no temp file."""
    cmd = f"tail -c +{start + 1} {path} | head -c {nbytes}"
    data = ssh(host, cmd)
    if len(data) != nbytes:
        raise SystemExit(f"short read {path}+{start}: {len(data)} != {nbytes}")
    return data


def remote_header(host: str, path: str) -> tuple[dict, int]:
    head8 = remote_read(host, path, 0, 8)
    (hlen,) = __import__("struct").unpack("<Q", head8)
    raw = json.loads(remote_read(host, path, 8, hlen))
    raw.pop("__metadata__", None)
    return raw, 8 + hlen


def remote_range(host: str, path: str, hdr: dict, payload: int, name: str) -> bytes:
    t = hdr[name]
    return remote_read(
        host,
        path,
        payload + t["data_offsets"][0],
        t["data_offsets"][1] - t["data_offsets"][0],
    )


def index(root: str, host: str) -> dict:
    raw = ssh(host, f"cat {root}/model.safetensors.index.json")
    return json.loads(raw)["weight_map"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="bf16 checkpoint directory")
    ap.add_argument("--cand", required=True, help="candidate checkpoint directory")
    ap.add_argument("--host", default="aragorn")
    ap.add_argument("--only-experts", action="store_true")
    ap.add_argument("--skip-experts", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    qw4 = load_quantizer()
    src_map = index(a.src, a.host)
    cand_map = index(a.cand, a.host)
    mtp = sorted(k for k in cand_map if k.startswith("mtp."))
    print(f"candidate {a.cand}: {len(mtp)} mtp.* tensors; source {a.src}")

    hdr_cache: dict[str, tuple[dict, int]] = {}

    def hdr_of(root: str, shard: str):
        key = f"{root}/{shard}"
        if key not in hdr_cache:
            hdr_cache[key] = remote_header(a.host, key)
        return hdr_cache[key]

    report = {"src": a.src, "cand": a.cand, "tensors": [], "verdict": {}}
    for name in mtp:
        if name.endswith("_scale"):
            continue  # checked with its weight
        if a.only_experts and not qw4.is_expert_tensor(name):
            continue
        if a.skip_experts and qw4.is_expert_tensor(name):
            continue
        s_hdr, s_pay = hdr_of(a.src, src_map[name])
        c_hdr, c_pay = hdr_of(a.cand, cand_map[name])
        st, ct = s_hdr[name], c_hdr[name]
        entry = {
            "tensor": name,
            "src_dtype": st["dtype"],
            "cand_dtype": ct["dtype"],
            "src_shape": st["shape"],
            "cand_shape": ct["shape"],
            "shape_equal": st["shape"] == ct["shape"],
        }
        if qw4.is_expert_tensor(name):
            scale_name = qw4.scale_name(name)
            raw = remote_range(a.host, f"{a.src}/{src_map[name]}", s_hdr, s_pay, name)
            w = qw4.bf16_to_f32(raw, st["shape"])
            del raw
            codes, scales = qw4.f32_to_i8_codes(w)
            del w
            got = np.frombuffer(
                remote_range(a.host, f"{a.cand}/{cand_map[name]}", c_hdr, c_pay, name),
                dtype=np.int8,
            ).reshape(ct["shape"])
            got_scale = np.frombuffer(
                remote_range(
                    a.host,
                    f"{a.cand}/{cand_map[scale_name]}",
                    c_hdr,
                    c_pay,
                    scale_name,
                ),
                dtype="<f4",
            ).reshape(c_hdr[scale_name]["shape"])
            n_diff = int((got != codes).sum())
            entry |= {
                "codes_total": int(codes.size),
                "codes_differing": n_diff,
                "codes_identical": n_diff == 0,
                "scale_max_abs_rel_diff": float(
                    np.abs(got_scale - scales).max() / np.abs(scales).max()
                ),
                "scales_identical": bool(np.array_equal(got_scale, scales)),
                "cand_codes_range": [int(got.min()), int(got.max())],
                "src_codes_range": [int(codes.min()), int(codes.max())],
            }
            ref = qw4.dequantize(got, got_scale)
            tgt = qw4.dequantize(codes, scales)
            d = np.abs(ref - tgt)
            entry["dequant_max_abs_diff"] = float(d.max())
            entry["dequant_rel_rms"] = float(
                np.sqrt((d.astype(np.float64) ** 2).mean())
                / (np.sqrt((tgt.astype(np.float64) ** 2).mean()) + 1e-30)
            )
            del ref, tgt, d, got, codes, scales, got_scale
        else:
            s_raw = remote_range(a.host, f"{a.src}/{src_map[name]}", s_hdr, s_pay, name)
            c_raw = remote_range(
                a.host, f"{a.cand}/{cand_map[name]}", c_hdr, c_pay, name
            )
            same = s_raw == c_raw
            entry |= {
                "nbytes": len(s_raw),
                "src_sha256": hashlib.sha256(s_raw).hexdigest(),
                "cand_sha256": hashlib.sha256(c_raw).hexdigest(),
                "bytes_identical": same,
            }
            if not same and st["dtype"] == ct["dtype"] == "BF16":
                d = np.abs(
                    qw4.bf16_to_f32(s_raw, st["shape"])
                    - qw4.bf16_to_f32(c_raw, ct["shape"])
                )
                entry["max_abs_diff"] = float(d.max())
                entry["rel_rms"] = float(
                    d.astype(np.float64).__pow__(2).mean() ** 0.5
                    / (
                        np.abs(qw4.bf16_to_f32(c_raw, ct["shape"]))
                        .astype(np.float64)
                        .mean()
                        + 1e-30
                    )
                )
        report["tensors"].append(entry)
        tag = (
            "CODES eq"
            if entry.get("codes_identical")
            else ("BYTES eq" if entry.get("bytes_identical") else "DIFFERS")
        )
        print(f"  {tag:9s} {name}")

    identical = [
        t["tensor"]
        for t in report["tensors"]
        if t.get("codes_identical") or t.get("bytes_identical")
    ]
    report["verdict"] = {
        "tensors_checked": len(report["tensors"]),
        "tensors_identical": len(identical),
        "all_identical": len(identical) == len(report["tensors"]),
        "differing": [
            t["tensor"] for t in report["tensors"] if t["tensor"] not in identical
        ],
    }
    print(json.dumps(report["verdict"], indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
        print(f"report: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
