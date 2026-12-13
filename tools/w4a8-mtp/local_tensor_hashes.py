#!/usr/bin/env python3
"""Per-tensor sha256 of the `mtp.*` tensors of a checkpoint on another machine.

The node has no Python, so the offsets come from the shard's own safetensors
header (read with `head -c`) and the digests from one `sha256sum` per tensor,
all of them batched into a single ssh command per shard.

Usage: local_tensor_hashes.py <root> [--host aragorn] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys


def ssh(host: str, cmd: str) -> bytes:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, cmd], check=True, capture_output=True
    ).stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--host", default="aragorn")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    idx = json.loads(ssh(a.host, f"cat {a.root}/model.safetensors.index.json"))
    mtp = {k: v for k, v in idx["weight_map"].items() if k.startswith("mtp.")}
    out: dict[str, dict] = {}
    for shard in sorted(set(mtp.values())):
        path = f"{a.root}/{shard}"
        hlen = struct.unpack("<Q", ssh(a.host, f"head -c 8 {path}"))[0]
        hdr = json.loads(ssh(a.host, f"tail -c +9 {path} | head -c {hlen}"))
        hdr.pop("__metadata__", None)
        lines = []
        names = []
        for n in sorted(k for k in mtp if mtp[k] == shard):
            t = hdr[n]
            s, e = t["data_offsets"]
            lines.append(
                f"tail -c +{8 + hlen + s + 1} {path} | head -c {e - s} | sha256sum"
            )
            names.append(n)
        digests = ssh(a.host, "; ".join(lines)).decode().split("\n")
        for n, line in zip(names, digests):
            t = hdr[n]
            s, e = t["data_offsets"]
            out[n] = {
                "dtype": t["dtype"],
                "shape": t["shape"],
                "nbytes": e - s,
                "sha256": line.split()[0] if line.strip() else None,
            }
            print(f"  {out[n]['sha256'][:16]}  {n}  {t['dtype']} {t['shape']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"written: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
