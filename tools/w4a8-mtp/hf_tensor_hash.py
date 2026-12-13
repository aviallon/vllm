#!/usr/bin/env python3
"""Hash the `mtp.*` tensor ranges of a safetensors shard at any HF revision.

Nothing is written to disk: each tensor's byte range is streamed and hashed in
chunks, so comparing the same ranges across two revisions (or against bytes on
another machine) costs the tensors' size in bandwidth, not the shards'.

The token is read from ~/.hf_token and sent in a header only.

Usage:
  hf_tensor_hash.py <repo> <rev> [--tensors a,b] [--json out.json] [--whole shard]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request

TOKEN = os.path.expanduser("~/.hf_token")
RES = "https://huggingface.co"
CHUNK = 32 << 20


def hdrs(extra: dict[str, str] | None = None) -> dict[str, str]:
    h = {"User-Agent": "tensor-hash/1"}
    try:
        with open(TOKEN) as fh:
            tok = fh.read().strip()
    except OSError:
        tok = ""
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    if extra:
        h.update(extra)
    return h


def get(url: str, rng: str | None = None) -> bytes:
    h = hdrs({"Range": rng} if rng else None)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def hash_range(url: str, start: int, nbytes: int) -> str:
    h = hashlib.sha256()
    off = start
    left = nbytes
    while left:
        n = min(CHUNK, left)
        h.update(get(url, f"bytes={off}-{off + n - 1}"))
        off += n
        left -= n
    return h.hexdigest()


def header_of(url: str) -> tuple[dict, int]:
    n = int.from_bytes(get(url, "bytes=0-7"), "little")
    return json.loads(get(url, f"bytes=8-{8 + n - 1}")), 8 + n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("rev")
    ap.add_argument("--tensors", default=None)
    ap.add_argument("--whole", default=None, help="hash this whole file")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.whole:
        url = f"{RES}/{a.repo}/resolve/{a.rev}/{a.whole}"
        size = 0
        h = hashlib.sha256()
        off = 0
        while True:
            n = min(CHUNK, 1 << 40)
            try:
                b = get(url, f"bytes={off}-{off + n - 1}")
            except urllib.error.HTTPError:
                break
            if not b:
                break
            h.update(b)
            off += len(b)
            size += len(b)
        print(
            json.dumps(
                {"rev": a.rev, "file": a.whole, "size": size, "sha256": h.hexdigest()},
                indent=1,
            )
        )
        return 0

    idx_url = f"{RES}/{a.repo}/resolve/{a.rev}/model.safetensors.index.json"
    idx = json.loads(get(idx_url))
    mtp = {k: v for k, v in idx["weight_map"].items() if k.startswith("mtp.")}
    want = None
    if a.tensors:
        want = [t.strip() for t in a.tensors.split(",") if t.strip()]
    out: dict[str, dict] = {}
    for shard in sorted(set(mtp.values())):
        url = f"{RES}/{a.repo}/resolve/{a.rev}/{shard}"
        hdr, payload = header_of(url)
        names = [n for n in (want or mtp) if mtp.get(n) == shard]
        for n in sorted(names):
            t = hdr.get(n)
            if t is None:
                out[n] = {"absent": True}
                print(f"  ABSENT   {n}")
                continue
            s, e = t["data_offsets"]
            digest = hash_range(url, payload + s, e - s)
            out[n] = {
                "dtype": t["dtype"],
                "shape": t["shape"],
                "nbytes": e - s,
                "sha256": digest,
            }
            print(f"  {digest[:16]}  {n}  {t['dtype']} {t['shape']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"written: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
