#!/usr/bin/env python3
"""Per-revision file hashes for one HF repo (tree API), plus the mtp shard map.

Downloads nothing: the tree API reports each file's blob sha256 (LFS oid). The
`mtp.*` tensors are located by reading model.safetensors.index.json, and the
safetensors headers of the shards that hold them are read with HTTP Range
requests (a header is a few hundred KB, not 3.6 GB).

Token from ~/.hf_token, header only, never printed.

Usage:
  hf_mtp_provenance.py tree <repo> <rev> [<rev> ...]
  hf_mtp_provenance.py index <repo> <rev>
  hf_mtp_provenance.py headers <repo> <rev>
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request

TOKEN = os.path.expanduser("~/.hf_token")
API = "https://huggingface.co/api/models"
RES = "https://huggingface.co"


def headers() -> dict[str, str]:
    h = {"User-Agent": "mtp-provenance/1"}
    try:
        with open(TOKEN) as fh:
            tok = fh.read().strip()
    except OSError:
        tok = ""
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def fetch(url: str, extra: dict[str, str] | None = None) -> bytes:
    h = headers()
    if extra:
        h.update(extra)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def tree(repo: str, rev: str) -> list[dict]:
    path = f"{API}/{repo}/tree/main?recursive=true&expand=true"
    if rev:
        path += f"&revision={urllib.parse.quote(rev)}"
    return json.loads(fetch(path))


def cmd_tree(repo: str, revs: list[str]) -> int:
    per: dict[str, dict[str, str]] = {}
    for rev in revs:
        files = tree(repo, rev)
        m: dict[str, str] = {}
        for e in files:
            if e.get("type") != "file":
                continue
            lfs = e.get("lfs") or {}
            m[e["path"]] = lfs.get("oid") or lfs.get("sha256") or e.get("oid") or ""
        per[rev] = m
        print(f"rev {rev[:12]}: {len(m)} files")

    names = sorted(set().union(*[set(v) for v in per.values()]))
    base = revs[0]
    print(f"\n== per-file sha256 (base={base[:12]})")
    for n in names:
        vals = [per[r].get(n, "<absent>") for r in revs]
        if len(set(vals)) == 1:
            continue
        print(f"\n  {n}")
        for r, v in zip(revs, vals):
            print(f"    {r[:12]}  {v}")
    same = [n for n in names if len({per[r].get(n) for r in revs}) == 1]
    print(f"\n{len(same)} files identical across all {len(revs)} revisions")
    return 0


def cmd_index(repo: str, rev: str) -> int:
    url = f"{RES}/{repo}/resolve/{rev}/model.safetensors.index.json"
    idx = json.loads(fetch(url))
    wm = idx["weight_map"]
    mtp = {k: v for k, v in wm.items() if k.startswith("mtp.")}
    print(f"rev {rev[:12]}: {len(wm)} tensors, {len(mtp)} mtp.*")
    files = sorted(set(mtp.values()))
    print(f"mtp shards ({len(files)}):")
    for f in files:
        print(f"  {f}  ({len([k for k, v in mtp.items() if v == f])} mtp tensors)")
    cfg = json.loads(fetch(f"{RES}/{repo}/resolve/{rev}/config.json"))
    tc = cfg.get("text_config", cfg)
    for k in (
        "mtp",
        "mtp_num_hidden_layers",
        "mtp_use_dedicated_embeddings",
        "num_nextn_predict_layers",
    ):
        if k in tc:
            print(f"  config {k}: {json.dumps(tc[k])}")
    return 0


def read_header(repo: str, rev: str, path: str) -> dict:
    url = f"{RES}/{repo}/resolve/{rev}/{path}"
    n = int.from_bytes(fetch(url, {"Range": "bytes=0-7"}), "little")
    raw = fetch(url, {"Range": f"bytes=8-{8 + n - 1}"})
    return json.loads(raw)


def cmd_headers(repo: str, rev: str) -> int:
    idx = json.loads(fetch(f"{RES}/{repo}/resolve/{rev}/model.safetensors.index.json"))
    mtp = {k: v for k, v in idx["weight_map"].items() if k.startswith("mtp.")}
    for f in sorted(set(mtp.values())):
        h = read_header(repo, rev, f)
        names = [n for n in h if n != "__metadata__"]
        mine = sorted(n for n in names if n.startswith("mtp."))
        print(f"\n== {f}: {len(names)} tensors, {len(mine)} mtp.*")
        for n in mine:
            d = h[n]
            print(f"  {n}  {d['dtype']} {d['shape']}")
        meta = h.get("__metadata__") or {}
        if meta:
            print(f"  metadata: {json.dumps(meta)[:300]}")
    return 0


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    cmd, repo, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    if cmd == "tree":
        return cmd_tree(repo, rest)
    if cmd == "index":
        return cmd_index(repo, rest[0] if rest else "main")
    if cmd == "headers":
        return cmd_headers(repo, rest[0] if rest else "main")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
