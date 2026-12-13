#!/usr/bin/env python3
"""Per-revision file identity for one HF repo, from the paths-info endpoint.

Two traps this tool exists to avoid:

1. `/api/models/<repo>/tree/main?revision=<sha>` **ignores** `revision` — it
   answers `main` whatever sha is asked, so a diff built on it reports "no file
   changed" for every revision. Nothing here uses the tree API.
2. A file has **two** hashes and they are not interchangeable:
     * `lfs.oid`  — sha256 of the file's bytes. This is the one to compare
       against a downloaded copy.
     * `xetHash` — the xet content hash, which is what `HEAD /resolve/<rev>/<file>`
       returns as `ETag`. Comparing a file's sha256 to that ETag reports a
       difference that does not exist.

`POST /api/models/<repo>/paths-info/<rev>` returns both per file, per revision.

The token is read from ~/.hf_token and travels in a request header only.

Usage:
  hf_paths_info.py <repo> --revs sha,sha,... [--files a,b] [--all]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

TOKEN = os.path.expanduser("~/.hf_token")
API = "https://huggingface.co/api/models"


def hdrs() -> dict[str, str]:
    h = {"User-Agent": "paths-info/1", "Content-Type": "application/json"}
    try:
        with open(TOKEN) as fh:
            tok = fh.read().strip()
    except OSError:
        tok = ""
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def post(url: str, body: dict) -> list[dict]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=hdrs(), method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def listing(repo: str) -> list[str]:
    files: list[str] = []
    url = f"{API}/{repo}/tree/main?expand=true&limit=100"
    while url:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=hdrs()), timeout=60
        ) as r:
            data = json.loads(r.read())
            link = r.headers.get("Link")
        files += [e["path"] for e in data if e.get("type") == "file"]
        url = None
        if link and 'rel="next"' in link:
            url = link.split("<")[1].split(">")[0]
    return files


def info(repo: str, rev: str, paths: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(paths), 50):
        chunk = paths[i : i + 50]
        body = {"paths": chunk, "expand": True}
        for e in post(f"{API}/{repo}/paths-info/{rev}", body):
            lfs = (e.get("lfs") or {}).get("oid")
            # only LFS blobs carry a content sha256; a plain git file has a
            # git blob sha1, which is a *different* digest and must not be
            # compared against a downloaded file's sha256.
            out[e["path"]] = {
                "sha256": lfs,
                "git_oid": None if lfs else e.get("oid"),
                "xet_hash": e.get("xetHash"),
                "size": e.get("size"),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--revs", required=True)
    ap.add_argument("--files", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    revs = [r.strip() for r in a.revs.split(",") if r.strip()]
    files = (
        listing(a.repo)
        if a.all
        else [f.strip() for f in (a.files or "").split(",") if f.strip()]
    )
    per = {rev: info(a.repo, rev, files) for rev in revs}
    print(f"{a.repo}: {len(files)} files x {len(revs)} revisions")

    changed = 0
    for path in files:
        rows = [per[r].get(path) for r in revs]
        hashes = {r["sha256"] or r["git_oid"] for r in rows if r}
        if len(hashes) < 2:
            continue
        changed += 1
        print(f"\n  {path}  ({rows[-1]['size']} B)")
        for rev, row in zip(revs, rows):
            if row is None:
                print(f"    {rev[:12]}  <absent>")
                continue
            if row["sha256"]:
                print(f"    {rev[:12]}  sha256={row['sha256']}")
            else:
                print(f"    {rev[:12]}  git-oid={row['git_oid']}  (not LFS)")
            if row["xet_hash"]:
                print(f"                 xet   ={row['xet_hash']}")
    print(
        f"\n{changed}/{len(files)} files changed across {','.join(r[:8] for r in revs)}"
    )
    if a.json:
        with open(a.json, "w") as f:
            json.dump(per, f, indent=1)
        print(f"table written to {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
