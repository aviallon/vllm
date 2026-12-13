#!/usr/bin/env python3
"""Read a HuggingFace model repo's revision history and file index.

The token is read from ~/.hf_token and only ever travels in a request header:
never printed, never in argv.

Usage: hf_revisions.py <repo_id> [--commits N] [--files] [--search Qwen4]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

TOKEN = os.path.expanduser("~/.hf_token")


def _headers() -> dict[str, str]:
    h = {"User-Agent": "hf_revisions/1"}
    try:
        with open(TOKEN) as fh:
            tok = fh.read().strip()
    except OSError:
        tok = ""
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def get(url: str) -> tuple[int, object]:
    req = urllib.request.Request(url, headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode()[:200]
        return e.code, body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default=None)
    ap.add_argument("--commits", type=int, default=20)
    ap.add_argument("--files", action="store_true")
    ap.add_argument("--search", default=None)
    a = ap.parse_args()

    if a.search is not None:
        code, data = get(
            f"https://huggingface.co/api/models?author=Qwen&search={a.search}&limit=50"
        )
        if code != 200 or not isinstance(data, list):
            print(f"search failed {code} {data}")
            return 1
        for m in data:
            print(
                f"{m.get('modelId')}  modified={m.get('lastModified')}"
                f"  sha={m.get('sha')}"
            )
        return 0

    code, info = get(f"https://huggingface.co/api/models/{a.repo}")
    if code != 200 or not isinstance(info, dict):
        print(f"model info failed {code} {info}")
        return 1
    print("== model info")
    for k in ("modelId", "sha", "lastModified", "createdAt", "updatedAt", "private"):
        print(f"  {k}: {info.get(k)}")
    sib = info.get("siblings") or []
    print(f"  siblings: {len(sib)} files")

    print(f"\n== commits (last {a.commits})")
    code, commits = get(
        f"https://huggingface.co/api/models/{a.repo}/commits/main?limit={a.commits}"
    )
    if code != 200 or not isinstance(commits, list):
        print(f"commits failed {code} {str(commits)[:300]}")
    else:
        for c in commits:
            title = c.get("title", "").strip()[:90]
            print(f"  {c.get('date')}  {c.get('id')[:12]}  {title}")

    if a.files:
        print("\n== files")
        for s in sib:
            print(f"  {s.get('rfilename')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
