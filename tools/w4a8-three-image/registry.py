#!/usr/bin/env python3
"""List Harbor tags/digests for brio/vllm-gfx90a without leaking the robot secret.

The password is read from the operator's secrets file and used only inside a
Basic-auth header built in-process: it never enters argv, never an environment
variable of a child, and is never printed.

  registry.py tags          -> "<tag> <manifest-digest>" per line, numeric order
  registry.py digests LIST  -> digest for each tag given
  registry.py next          -> the next free justaiNN numero
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import urllib.request

REG = "y3992984.c1.gra9.container-registry.ovh.net"
REPO = "brio/vllm-gfx90a"
PW_FILE = os.environ.get(
    "REGISTRY_PASSWORD_FILE",
    os.path.expanduser("~/Programing/Pro/aragorn/helmfile/secrets/ovh-registry-password.txt"),
)


def _auth() -> str:
    with open(PW_FILE, "rb") as f:
        pw = f.read().strip()
    return "Basic " + base64.b64encode(b"robot$aragorn:" + pw).decode()


def _get(url: str, accept: str) -> tuple[str, dict]:
    req = urllib.request.Request(url, headers={"Authorization": _auth(), "Accept": accept})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode(), dict(r.headers)


def tags() -> list[str]:
    out: list[str] = []
    url = f"https://{REG}/v2/{REPO}/tags/list?n=1000"
    body, _ = _get(url, "application/json")
    out += json.loads(body).get("tags") or []
    return sorted(out, key=lambda t: (t.rsplit("justai", 1)[-1].isdigit(), len(t)))


def digest(tag: str) -> str:
    url = f"https://{REG}/v2/{REPO}/manifests/{tag}"
    accept = (
        "application/vnd.oci.image.index.v1+json,"
        "application/vnd.docker.distribution.manifest.list.v2+json,"
        "application/vnd.oci.image.manifest.v1+json,"
        "application/vnd.docker.distribution.manifest.v2+json"
    )
    _, hdrs = _get(url, accept)
    return hdrs.get("Docker-Content-Digest", "?")


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tags"
    ts = tags()
    if cmd == "tags":
        for t in ts:
            print(t)
    elif cmd == "next":
        nums = [int(m) for m in re.findall(r"justai(\d+)$", " ".join(ts))]
        print(f"{max(nums) + 1} (highest is justai{max(nums)})")
    elif cmd == "digests":
        for pat in sys.argv[2:]:
            hits = [t for t in ts if pat in t]
            if not hits:
                print(f"{pat}: ABSENT")
            for t in hits:
                print(f"{t} {digest(t)}")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
