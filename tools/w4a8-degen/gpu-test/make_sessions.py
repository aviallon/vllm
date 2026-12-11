#!/usr/bin/env python3
"""Render the small-M decode diagnosis session.

  degen-diag-1   2 GPUs, the production anchor image (justai127 — the image the
                 defect was first seen on), four serving arms in one pod, one
                 variable each: base / pathn0 / gnone / pathn0gnone.

Payloads travel base64+xz as heredocs (the renderer's cap is 128 KiB per argv
element; the embedded script is a single heredoc line).

Usage: make_sessions.py --image TAG@sha256:DIGEST [--name degen-diag-1]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import lzma
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"
OUT = HERE / "specs"

XZDECODE = (
    'python3 -c "import base64,lzma,sys;'
    'sys.stdout.buffer.write(lzma.decompress(base64.b64decode(sys.stdin.read())))"'
)

HEAD = """# DEGEN diagnosis session — @WHAT@
#
# @WHY@
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 10800
results = true
cpu = "14"
memory = "120Gi"
shm_size = "16Gi"
ttl_seconds_after_finished = 86400

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

script = '''
"""

TAIL = """'''

# LAST in the file on purpose: in TOML every key after a table header belongs to
# that table (a `script` written below [env] becomes env.script).
[env]
HSA_ENABLE_IPC_MODE_LEGACY = "0"
VLLM_WORKER_MULTIPROC_METHOD = "spawn"
PYTHONDONTWRITEBYTECODE = "1"
"""

WHAT = "four serving arms, one variable each"
WHY = """# The defect under diagnosis: n <= 4 requests in flight answer correctly, n >= 5
# are ruined from the FIRST token, on this (production) image and on the fixed
# chain. Everything that changes between 4 and 5 is a switch, so one arm per
# switch, one pod, one client, and the same greedy prompt in every request of a
# batch: base / pathn0 / gnone / pathn0gnone. `decprobe.py` records the top-k
# (token, logprob) stream per request, so a corrupted forward pass is a
# DIFFERENCE in the numbers rather than an opinion about the text."""


def embed(dest: str, path: Path) -> str:
    blob = base64.b64encode(lzma.compress(path.read_bytes(), preset=9)).decode()
    return (
        f"{XZDECODE} > {dest} <<'B64'\n{blob}\nB64\n"
        f'echo "{hashlib.sha256(path.read_bytes()).hexdigest()}  {dest}" '
        f"| sha256sum -c -\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--name", default="degen-diag-1")
    ap.add_argument("--script", default="serve-degen.sh")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    body = (HERE / "scripts" / a.script).read_text()
    script = (
        HEAD.replace("@WHAT@", WHAT).replace("@WHY@", WHY)
        + "mkdir -p /work/dbg\n"
        + embed("/work/dbg/sitecustomize.py", PAYLOAD / "sitecustomize.py")
        + embed("/work/decprobe.py", PAYLOAD / "decprobe.py")
        + (
            embed("/work/kcensus.py", PAYLOAD / "kcensus.py")
            if a.script == "serve-census.sh"
            else ""
        )
        + "\n"
        + body
        + TAIL
    ).replace("@IMAGE@", a.image)
    path = OUT / f"{a.name}.toml"
    path.write_text(script)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
