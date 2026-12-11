#!/usr/bin/env python3
"""Render the two REPAIR sessions (anchor + repaired serving arms).

  fuse-chain-anchor-1  2 GPUs, the production anchor image (justai127) alone:
                       one unprofiled arm, F1 c=1 twice, the coherence probes.
                       It is the A/B reference; nothing else runs beside it, so
                       no co-tenant contaminates either side.
  fuse-chain-fix-2     2 GPUs, the repaired image: arms 0 / 1 / 3 / default, F1
                       c=1 twice each + probes, then a profiled serve per side
                       for the kernel census.

Payloads travel base64+xz as heredocs (the renderer's cap is 128 KiB per argv
element).

Usage: make_sessions_repair.py --image TAG@sha256:DIGEST [--anchor TAG@sha256:DIGEST] [--only anchor|fix]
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

HEAD = """# FUSE-CHAIN repair session — @WHAT@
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
@EXTRA_ENV@HSA_ENABLE_IPC_MODE_LEGACY = "0"
VLLM_WORKER_MULTIPROC_METHOD = "spawn"
PYTHONDONTWRITEBYTECODE = "1"
VLLM_ROCM_DENSE_GEMM_PATH_N = "1"
VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION = "1"
"""

ANCHOR_WHAT = "the anchor image (justai127), alone"
ANCHOR_WHY = """# The A/B reference, measured the same day, on the same two cards, with the same
# client and flags as the repaired arms — which is the only way its number sits
# beside theirs. One arm, unset VLLM_W4A8_FUSE_CHAIN (that image predates the
# switch), two aiperf passes, then the coherence probes: 8 requests in flight and
# a 1024-token prompt with prompt_logprobs, so the repairs that follow can be
# diffed against a serving engine that is known good."""

FIX_WHAT = "the repaired image, arms 0/1/3/default"
FIX_WHY = """# The serving arms, now that the wrapper's flat accumulator is viewed before the
# dtype copy (7575dfc943). Four arms differing by ONE environment variable, two
# aiperf passes each, then the probes; last, one profiled serve per side so the
# cascade's kernels are proved ON THE WIRE by name and count — a flag set or a
# vendored file proves nothing."""


def embed(dest: str, path: Path) -> str:
    blob = base64.b64encode(lzma.compress(path.read_bytes(), preset=9)).decode()
    return (f'{XZDECODE} > {dest} <<\'B64\'\n{blob}\nB64\n'
            f'echo "{hashlib.sha256(path.read_bytes()).hexdigest()}  {dest}" '
            f'| sha256sum -c -\n')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="the repaired TAG@sha256:digest")
    ap.add_argument("--anchor", required=True, help="justai127 TAG@sha256:digest")
    ap.add_argument("--only", choices=("anchor", "fix"), default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    embeds = (embed("/work/probe.py", PAYLOAD / "probe.py")
              + embed("/work/client.py", PAYLOAD / "client.py")
              + embed("/work/census.py", PAYLOAD / "census.py")
              + embed("/work/extract.py", PAYLOAD / "extract.py"))
    body = (HERE / "scripts/serve-repair.sh").read_text()

    def render(what: str, why: str, image: str, extra_env: str) -> str:
        script = (HEAD.replace("@WHAT@", what).replace("@WHY@", why)
                  + embeds + "\n"
                  + body.replace("@IMAGE@", image)
                  + TAIL.replace("@EXTRA_ENV@", extra_env))
        return script.replace("@IMAGE@", image)

    if a.only in (None, "anchor"):
        s = render(ANCHOR_WHAT, ANCHOR_WHY, a.anchor,
                   'ARMS = "unset"\nPROF_ARMS = ""\nANCHOR_TAG = "anchor"\n'
                   'REF_TAG = "anchor"\n')
        (OUT / "fuse-chain-anchor-1.toml").write_text(s)
        print("wrote specs/fuse-chain-anchor-1.toml")
    if a.only in (None, "fix"):
        s = render(FIX_WHAT, FIX_WHY, a.image,
                   'ARMS = "0 1 3 unset"\nPROF_ARMS = "0"\n')
        (OUT / "fuse-chain-fix-5.toml").write_text(s)
        print("wrote specs/fuse-chain-fix-5.toml")

    for f in sorted(OUT.glob("fuse-chain-*.toml")):
        n = len(f.read_text())
        print(f"  {f.name}: {n} bytes"
              f"{'  (OVER 120 KiB!)' if n > 120_000 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
