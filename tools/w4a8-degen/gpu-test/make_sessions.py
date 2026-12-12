#!/usr/bin/env python3
"""Render one gpu-test session spec for the small-M decode diagnosis.

Payloads travel base64+xz as heredocs (the renderer's cap is 128 KiB per argv
element; the embedded script is a single heredoc line).

  make_sessions.py --name degen-diag-4 --script serve-degen.sh \\
      --image TAG@sha256:DIGEST
  make_sessions.py --name degen-bisect-1 --script serve-bisect.sh \\
      --gpus 1 --cpu 4 --memory 40Gi --image TAG@sha256:DIGEST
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
gpus = @GPUS@
lock_clocks = false
image = "@IMAGE@"
active_deadline_seconds = 10800
results = true
cpu = "@CPU@"
memory = "@MEMORY@"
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

WHAT = {
    "serve-degen.sh": "four serving arms, one variable each",
    "serve-census.sh": "the kernel census, 4 sequences vs 5",
    "serve-bisect.sh": "the module bisect, offline, one GPU",
    "serve-clean.sh": "the cache-free arms: nopc / nopc-c4",
    "serve-arms2.sh": "the QSA split-K arm and the two-instrument arm",
}
WHY = {
    "serve-degen.sh": """# The defect under diagnosis: n <= 4 requests in flight answer correctly, n >= 5
# are ruined — on this (production) image and on the fixed chain. Everything that
# changes between 4 and 5 is a switch, so one arm per switch, one pod, one client,
# and the same greedy prompt in every request of a batch: base / pathn0 / gnone /
# pathn0gnone / bi / noar / chunk4. `decprobe.py` records the top-k (token,
# logprob) stream per request, so a corrupted forward pass is a DIFFERENCE in the
# numbers rather than an opinion about the text.""",
    "serve-census.sh": """# What changes between a 4-sequence and a 5-sequence decode step, asked as a
# census rather than as a hypothesis: the same pod, image and flags twice under
# rocprofv3 with only the number of requests in flight differing, then a diff of
# kernel names, counts and grids.""",
    "serve-clean.sh": """# The cache-free repeat: with prefix caching on, a batch mixes cached and
# recomputed rows, so "the rows disagree" cannot be attributed to the batch
# mathematics. No caching, same switch set, same sweep, plus the W4A8 seam
# called in <= 4-row slices.""",
    "serve-arms2.sh": """# The two remaining dispatches that key on four: the Qwen4 sparse attention's
# split-K degree (64 splits at rows <= 4, 32 above) and both instruments at once.
# The QSA instrument calls the sparse attention one row at a time, which is exact
# and pins the split count at 64 for every row count.""",
    "serve-bisect.sh": """# The module bisect: every row of a batch carrying the same prompt must produce
# the same numbers, so the first leaf module whose rows disagree is where the
# batch stops being a stack of independent sequences. Offline LLM API, one GPU,
# eager and under FULL_DECODE_ONLY graphs.""",
}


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
    ap.add_argument("--name", required=True)
    ap.add_argument("--script", default="serve-degen.sh")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--cpu", default="14")
    ap.add_argument("--memory", default="120Gi")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    embeds = (
        "mkdir -p /work/dbg\n"
        + embed("/work/dbg/sitecustomize.py", PAYLOAD / "sitecustomize.py")
        + embed("/work/decprobe.py", PAYLOAD / "decprobe.py")
    )
    if a.script == "serve-census.sh":
        embeds += embed("/work/kcensus.py", PAYLOAD / "kcensus.py")
    if a.script == "serve-bisect.sh":
        embeds += embed("/work/layerbisect.py", PAYLOAD / "layerbisect.py")

    script = (
        HEAD.replace("@WHAT@", WHAT[a.script])
        .replace("@WHY@", WHY[a.script])
        .replace("@GPUS@", str(a.gpus))
        .replace("@CPU@", a.cpu)
        .replace("@MEMORY@", a.memory)
        .replace("@IMAGE@", a.image)
        + embeds
        + "\n"
        + (HERE / "scripts" / a.script).read_text()
        + TAIL
    )
    path = OUT / f"{a.name}.toml"
    path.write_text(script)
    print(f"wrote {path} ({len(script)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
