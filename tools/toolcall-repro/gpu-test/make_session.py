#!/usr/bin/env python3
"""Emit a gpu-test session TOML that proves the parser fix end to end.

The session serves Qwen4-35B-A3B-W4A8 with `--tool-call-parser qwen4
--reasoning-parser qwen4` (the deployed service runs without the second flag),
overlays this worktree's two patched parser files on the image's site-packages,
and probes the reply of every reasoning/tool-call shape.

Usage: make_session.py <session-name> [--no-overlay]

--no-overlay serves the image's parser untouched, so the same session can show
the defect the fix addresses.
"""

import base64
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
SESSION_DIR = pathlib.Path(__file__).resolve().parent / "specs"
IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:"
    "v0.31.1rc0-75ab820b7c-justai149@sha256:"
    "003c3e1a4c1090a873c296c3d4f7ccea65d90db2e0bc711cbdd62c7d1350c4e8"
)
PATCHED = {
    "abstract_parser.py": "vllm/parser/abstract_parser.py",
    "parser_engine.py": "vllm/parser/engine/parser_engine.py",
}


def payload() -> dict[str, str]:
    files = {
        name: (REPO / rel).read_text()
        for name, rel in PATCHED.items()
    }
    files["probe_service.py"] = (
        pathlib.Path(__file__).resolve().parent / "probe_service.py"
    ).read_text()
    return {name: base64.b64encode(text.encode()).decode() for name, text in files.items()}


def script(blobs: dict[str, str], overlay: bool) -> str:
    lines = [
        "set -uo pipefail",
        'echo "parser under test: %s"' % ("patched" if overlay else "image"),
        "python3 - <<'PAYLOAD'",
        "import base64, pathlib",
        "BLOBS = {",
    ]
    for name, blob in blobs.items():
        lines.append(f'    {name!r}: {blob!r},')
    lines += [
        "}",
        "out = pathlib.Path('/work/payload')",
        "out.mkdir(parents=True, exist_ok=True)",
        "for name, blob in BLOBS.items():",
        "    (out / name).write_bytes(base64.b64decode(blob))",
        "PAYLOAD",
        "mkdir -p /work/triton /work/vllm-cache /work/aiter-jit",
    ]
    if overlay:
        lines += [
            "SP=/usr/local/lib/python3.12/dist-packages/vllm",
            "cp /work/payload/abstract_parser.py $SP/parser/abstract_parser.py",
            "cp /work/payload/parser_engine.py $SP/parser/engine/parser_engine.py",
            "find $SP -name __pycache__ -prune -exec rm -rf {} +",
            'sha256sum $SP/parser/abstract_parser.py $SP/parser/engine/parser_engine.py',
        ]
    lines += [
        'echo "=== starting the server ==="',
        "python3 -m vllm.entrypoints.openai.api_server /mnt/models \\",
        "  --served-model-name qwen/qwen4-35b-a3b \\",
        "  --tensor-parallel-size 2 --trust-remote-code \\",
        "  --enable-auto-tool-choice --tool-call-parser qwen4 \\",
        "  --reasoning-parser qwen4 \\",
        "  --max-model-len 16384 --max-num-seqs 8 \\",
        "  --gpu-memory-utilization 0.90 --generation-config vllm \\",
        "  --port 8000 --seed 42 > /work/server.log 2>&1 &",
        "SERVER=$!",
        "trap 'kill $SERVER 2>/dev/null' EXIT",
        "for i in $(seq 1 240); do",
        "  if curl -sf http://127.0.0.1:8000/health >/dev/null; then",
        '    echo "server healthy after ${i}0s"; break',
        "  fi",
        "  kill -0 $SERVER 2>/dev/null || { echo 'FATAL: server exited'; tail -40 /work/server.log; exit 1; }",
        "  sleep 10",
        "done",
        "curl -sf http://127.0.0.1:8000/health >/dev/null || { echo 'FATAL: never healthy'; tail -60 /work/server.log; exit 1; }",
        "echo '=== probing ==='",
        "python3 /work/payload/probe_service.py; RC=$?",
        "cp /work/server.log /results/server.log 2>/dev/null || true",
        "kill $SERVER 2>/dev/null || true",
        "echo \"probe rc=$RC\"",
        "exit $RC",
    ]
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    name = sys.argv[1]
    overlay = "--no-overlay" not in sys.argv
    body = script(payload(), overlay)
    toml = f'''# Tool-call / reasoning parser proof for Qwen4 (session `{name}`).
#
# The deployed service runs --tool-call-parser qwen4 WITHOUT --reasoning-parser,
# so the chain of thought and the `</think>` marker are served as `content`, and
# the parser drops the model's text after a tool call when the reply is not
# streamed. This session runs the same image with both parsers
# ({"the patched files overlaid on site-packages" if overlay else "the image's own parser, unpatched, as a control"})
# and probes the five reasoning/tool-call shapes end to end.
owner = "aviallon"
gpus = 2
lock_clocks = false
image = "{IMAGE}"
active_deadline_seconds = 5400
results = true
cpu = "16"
memory = "120Gi"
shm_size = "16Gi"
device_selectors = ['device.attributes["gpu.amd.com"].numaNode == 1']
host_mounts = [
  {{ path = "/srv/models/Qwen4-35B-A3B-W4A8", mount_path = "/mnt/models", read_only = true }},
]
script = \'\'\'
{body}
\'\'\'
[env]
HF_HUB_OFFLINE = "1"
TRANSFORMERS_OFFLINE = "1"
VLLM_WORKER_MULTIPROC_METHOD = "spawn"
PYTHONDONTWRITEBYTECODE = "1"
TRITON_CACHE_DIR = "/work/triton"
VLLM_CACHE_ROOT = "/work/vllm-cache"
AITER_JIT_DIR = "/work/aiter-jit"
'''
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    out = SESSION_DIR / f"{name}.toml"
    out.write_text(toml)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
