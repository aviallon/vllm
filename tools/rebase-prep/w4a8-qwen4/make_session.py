#!/usr/bin/env python3
# ruff: noqa: E501  (its body is a shell template, not Python prose)
"""Render the Qwen4 W4A8 gpu-test session TOML with the repo scripts inlined.

The session container has no checkout of this repo, so the three scripts the run
needs (the quantiser — for its safetensors reader, the contract check, the
harness) are embedded verbatim as bash heredocs. This keeps the session
reproducible from the repo file contents: what runs is what is committed, and
the script cannot drift from a copy pasted somewhere else.

Usage: make_session.py <session-name> [--model DIR] [--src DIR] > session.toml
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121@"
    "sha256:649411d4e0de241baa44275be6bcfaa536d1d668ef5a33bb1730839918f9f9bf"
)

HEREDOCS = {
    "quantize_qwen4_w4a8.py": "QW4QUANT",
    "qw4_probe.py": "QW4PROBE",
    "contract_check.py": "QW4CONTRACT",
    "session_harness.py": "QW4HARNESS",
}


def embed() -> str:
    out = []
    for name, tag in HEREDOCS.items():
        body = (HERE / name).read_text()
        assert f"\n{tag}\n" not in body, f"{name} contains the heredoc tag {tag}"
        assert "'''" not in body, f"{name} contains a triple quote"
        out.append(f"cat > /work/{name} <<'{tag}'\n{body}{tag}\n")
    return "\n".join(out)


TEMPLATE = """\
# Qwen4-35B-A3B in W4A8-int4 (int4 group-128 weights, dynamic per-token int8
# activations) on the FINAL seam-merged wheel, TP=2 on 2x MI210 (gfx90a).
#
# The checkpoint is produced on this node by tools/rebase-prep/w4a8-qwen4/
# quantize_qwen4_w4a8.py (direct quantiser: llm-compressor cannot see
# model_type qwen4_moe, and Qwen4's experts are fused rank-3 Parameters, not
# nn.Linear) and verified by contract_check.py before any GPU work.
#
# Gate 1  identity: image digest, wheel, 2x gfx90a, /srv/models mount, shards.
# Gate 2  contract: config.json -> CompressedTensorsW4A8Int8MoEMethod on the
#         expert layers only; fused tensor names -> w13/w2 (+_scale) params;
#         kernel nibble convention + w13 interleave, against independent
#         references.
# Gate 3  load + dispatch: the experts module is Gfx90aW4A8Int8Experts and the
#         method resolved GFX90A_HIP (asserted on the object, and the DEBUG log
#         line is quoted).
# Gate 4  landmine: the live `experts.w1_scale` equals the SOURCE bf16 rows in
#         the kernel's interleaved order (and does NOT equal the unpermuted
#         reading) — the scale-install fix, proven at runtime.
# Gate 5  coherence: 3 greedy prompts, offline.
# Gate 6  serve: `vllm serve` (production entrypoint) answers greedy requests.
owner = "aviallon"
gpus = 2
lock_clocks = false
image = "{image}"
active_deadline_seconds = 7200
results = true
cpu = "16"
memory = "120Gi"
shm_size = "16Gi"

script = '''
set -uo pipefail
mkdir -p /work /results
echo "=== identity (final seam-merged wheel 05ebd35c43) ==="
python3 -c 'import torch; print("device_count", torch.cuda.device_count()); [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), round(torch.cuda.get_device_properties(i).total_memory/2**30,1), "GiB") for i in range(torch.cuda.device_count())]'
python3 - <<'IDEOF'
import importlib.metadata as m

import torch
import vllm
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx90a

print("vllm", vllm.__version__)
print("dist:", "vllm", m.version("vllm"), "| orjson", m.version("orjson"),
      "| tilelang", m.version("tilelang"))
print("platform", current_platform.device_name, "is_rocm", current_platform.is_rocm(),
      "on_gfx90a", on_gfx90a())
print("SEAM_OP_REGISTERED:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a)
IDEOF
echo "checkpoint:"; ls -la /srv/models/Qwen4-35B-A3B-W4A8/model-00001-of-00033.safetensors
ls /srv/models/Qwen4-35B-A3B-W4A8/*.safetensors | wc -l
du -sh /srv/models/Qwen4-35B-A3B-W4A8
python3 -c 'import json; c=json.load(open("/srv/models/Qwen4-35B-A3B-W4A8/config.json")); print("QUANT_CONFIG", json.dumps(c["quantization_config"]))'
df -h /dev/shm | tail -1

{heredocs}

echo "=== gate 2: checkpoint contract (CPU checks, vLLM's own rules) ==="
python3 /work/contract_check.py --ckpt /srv/models/Qwen4-35B-A3B-W4A8
CONTRACT_RC=$?
echo "CONTRACT_RC=$CONTRACT_RC"
[ "$CONTRACT_RC" = 0 ] || { echo "FATAL: contract gate failed, not spending GPU time"; exit "$CONTRACT_RC"; }

# far-coop lesson (2026-12-07): the nightly sets HSA_ENABLE_IPC_MODE_LEGACY=1,
# which breaks hipIpcGetMemHandle on ROCm 10 / gfx90a; TP=2 needs IPC.
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/work
export VLLM_LOGGING_LEVEL=DEBUG
# collective_rpc ships a Python callable to the workers; vLLM's msgpack encoder
# refuses functions unless this documented escape hatch is on. One-shot pod,
# trusted code, so the fallback is enabled deliberately (the alternative is to
# parse the log for evidence, which is weaker than reading the object).
export VLLM_ALLOW_INSECURE_SERIALIZATION=1

echo "=== gate 3-5: load, dispatch + landmine probes, generations ==="
python3 /work/session_harness.py --model /srv/models/Qwen4-35B-A3B-W4A8 \
  --src /srv/models/Qwen4-35B-A3B --report /results/w4a8-run-report.json \
  > /results/load.log 2>&1
RUN_RC=$?
echo "RUN_RC=$RUN_RC"
echo "--- the dispatch evidence from the load log (DEBUG level) ---"
grep -nE "W4A8 Int8|W4A8Int8|GFX90A|Gfx90a|Using .*backend" /results/load.log | head -40
echo "--- harness gates (from the report it wrote) ---"
python3 - <<'PARSEOF'
import json
r = json.load(open("/results/w4a8-run-report.json"))
for k, v in r["gates"].items():
    print(("PASS " if v else "FAIL ") + k)
print("LOAD_SECONDS", r["load_seconds"])
for g in r["generations"]:
    print("GEN", repr(g["text"][:160]))
for k in sorted(r):
    if k.startswith("landmine/"):
        print(k, "matches=", r[k]["matches"], "max_rel_diff=", r[k]["max_rel_diff"])
    if k.startswith("negative_control/"):
        print(k, "differs_from_installed=", r[k])
PARSEOF
[ "$RUN_RC" = 0 ] || { echo "FATAL: W4A8 run failed (see /results/load.log)"; tail -60 /results/load.log; exit "$RUN_RC"; }

echo "=== gate 6: vllm serve (production entrypoint) ==="
vllm serve /srv/models/Qwen4-35B-A3B-W4A8 \
  --tensor-parallel-size 2 --trust-remote-code --enforce-eager \
  --gpu-memory-utilization 0.92 --max-model-len 4096 --max-num-seqs 8 \
  --port 8123 > /results/serve.log 2>&1 &
SERVE_PID=$!
ok=0
for i in $(seq 1 420); do
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY (see /results/serve.log)"; break; fi
  sleep 2
done
echo "SERVE_HEALTH_OK=$ok"
src=1
if [ "$ok" = 1 ]; then
  python3 - <<'SRVEOF'
import json
import urllib.request

prompts = [
    "The capital of France is",
    "Compute 17*23 step by step:",
    "Write one sentence about the ocean:",
]
for p in prompts:
    body = json.dumps({
        "model": "/srv/models/Qwen4-35B-A3B-W4A8",
        "prompt": p,
        "temperature": 0.0,
        "max_tokens": 64,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8123/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.load(r)
    t = d["choices"][0]["text"]
    print("SERVE_PROMPT:", p)
    print("SERVE_GENERATED:", t)
    assert t.strip(), "empty serve generation"
print("SERVE_OK")
SRVEOF
  src=$?
fi
kill "$SERVE_PID" 2>/dev/null
wait "$SERVE_PID" 2>/dev/null
echo "serve stopped"
echo "SERVE_RC=$src"
exit $src
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--image", default=IMAGE)
    a = ap.parse_args()
    body = TEMPLATE.replace("{heredocs}", embed()).replace("{image}", a.image)
    sys.stdout.write(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
