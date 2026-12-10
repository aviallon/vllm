#!/usr/bin/env python3
"""Render a gpu-test session that PROFILES one serving arm of Qwen4-35B-A3B.

Purpose: decompose a serving step. Two questions the E2E report left open
(tools/w4a8-wave12/E2E-QWEN4-W4A8.md §3):

  * where does a decode step's time actually go (MoE op / dense linear /
    attention / TP all-reduce / per-call overhead of the W4A8 op);
  * was the custom all-reduce (backend CUSTOM) really used, and what does it
    cost per step.

Method: serve the arm exactly as the E2E does (same flags, same image, TP=2),
measure wall ITL unprofiled with a streaming client, then take a BOUNDED
rocprofv3 kernel trace on the EngineCore's process tree while the same client
runs one more request. The kernel trace gives per-kernel GPU time; the client
gives the wall per token. The gap between them is the launch/scheduler part.

rocprofv3 1.3.5 in the image supports `--attach PID` with `--attach-children`
(default true) and `--attach-duration-msec`, so the trace window is bounded by
the tool itself and no SIGKILL is ever needed (SIGKILL empties the trace).

Usage:
  make_profile_session.py --arm w4a8 --image TAG --out FILE
  make_profile_session.py --arm bf16 --image TAG --out FILE
"""

from __future__ import annotations

import argparse

SERVE_COMMON = (
    "--tensor-parallel-size 2 --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 "
    "--max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto "
    "--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 "
    "--optimization-level 3 "
    "-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256 "
    "-cc.pass_config.fuse_norm_quant=True"
)

MODELS = {
    "w4a8": "/srv/models/Qwen4-35B-A3B-W4A8",
    "bf16": "/srv/models/Qwen4-35B-A3B",
}

# The client is the one measurement the profiler cannot provide: wall ITL
# unprofiled, and the token timeline that says which part of the trace window
# is decode. Streaming SSE, one token per event, timestamps kept.
CLIENT = r'''
import argparse
import json
import statistics
import threading
import time
import urllib.request

FILLER = (
    "The archive room held three thousand ledgers, each recording a year of "
    "shipping manifests, port duties, and the names of the clerks who signed "
    "them. "
)


def one(url, prompt, osl, res, idx):
    body = json.dumps(
        {
            "model": "qwen4-speed",
            "prompt": prompt,
            "temperature": 0.0,
            "max_tokens": osl,
            "ignore_eos": True,
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(
        url + "v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except json.JSONDecodeError:
                continue
            if j.get("usage"):
                usage = j["usage"]
            ch = j.get("choices") or [{}]
            if ch[0].get("text"):
                ts.append(time.perf_counter())
    res[idx] = {"t0": t0, "ts": ts, "usage": usage}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8123/")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--osl", type=int, default=128)
    ap.add_argument("--isl-filler", type=int, default=26)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    prompt = FILLER * a.isl_filler
    res = [None] * a.conc
    ths = [
        threading.Thread(target=one, args=(a.url, prompt, a.osl, res, i))
        for i in range(a.conc)
    ]
    t_start = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    t_end = time.perf_counter()

    itls, ttfts, ntoks, first, last = [], [], [], None, None
    for r in res:
        if not r or not r["ts"]:
            continue
        ttfts.append(r["ts"][0] - r["t0"])
        ntoks.append(len(r["ts"]))
        for x, y in zip(r["ts"], r["ts"][1:]):
            itls.append((y - x) * 1e3)
        first = r["t0"] if first is None else min(first, r["t0"])
        last = r["ts"][-1] if last is None else max(last, r["ts"][-1])
    out = {
        "conc": a.conc,
        "osl": a.osl,
        "wall_s": t_end - t_start,
        "decode_span_s": (last - first) if first else 0.0,
        "n_tokens": sum(ntoks),
        "ttft_ms": {
            "p50": statistics.median(ttfts) * 1e3 if ttfts else None,
            "min": min(ttfts) * 1e3 if ttfts else None,
        },
        "itl_ms": {
            "n": len(itls),
            "mean": statistics.fmean(itls) if itls else None,
            "p50": statistics.median(itls) if itls else None,
            "p99": (
                sorted(itls)[max(0, int(0.99 * len(itls)) - 1)] if itls else None
            ),
            "min": min(itls) if itls else None,
        },
        "prompt_tokens": [r["usage"].get("prompt_tokens") for r in res if r],
        "req_t0_rel": [round(r["t0"] - t_start, 4) for r in res if r],
        "req_end_rel": [round(r["ts"][-1] - t_start, 4) for r in res if r and r["ts"]],
    }
    print(json.dumps(out, indent=2))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)


main()
'''

SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results
MODEL="@MODEL@"
ARM="@ARM@"
echo "=== arm=$ARM model=$MODEL image=@IMAGE@ tag=@TAG@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }

cat > /work/client.py <<'CLIENTEOF'
@CLIENT@
CLIENTEOF

echo "=== identity ==="
python3 - <<'IDEOF'
import importlib.metadata as m

import torch
import vllm

print("vllm", vllm.__version__)
try:
    print("torch", torch.__version__)
except Exception:
    pass
print("device_count", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(" gpu", i, p.name, getattr(p, "gcnArchName", "?"))
try:
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        w4a8_weight_layout,
    )

    print("W4A8_LAYOUT:", w4a8_weight_layout())
except Exception as e:  # bf16 arm has no seam
    print("W4A8_LAYOUT: n/a", type(e).__name__)
print("rocm-smi:", __import__("subprocess").run(
    ["rocm-smi", "--showproductname"], capture_output=True, text=True).stdout[:400])
IDEOF

echo "=== GPU clocks BEFORE (lock_clocks=false) ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
tail -20 /results/clocks-before.txt

(
  for i in $(seq 1 600); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
export PYTHONDONTWRITEBYTECODE=1
unset VLLM_LOGGING_LEVEL

echo "=== vllm serve @MODE@ ==="
echo "SERVE_ARGS @SERVE@ --performance-mode interactivity"
vllm serve "$MODEL" @SERVE@ --performance-mode interactivity > /results/serve.log 2>&1 &
SERVE_PID=$!
ok=0
for i in $(seq 1 900); do
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
  sleep 2
done
echo "SERVE_HEALTH_OK=$ok"
if [ "$ok" != 1 ]; then tail -60 /results/serve.log; exit 1; fi

grep -nE "Initializing a V1 LLM engine|GPU KV cache size|Maximum concurrency" /results/serve.log | cut -c1-400
grep -nE "all-reduce backends|custom allreduce|CustomAllreduce|MoE backend|moe  " /results/serve.log | cut -c1-300 | head -10
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-loaded.txt 2>&1

echo "=== process tree (who holds the GPUs) ==="
ps -eo pid,ppid,rss,etime,cmd --sort=pid | grep -E 'vllm|EngineCore|resource_tracker|multiprocessing' | grep -v grep | cut -c1-220
rocm-smi --showpids 2>&1 | head -20 || true
EC=$(pgrep -f 'VLLM::EngineCore' | head -1)
echo "ENGINE_CORE_PID=$EC"
pgrep -P "$EC" | tr '\n' ' ' | sed 's/^/ENGINE_CORE_CHILDREN=/'
echo

echo "=== warmup: one short completion (fills cudagraphs, not measured) ==="
python3 /work/client.py --conc 1 --osl 48 --isl-filler 26 --out /results/client-warmup.json

echo "=== UNPROFILED ITL, c=1 (wall reference for the trace) ==="
python3 /work/client.py --conc 1 --osl 256 --isl-filler 26 --out /results/client-c1.json

echo "=== UNPROFILED ITL, c=8 ==="
python3 /work/client.py --conc 8 --osl 256 --isl-filler 26 --out /results/client-c8.json

echo "=== UNPROFILED ITL, c=32 ==="
python3 /work/client.py --conc 32 --osl 128 --isl-filler 26 --out /results/client-c32.json

# ---------------------------------------------------------------- profiling
# rocprofv3 --attach on EACH GPU worker (children of EngineCore). The window is
# bounded INSIDE the tool by --attach-duration-msec; killing the profiler with
# SIGKILL would write an empty trace, so nothing here ever SIGKILLs it.
WPIDS=$(pgrep -P "$EC" | tr '\n' ' ')
echo "WORKER_PIDS=$WPIDS"
profile_window() {
  tag="$1"; dur="$2"; conc="$3"; osl="$4"; delay="$5"
  rm -rf "/results/trace-$tag"; mkdir -p "/results/trace-$tag"
  rpids=""
  i=0
  for w in $WPIDS; do
    mkdir -p "/results/trace-$tag/r$i"
    echo "--- attach: tag=$tag rank=$i pid=$w dur=${dur}ms conc=$conc osl=$osl delay=${delay}s"
    rocprofv3 --attach "$w" --attach-children=false --kernel-trace \
        --memory-copy-trace -f csv -d "/results/trace-$tag/r$i" \
        --output-file "$tag-r$i" --attach-duration-msec "$dur" \
        --attach-sync-output --log-level warning \
        > "/results/trace-$tag/r$i/attach.log" 2>&1 &
    rpids="$rpids $!"
    i=$((i+1))
  done
  sleep "$delay"
  python3 /work/client.py --conc "$conc" --osl "$osl" --isl-filler 26 \
      --out "/results/client-trace-$tag.json"
  for p in $rpids; do
    wait "$p"; echo "TRACE_RC_$tag=$?"
    if kill -0 "$p" 2>/dev/null; then
      echo "PROFILER_STILL_RUNNING_$tag pid=$p (SIGTERM to finalize)"
      kill -TERM "$p" 2>/dev/null
      wait "$p" 2>/dev/null
    fi
  done
  find "/results/trace-$tag" -type f | head -20
  du -sh "/results/trace-$tag"
}

# c=1: 200 tokens at ~12 ms ITL = 2.4 s of decode; window 10 s from the attach,
# client starts at 3 s so the attach setup and the prefill are inside it.
profile_window c1 10000 1 200 3
# c=8: 8 x 128 tokens at ~24 ms ITL = 3.1 s.
profile_window c8 10000 8 128 3

echo "=== GPU clocks AFTER ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
kill "$SAMPLER" 2>/dev/null

echo "=== per-kernel rollup (top 60 by total GPU time, per rank file) ==="
python3 - <<'SUM'
import csv
import collections
import glob
import os

for d in sorted(glob.glob("/results/trace-*")):
    for f in sorted(glob.glob(os.path.join(d, "*kernel_trace*.csv"))):
        tot = collections.Counter()
        cnt = collections.Counter()
        n = 0
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            for row in rd:
                name = row.get("Kernel_Name") or row.get("KernelName") or "?"
                try:
                    dur = float(row.get("End_Timestamp", 0)) - float(
                        row.get("Start_Timestamp", 0)
                    )
                except ValueError:
                    continue
                tot[name] += dur
                cnt[name] += 1
                n += 1
        print(f"--- {f}: {n} dispatches")
        for name, t in tot.most_common(60):
            print(f"  {t/1e3:12.3f} ms  n={cnt[name]:7d}  {name[:110]}")
SUM

kill "$SERVE_PID" 2>/dev/null
wait "$SERVE_PID" 2>/dev/null
echo "=== files ==="
ls -la /results
echo "=== ARM $ARM DONE ==="
exit 0
'''

TEMPLATE = """\
# Qwen4-35B-A3B serving decomposition, arm = @ARM@, image @IMAGE@.
# One launch of `vllm serve` (E2E flags, TP=2), unprofiled ITL at c=1/8/32, then
# two BOUNDED rocprofv3 --attach kernel traces (c=1 and c=8) on the EngineCore
# process tree. Nothing is optimised here: this session only measures.
owner = "aviallon"
gpus = 2
lock_clocks = false
image = "@IMAGE@"
active_deadline_seconds = @DEADLINE@
results = true
cpu = "22"
memory = "94Gi"
shm_size = "16Gi"

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0" }

script = '''
@SCRIPT@
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(MODELS))
    ap.add_argument("--image", required=True, help="TAG (repo prefix is added)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--deadline", default="7200")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    repo = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"
    image = a.image if "/" in a.image else f"{repo}:{a.image}"
    tag = a.tag or f"prof-{a.arm}"
    body = (
        SCRIPT.replace("@MODEL@", MODELS[a.arm])
        .replace("@ARM@", a.arm)
        .replace("@TAG@", tag)
        .replace("@IMAGE@", image)
        .replace("@SERVE@", SERVE_COMMON)
        .replace("@CLIENT@", CLIENT.strip("\n"))
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = (
        TEMPLATE.replace("@ARM@", a.arm)
        .replace("@IMAGE@", image)
        .replace("@DEADLINE@", str(a.deadline))
        .replace("@SCRIPT@", body)
    )
    with open(a.out, "w") as f:
        f.write(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
