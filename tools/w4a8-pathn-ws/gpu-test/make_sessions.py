#!/usr/bin/env python3
"""Render the per-stream-workspace sessions: the race proof and the served A/B.

Two kinds of session, each one pod (2 GPUs, same NUMA):

  race   -- gemmrace.py, verbatim from `vllm-degen-1ulp`
            (payload/gemmrace.py, sha256 b274bcf9...), plus wsnumeric.py on the
            fixed image: the same experiment that reproduces the race on the
            anchor must show zero differing elements after the fix.
  perf   -- the served engine: `decprobe.py --mode stats` at n = 1..16 (three
            reps each, so n=8 is 24 scored tokens) with PATH_N=1 and with
            PATH_N=0 as the in-pod reference, then aiperf F2a (c=8) twice and
            F1 (c=1) twice on the PATH_N=1 arm. Clocks locked.

Usage:
  make_sessions.py race  --image TAG [TAG@sha256:...] --file OUT.toml [--out-prefix r]
  make_sessions.py perf  --image TAG --file OUT.toml
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"
REPO = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"

# The vendored campaign payload this wave reuses unmodified. Pinned by hash so a
# local edit cannot quietly become the instrument that "proves" the fix.
GEMMRACE_SHA = "b274bcf9627f3a683a723212cc8c8648fad8f2cf4f22703315e0986738bb13b9"
DECPROBE_SHA = "b7dd719a7c7542e3c9ab74bedd000ba473a0096d7628e0c4241aad5973f01918"

SERVE = (
    "vllm serve $MODEL --tensor-parallel-size 2 --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 "
    "--max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto "
    "--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 "
    "--optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY "
    "--max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True "
    "--performance-mode interactivity"
)

AIPERF_COMMON = (
    "--model qwen4-speed --streaming --endpoint-type completions "
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 --use-server-token-count "
    "--random-seed 1234 --ui none --export-level summary"
)

RACE_SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results/probe
@PAYLOADS@
export HSA_ENABLE_IPC_MODE_LEGACY=0
echo "=== race session: image=@IMAGE@ ==="
echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; import torch; print("vllm", m.version("vllm"), "| torch", torch.__version__)'
python3 -c 'import torch; print("devices", torch.cuda.device_count(), [torch.cuda.get_device_properties(i).name for i in range(torch.cuda.device_count())])'
echo "gemmrace sha256: $(sha256sum /work/gemmrace.py | cut -d' ' -f1)"
echo "expected:        @GEMMRACE_SHA@"

echo "=== gemmrace: router [256,2048] + shared gate_up [512,2048] on two streams, @REPS@ runs ==="
# One run gives 200 concurrent draws per pair and overlap is a scheduling
# coincidence (measured: 1 in 200 for the router + shared-gate_up pair), so the
# verbatim harness is run @REPS@ times and the pairs are tabulated across runs.
rm -f /results/gemmrace-runs.jsonl
for r in $(seq 1 @REPS@); do
  echo "--- run $r"
  timeout -k 30 2400 python3 /work/gemmrace.py 2>&1 | grep '^{' | tee -a /results/gemmrace-runs.jsonl
  echo "GEMMRACE_RC_${r}=${PIPESTATUS[0]}"
done
python3 - <<'GEOF' | tee /results/gemmrace-pairs.txt
import json
rows = [json.loads(line) for line in open("/results/gemmrace-runs.jsonl") if line.strip()]
pairs = {}
for r in rows:
    key = (tuple(r["left"]), tuple(r["right"]))
    p = pairs.setdefault(key, {"runs": 0, "overlap_it": 0, "runs_corrupt": 0,
                               "max_us": 0.0, "worst_abs": 0.0,
                               "worst_diff": 0})
    p["runs"] += 1
    p["overlap_it"] += r["overlap_iterations"]
    p["max_us"] = max(p["max_us"], r["overlap_ms_max"] * 1e3)
    worst = max(r["worst_left"]["max_abs"], r["worst_right"]["max_abs"])
    diff = max(r["worst_left"]["different"], r["worst_right"]["different"])
    if r["overlap_iterations"] and worst > 0.01 and r["mode"] == "concurrent":
        p["runs_corrupt"] += 1
    p["worst_abs"] = max(p["worst_abs"], worst)
    p["worst_diff"] = max(p["worst_diff"], diff)
print(f"{'left':>16} {'right':>16} {'runs':>5} {'overlap_it':>11} "
      f"{'runs_corrupt':>13} {'max_us':>8} {'worst_abs':>10} {'worst_diff':>10}")
for (l, rr), p in pairs.items():
    print(f"{str(l):>16} {str(rr):>16} {p['runs']:>5} {p['overlap_it']:>11} "
          f"{p['runs_corrupt']:>13} {p['max_us']:>8.1f} {p['worst_abs']:>10.4f} "
          f"{p['worst_diff']:>10}")
GEOF
echo "PAIRS_TABLE_DONE"
@EXTRA@
echo "=== race session end ==="
'''

NUMERIC_SCRIPT = r'''
echo "=== wsnumeric: 11 families x n=1/4/8 vs fall-through, concurrent vs serialized ==="
timeout -k 30 2400 python3 /work/wsnumeric.py 2>&1 | tee /results/wsnumeric.log
echo "WSNUMERIC_RC=${PIPESTATUS[0]}"
'''

PERF_SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results/probe
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
PORT=8123
echo "=== served A/B: image=@IMAGE@ session=@SESSION@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }
cat > /work/decprobe.py <<'DEOF'
@DECPROBE@
DEOF
cat > /work/extract.py <<'XEOF'
@EXTRACT@
XEOF
echo "instrument shas: decprobe $(sha256sum /work/decprobe.py | cut -d' ' -f1) (expected @DECPROBE_SHA@)" \
     "extract $(sha256sum /work/extract.py | cut -d' ' -f1)"

echo "=== identity ==="
python3 -c 'import importlib.metadata as m; import torch; print("vllm", m.version("vllm"), "| torch", torch.__version__)'
python3 -c 'import torch; [print("dev",i,torch.cuda.get_device_properties(i).name) for i in range(torch.cuda.device_count())]'
echo "=== aiperf (pinned, the campaign's version) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version || echo "AIPERF_UNAVAILABLE"

(
  for i in $(seq 1 1400); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
export PYTHONDONTWRITEBYTECODE=1

vram_released() {
  rocm-smi --showmeminfo vram 2>/dev/null | python3 -c '
import re, sys
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \(B\): (\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

# No `set -o monitor`: under it the background job is a process-group leader,
# `setsid` forks to detach and the parent exits at once, so $! names a process
# that is already gone ("SERVE_PID_DEAD_IMMEDIATELY", measured). Without it the
# jobs stay in the shell's group, setsid execs in place, and $! is the engine.
stop_serve() {
  kill -TERM -"$SERVE_PID" 2>/dev/null
  for i in $(seq 1 180); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL -"$SERVE_PID" 2>/dev/null
  wait "$SERVE_PID" 2>/dev/null
  for i in $(seq 1 120); do
    if vram_released; then echo "VRAM_RELEASED_AFTER=${i}0s"; return 0; fi
    sleep 10
  done
  echo "FATAL: VRAM not released after 20 min"
  return 1
}

wait_health() {
  local ok=0
  for i in $(seq 1 900); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
    sleep 2
  done
  echo "SERVE_HEALTH_OK=$ok"
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -60 "$LOG"; return 1; }
  grep -nE "dense GEMM path N ACTIVE|split-K need|GPU KV cache size|Maximum concurrency" "$LOG" | cut -c1-200 || true
  for p in $(pgrep -f 'VLLM::Worker_TP'); do
    echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
      | grep -E '^(VLLM_ROCM_DENSE_GEMM_PATH_N|VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION|VLLM_DISABLE_SHARED_EXPERTS_STREAM)=' \
      | tr '\n' ' ')"
    break
  done
  return 0
}

start_serve() {  # start_serve <tag>
  local tag="$1"
  LOG="/results/serve-$tag.log"
  echo "=== vllm serve tag=$tag PATH_N=${VLLM_ROCM_DENSE_GEMM_PATH_N:-unset} shared_stream=${VLLM_DISABLE_SHARED_EXPERTS_STREAM:+off} ==="
  setsid @SERVE@ > "$LOG" 2>&1 &
  SERVE_PID=$!
  sleep 3
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "SERVE_PID_DEAD_IMMEDIATELY tag=$tag"; tail -40 "$LOG" 2>/dev/null; return 1
  fi
  wait_health || return 1
}

f2a() {  # f2a <tag> <pass>
  local tag="$1" pass="$2"
  echo "=== F2a c=8 pass $pass arm=$tag ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile @COMMON@ \
    --concurrency 8 --request-count 32 --isl 1024 --osl 256 --warmup-request-count 8 \
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \
    --output-artifact-dir "/results/$tag-f2a-c8-p$pass" > "/results/$tag-f2a-c8-p$pass.log" 2>&1
  echo "F2a_${tag}_p${pass}_RC=$?"
  python3 /work/extract.py "/results/$tag-f2a-c8-p$pass" "$tag-f2a-c8-p$pass"
}

f1() {  # f1 <tag> <pass>
  local tag="$1" pass="$2"
  echo "=== F1 c=1 pass $pass arm=$tag ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile @COMMON@ \
    --concurrency 1 --request-count 4 --isl 1024 --osl 256 --warmup-request-count 2 \
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \
    --output-artifact-dir "/results/$tag-f1-c1-p$pass" > "/results/$tag-f1-c1-p$pass.log" 2>&1
  echo "F1_${tag}_p${pass}_RC=$?"
  python3 /work/extract.py "/results/$tag-f1-c1-p$pass" "$tag-f1-c1-p$pass"
}

battery() {  # battery <tag>
  local tag="$1"
  echo "=== decprobe --mode stats ($tag): n = 1..16, 3 reps ==="
  timeout -k 30 1200 python3 /work/decprobe.py --mode stats --tag "$tag" \
    --ns 1,2,4,5,6,7,8,12,16 --reps 3 --max-tokens 16 --out /results/probe 2>&1 | tee "/results/stats-$tag.log"
  echo "STATS_${tag}_RC=${PIPESTATUS[0]}"
  echo "=== decprobe --mode text ($tag): n = 1 and 8, 64 tokens ==="
  timeout -k 30 1200 python3 /work/decprobe.py --mode text --tag "$tag" \
    --ns 1,8 --max-tokens 64 --out /results/probe 2>&1 | tee "/results/text-$tag.log"
  echo "TEXT_${tag}_RC=${PIPESTATUS[0]}"
}

echo "=== ARM pn1 (PATH_N=1, shared expert stream ACTIVE) ==="
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
unset VLLM_DISABLE_SHARED_EXPERTS_STREAM
if start_serve pn1; then
  # aiperf FIRST, on the engine's own steady state: the probe battery leaves a
  # long-lived workload on the server (measured: c=8 ITL 19.5 ms when the battery
  # ran first, against 18.2 ms on the campaign's protocol), so the throughput
  # number is taken before it and the battery afterwards.
  f2a pn1 1
  f2a pn1 2
  f1 pn1 1
  f1 pn1 2
  battery pn1
  stop_serve
else
  echo "FATAL: arm pn1 failed to serve"
fi

echo "=== ARM pn0 (PATH_N=0, the shipped fall-through: the in-pod reference) ==="
export VLLM_ROCM_DENSE_GEMM_PATH_N=0
if start_serve pn0; then
  # The same throughput protocol as pn1, in the same pod: that is what makes the
  # path-N gain comparable at all, since the absolute c=8 number moves with what
  # else the node is doing.
  f2a pn0 1
  f2a pn0 2
  battery pn0
  stop_serve
else
  echo "FATAL: arm pn0 failed to serve"
fi

kill "$SAMPLER" 2>/dev/null
echo "=== SUMMARY ==="
for t in pn1 pn0; do
  for p in 1 2; do
    echo "--- $t f2a c=8 pass $p ---"
    grep -E "out_tok/s|tok/s/user|ITL_ms" "/results/f1-$t-f2a-c8-p$p.json" 2>/dev/null | head -4 || echo "   (no export)"
  done
  for p in 1 2; do
    echo "--- $t f1 c=1 pass $p ---"
    grep -E "out_tok/s|tok/s/user|ITL_ms" "/results/f1-$t-f1-c1-p$p.json" 2>/dev/null | head -4 || echo "   (no export)"
  done
done
echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== served session end tag=@SESSION@ ==="
exit 0
'''

TEMPLATE = """\
owner = "aviallon"
gpus = 2
lock_clocks = @LOCK@
image = "@IMAGE@"
active_deadline_seconds = @DEADLINE@
results = true
cpu = "14"
memory = "94Gi"
shm_size = "16Gi"
ttl_seconds_after_finished = 86400

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0" }

script = '''
@SCRIPT@
'''"""


def sha_of(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("race", "perf"))
    ap.add_argument("--image", required=True, help="TAG, TAG@sha256:..., or a full ref")
    ap.add_argument("--file", required=True)
    ap.add_argument("--session", default=None)
    ap.add_argument("--reps", type=int, default=1,
                    help="race: how many times the verbatim gemmrace runs")
    ap.add_argument("--identity", action="store_true",
                    help="race only: also run wsnumeric.py (the fix's own proof)")
    a = ap.parse_args()

    gemmrace = PAYLOAD / "gemmrace.py"
    decprobe = PAYLOAD / "decprobe.py"
    assert sha_of(gemmrace) == GEMMRACE_SHA, "gemmrace.py is not the ambiguous payload"
    assert sha_of(decprobe) == DECPROBE_SHA, "decprobe.py is not the ambiguous payload"

    image = a.image if "/" in a.image else f"{REPO}:{a.image}"
    session = a.session or pathlib.Path(a.file).stem

    if a.kind == "race":
        body = RACE_SCRIPT
        if a.identity:
            body = body.replace("@EXTRA@", NUMERIC_SCRIPT)
        else:
            body = body.replace("@EXTRA@", "")
        body = (
            body.replace("@IMAGE@", image)
            .replace("@GEMMRACE_SHA@", GEMMRACE_SHA)
            .replace("@REPS@", str(a.reps))
        )
        extra_heredocs = (
            "cat > /work/gemmrace.py <<'GEOF'\n"
            + gemmrace.read_text().strip("\n")
            + "\nGEOF\n"
        )
        if a.identity:
            extra_heredocs += (
                "cat > /work/wsnumeric.py <<'WEOF'\n"
                + (PAYLOAD / "wsnumeric.py").read_text().strip("\n")
                + "\nWEOF\n"
            )
        body = body.replace("@PAYLOADS@", extra_heredocs)
        lock, deadline = "false", 3600
    else:
        body = (
            PERF_SCRIPT.replace("@IMAGE@", image)
            .replace("@SESSION@", session)
            .replace("@SERVE@", SERVE)
            .replace("@COMMON@", AIPERF_COMMON)
            .replace("@DECPROBE@", decprobe.read_text().strip("\n"))
            .replace("@DECPROBE_SHA@", DECPROBE_SHA)
            .replace("@EXTRACT@", (PAYLOAD / "extract.py").read_text().strip("\n"))
        )
        lock, deadline = "true", 7200

    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = (
        TEMPLATE.replace("@LOCK@", lock)
        .replace("@DEADLINE@", str(deadline))
        .replace("@IMAGE@", image)
        .replace("@SCRIPT@", body.strip("\n"))
    )
    pathlib.Path(a.file).write_text(out)
    print(f"wrote {a.file} ({len(out)} bytes, image {image})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
