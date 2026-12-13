#!/usr/bin/env python3
"""Render the ITEM 2 A/B: AR + HC combine + norm fused, one env var apart.

The arms differ by exactly one variable:
  VLLM_HC_AR_FUSION=0  the two-launch chain (AR in the projection, then the
                       combine+norm kernel) -- the control
  VLLM_HC_AR_FUSION=1  one Triton kernel doing both (the change, the default)

Per arm, back to back in the same pod:
  * aiperf F2a (c=8) twice -- the number -- then F1 (c=1) twice, for the
    non-regression;
  * the campaign's degeneracy battery, ns = 1,4,8,16 x 2 reps;
  * a decprobe SWEEP (n = 1,2,4,8, the top-5 logprob stream of every request),
    which is the cross-arm numeric evidence: both arms answer the same prompts
    with the same seed, so a stream that diverges names the step where the
    fusion stopped being numerically the chain.

Then two further serves carry `rocprofv3 --kernel-trace` and only a short decode
load: their job is the CENSUS -- the fused kernel on the wire and
`_hc_combine_norm_kernel`/`cross_device_reduce_1stage` halved in the fused arm,
the reverse in the control arm, which is what makes the pair a census and not a
one-sided claim.

Usage: make_session_hcar.py --image TAG --out SPEC.toml [--numa 1]
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PAYLOADS = HERE / "payload"

AIPERF_COMMON = (
    "--model qwen4-speed --streaming --endpoint-type completions "
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 --use-server-token-count "
    "--random-seed 1234 --ui none --export-level summary"
)

SCRIPT = r'''
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
# The production deployment's own switches: both arms carry them.
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
# The row gate and the MoE output alias are ON in both arms: this A/B is about
# the AR seam, so everything else stays at the shipped default.
export VLLM_ROWGATE_FUSION=1
export VLLM_MOE_OUTPUT_ALIAS=1
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
RPROF="$(command -v rocprofv3 || true)"
PORT=8123
mkdir -p /work /results/probe
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
python3 -c 'import torch; print("torch", torch.__version__, "devices", torch.cuda.device_count())'
echo "image: @IMAGE@"
echo "rocprofv3: ${RPROF:-ABSENT}"
echo "hc_ar kernel in the package: $(grep -c '_hc_combine_norm_ar_kernel' \
  /usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/ops/hc_ar.py)"

cat > /work/client.py <<'CLIENT'
@CLIENT@
CLIENT
cat > /work/extract.py <<'EXTRACT'
@EXTRACT@
EXTRACT
cat > /work/decprobe.py <<'DECPROBE'
@DECPROBE@
DECPROBE
cat > /work/hc_ar_num.py <<'HNUM'
@HNUM@
HNUM

echo "=== numerics gate: the fused kernel's epilogue vs the kernel it replaces ==="
timeout -k 30 900 python3 /work/hc_ar_num.py 2>&1 | tee /results/hc-ar-numerics.log
NUMERICS_RC=$?
echo "NUMERICS_RC=$NUMERICS_RC"
# Fail fast: 50 minutes of A/B on a kernel that is not the chain is 50 minutes
# wasted, and the bound is only as good as the gate that measured it.
[ "$NUMERICS_RC" = 0 ] || { echo "FATAL: the numerics gate failed; refusing to measure"; exit 1; }

echo "=== aiperf (pinned, the campaign's version) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version || echo "AIPERF_UNAVAILABLE"

echo "=== clocks at session start ==="
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4

(
  for i in $(seq 1 2000); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!
echo "SAMPLER_PID=$SAMPLER"

vram_released() {
  rocm-smi --showmeminfo vram 2>/dev/null | python3 -c '
import re, sys
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \(B\): (\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

set -m

alive() {  # a zombie that nobody reaps still satisfies `kill -0`
  local s
  s="$(ps -o stat= -p "$1" 2>/dev/null)"
  s="${s// /}"
  [ -n "$s" ] && [ "${s#Z}" = "$s" ]
}

kill_serves() {  # by the INTERPRETER path, never a bare "vllm serve": the
  # session script's own argv contains that string, so a loose pattern would
  # take this shell with it.
  local p
  for p in $(pgrep -f -- 'python3 /usr/local/bin/vllm serve' 2>/dev/null); do
    [ "$p" = "$$" ] && continue
    [ "$p" = "$BASHPID" ] && continue
    kill -KILL "$p" 2>/dev/null
  done
}

stop_profiler() {
  # rocprofv3's parent survives SIGTERM to its process group: measured twice
  # (c8harv-ab-1 at 01:18, c8harv-ab-2 at 01:59) the profiler was still alive
  # holding its ~270 MB-per-rank trace buffer, and the NEXT serve then OOMKilled
  # the container while loading weights. Kill it by full-path pid and PROVE it
  # is gone before another serve starts. (By pid, not `pkill -f`: the whole
  # session script is in this shell's argv, so a pattern match can take the
  # shell with it.)
  local p alive
  for i in $(seq 1 30); do
    alive=""
    for p in $(pgrep -f -- "$RPROF" 2>/dev/null); do
      [ "$p" = "$$" ] && continue
      alive="$alive $p"
    done
    if [ -z "$alive" ]; then echo "PROFILER_GONE_AFTER=${i}0s"; return 0; fi
    for p in $alive; do kill -KILL "$p" 2>/dev/null; done
    sleep 2
  done
  echo "FATAL: rocprofv3 still alive after 60 s"
  return 1
}

stop_serve() {
  local p
  kill -TERM -"$SERVE_PID" 2>/dev/null
  for i in $(seq 1 150); do alive "$SERVE_PID" || break; sleep 1; done
  kill -KILL -"$SERVE_PID" 2>/dev/null
  # Measured 2026-12-13 (session census-1): under rocprofv3 the profiler is what
  # dies on SIGTERM -- the profiled `vllm serve` survives it, gets reparented to
  # the container's pid 1, and `kill -0` on it then succeeds FOREVER because pid 1
  # (a bash, not a reaper) never collects it. The serve-kill loop spun for its
  # whole 300 s and the arm would have failed on "VRAM not released". Kill the
  # survivors by name as well, and wait on `stat`, not on `kill -0`.
  kill_serves
  for i in $(seq 1 30); do
    [ -z "$(pgrep -f -- 'python3 /usr/local/bin/vllm serve' 2>/dev/null)" ] && break
    sleep 1
  done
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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -80 "$LOG"; return 1; }
  grep -nE "GPU KV cache size|Maximum concurrency|Performance mode set to" "$LOG" | cut -c1-200
  echo "--- serve.log lines: $(wc -l < "$LOG") ---"
}

start_serve() {  # start_serve <tag> <profile: 0|1>
  local tag="$1" prof="$2"
  LOG="/results/serve-$tag.log"
  local BASE=(vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code
    --served-model-name qwen4-speed --port $PORT
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching
    --seed 42 --generation-config=auto
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096
    --optimization-level 3
    -cc.cudagraph_mode=FULL_DECODE_ONLY
    --max-cudagraph-capture-size 256
    -cc.pass_config.fuse_norm_quant=True
    --performance-mode interactivity)
  echo "=== vllm serve tag=$tag profile=$prof hc_ar_fusion=${VLLM_HC_AR_FUSION-unset} ==="
  if [ "$prof" = 1 ]; then
    mkdir -p "/results/trace-$tag"
    # --log-level fatal is not optional: at the default level rocprofv3 writes a
    # line per dispatch, the serve log reached 10.8 GB and the session container
    # was OOMKilled mid-arm (measured 2026-12-13 01:18).
    "$RPROF" --kernel-trace -f csv -d "/results/trace-$tag" --log-level fatal -- \
      "${BASE[@]}" > "$LOG" 2>&1 &
  else
    "${BASE[@]}" > "$LOG" 2>&1 &
  fi
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  sleep 3
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "SERVE_PID_DEAD_IMMEDIATELY tag=$tag"; tail -40 "$LOG"; return 1
  fi
  wait_health || return 1
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$tag-loaded.txt" 2>&1
  # The branch proof: the fused op's own one-shot line must appear in exactly
  # the arm that claims it, and the fallback lines must NOT.
  echo "--- hc_ar lines in $tag:"; grep -E "hc_combine_norm_ar|fallback_hc_ar" "$LOG" | head -5
  for p in $(pgrep -f 'VLLM::Worker_TP' 2>/dev/null | head -1); do
    echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
      | grep -E '^(VLLM_HC_AR_FUSION|VLLM_ROWGATE_FUSION|VLLM_MOE_OUTPUT_ALIAS)=' \
      | tr '\n' ' ')"
  done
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

degeneracy() {  # degeneracy <tag>
  local tag="$1"
  echo "=== degeneracy battery arm=$tag (n=1,4,8,16, reps 2) ==="
  timeout -k 30 2400 python3 /work/decprobe.py --mode stats --tag "$tag" \
    --ns 1,4,8,16 --reps 2 --max-tokens 12 --out /results/probe
  echo "DEGEN_${tag}_RC=$?"
}

sweep() {  # sweep <tag>
  local tag="$1"
  echo "=== logprob sweep arm=$tag (n=1,2,4,8, top-5) ==="
  timeout -k 30 2400 python3 /work/decprobe.py --mode sweep --tag "$tag" \
    --ns 1,2,4,8 --max-tokens 32 --topk 5 --out /results/probe \
    --base-url http://127.0.0.1:8123/v1/completions --model qwen4-speed
  echo "SWEEP_${tag}_RC=$?"
}

census() {  # census <tag>
  local tag="$1"
  : > "/results/census-$tag.txt"
  for f in $(find "/results/trace-$tag" -name '*_kernel_trace.csv'); do
    echo "-- trace $f ($(wc -l < "$f") rows)"
    python3 - "$f" >> "/results/census-$tag.txt" 2>&1 <<'PYEOF'
import collections, csv, sys
tot, cnt = collections.Counter(), collections.Counter()
for r in csv.DictReader(open(sys.argv[1], newline="")):
    try:
        d = int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    except (KeyError, TypeError, ValueError):
        continue
    tot[r["Kernel_Name"]] += d
    cnt[r["Kernel_Name"]] += 1
print(f"   {'n':>7} {'us_total':>11}  kernel")
for k, v in tot.most_common(24):
    print(f"   {cnt[k]:7d} {v/1e3:11.1f}  {k[:80]}")
print("   --- the gate's kernels, by name:")
for k in sorted(tot):
    if any(s in k for s in ("hc_combine_norm", "cross_device_reduce", "rowgate")):
        print(f"   {cnt[k]:7d} {tot[k]/1e3:11.1f}  {k[:80]}")
PYEOF
  done
}

read_arm() {  # read_arm <fusion 0|1|default> <tag> <profile>
  local val="$1" tag="$2" prof="$3"
  # "default" UNSETS the variable, so this arm runs the IMAGE's default rather
  # than an explicit 1. That is the arm the operator asked for: it answers "does
  # the shipped default regress?", and an exported 1 would not.
  if [ "$val" = "default" ]; then unset VLLM_HC_AR_FUSION
  else export VLLM_HC_AR_FUSION="$val"; fi
  start_serve "$tag" "$prof" || return 1
  if [ "$prof" = 1 ]; then
    echo "=== the traced decode load ($tag) ==="
    timeout -k 30 1200 python3 /work/client.py --mode load --n 16 --max-tokens 32 --tag "$tag" \
      2>&1 | tee "/results/load-$tag.log"
    echo "LOAD_${tag}_RC=$?"
    echo "SERVE_LOG_BYTES=$(stat -c %s "$LOG" 2>/dev/null)" && df -h /results | tail -1
    kill -TERM -- "-$SERVE_PID" 2>/dev/null
    for i in $(seq 1 90); do alive "$SERVE_PID" || break; sleep 1; done
    # The engine's workers do NOT die on SIGTERM: measured 2026-12-13, both
    # `VLLM::Worker_TP*` were still at 129% CPU and holding ~40 GiB of VRAM 300 s
    # after the TERM, and the VRAM guard then failed the arm. The process GROUP
    # is the handle that reaches them, and $SERVE_PID IS that group id ($! of a
    # `set -m` background job). Prove the group is empty, not just the leader.
    kill -KILL -- "-$SERVE_PID" 2>/dev/null
    for i in $(seq 1 30); do
      [ -z "$(ps -eo pgid= | awk -v g="$SERVE_PID" '$1==g')" ] && break
      sleep 1
    done
    echo "GROUP_GONE_AFTER=${i}s"
    kill_serves
    sleep 4
    wait "$SERVE_PID" 2>/dev/null
    stop_profiler || return 1
    census "$tag"
    local rel=0
    for i in $(seq 1 60); do
      if vram_released; then echo "VRAM_RELEASED_AFTER=${i}0s"; rel=1; break; fi
      sleep 10
    done
    [ "$rel" = 1 ] || { echo "FATAL: VRAM not released after 10 min; a serve after this would OOM"; return 1; }
  elif [ "${QUICK_ONLY:-0}" = "1" ]; then
    # Iteration instrument, not evidence: c=1 is the tight form (its within-arm
    # scatter is ~0.01 ms, so a per-site cost shows), and a two-serve session is
    # 12 minutes instead of 50. The final claim is always made on the full form.
    echo "=== QUICK: c=1 only, arm=$tag ==="
    f1 "$tag" 1
    f1 "$tag" 2
    stop_serve
  else
    f2a "$tag" 1
    f2a "$tag" 2
    f1 "$tag" 1
    f1 "$tag" 2
    degeneracy "$tag"
    sweep "$tag"
    stop_serve
  fi
}

if [ "${NUMERICS_ONLY:-0}" = "1" ]; then
  kill "$SAMPLER" 2>/dev/null
  echo "=== SESSION END tag=@TAG@ (numerics-only) ==="
  exit 0
fi

if [ "${CENSUS_ONLY:-0}" = "1" ]; then
  if [ -n "$RPROF" ]; then
    # BOTH arms, control first: a census is a two-way claim (the new kernel on
    # the wire AND the old ones gone), and the counts are only a comparison
    # against their own control.
    echo "=== CENSUS-ONLY: traced control ==="
    read_arm 0 pc0 1 || echo "ARM_FAILED=pc0"
    echo "=== CENSUS-ONLY: traced fused (image default) ==="
    read_arm default pc1 1 || echo "ARM_FAILED=pc1"
  else
    echo "no rocprofv3"
  fi
  kill "$SAMPLER" 2>/dev/null
  for t in pc0 pc1; do
    echo "--- census $t: the gate's kernels"
    grep -E 'hc_combine_norm|cross_device_reduce|rowgate' "/results/census-$t.txt" 2>/dev/null \
      || echo "   (absent)"
  done
  echo "=== SESSION END tag=@TAG@ (census-only) ==="
  exit 0
fi

# The control FIRST: a flattered treatment can fake a win, so the arm that must
# not be favoured is the one measured first. The traced serves go LAST: a
# traced serve leaves rocprofv3 holding ~270 MB a rank, and the serve that
# follows one was OOMKilled twice (measured 2026-12-13 01:18 and 01:59).
echo "=== ARM ctl: two-launch chain (hc_ar_fusion 0) ==="
read_arm 0 ctl 0 || echo "ARM_FAILED=ctl"
echo "=== ARM fus: fused (image default, var UNSET) ==="
read_arm default fus 0 || echo "ARM_FAILED=fus"

if [ -n "$RPROF" ]; then
  echo "=== TRACED ARM control ==="
  read_arm 0 pc0 1 || echo "ARM_FAILED=pc0"
  echo "=== TRACED ARM fused (image default, var UNSET) ==="
  read_arm default pc1 1 || echo "ARM_FAILED=pc1"
fi

echo "=== CROSS-ARM: the same prompts, both arms ==="
timeout -k 30 600 python3 /work/decprobe.py --mode compare --ref ctl --arms ctl fus \
  --out /results/probe --base-url http://127.0.0.1:8123/v1/completions --model qwen4-speed
echo "COMPARE_RC=$?"

kill "$SAMPLER" 2>/dev/null
echo "=== SUMMARY ==="
for t in ctl fus; do
  for p in 1 2; do
    echo "--- $t f2a c=8 pass $p ---"
    python3 /work/extract.py "/results/$t-f2a-c8-p$p" "$t-f2a-c8-p$p" 2>/dev/null | head -6
  done
  for p in 1 2; do
    echo "--- $t f1 c=1 pass $p ---"
    python3 /work/extract.py "/results/$t-f1-c1-p$p" "$t-f1-c1-p$p" 2>/dev/null | head -6
  done
done
echo "=== the census lines, side by side ==="
for t in pc0 pc1; do
  echo "--- census $t:"
  grep -E "hc_combine_norm|cross_device_reduce|rowgate" "/results/census-$t.txt" 2>/dev/null \
    || echo "   (no census output)"
done
echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== SESSION END tag=@TAG@ ==="
exit 0
'''

TEMPLATE = """\
# ITEM 2 A/B: AR + HC combine + norm fused, both arms in one pod, one image.
owner = "aviallon"
gpus = 2
lock_clocks = true
numa = @NUMA@
image = "@IMAGE@"
active_deadline_seconds = 10800
results = true
cpu = "14"
# 96Gi normally: two sessions then fit in the Kueue gpu-test 256Gi quota.
# A TRACED serve does not fit: measured 2026-12-13, the census pod was OOMKilled
# at 96Gi because the page cache of two 76 GB checkpoints plus the profiler's
# buffers live in the same cgroup, which is why the campaign's own 160Gi was
# there. --census-only therefore renders 160Gi and everything else 96Gi.
memory = "@MEMORY@"
shm_size = "16Gi"
ttl_seconds_after_finished = 86400

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0", CENSUS_ONLY = "@CENSUS@", NUMERICS_ONLY = "@NUMERICS@", QUICK_ONLY = "@QUICK@" }

script = '''
@SCRIPT@
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG or full repo:tag@digest")
    ap.add_argument("--tag", default="c8harvhcar")
    ap.add_argument("--out", required=True)
    ap.add_argument("--census-only", action="store_true")
    ap.add_argument("--numerics-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="c=1 only, both arms")
    ap.add_argument("--numa", type=int, default=None, choices=(0, 1))
    ap.add_argument("--memory", default=None, help="override, e.g. 160Gi")
    a = ap.parse_args()

    repo = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"
    image = a.image if "/" in a.image else f"{repo}:{a.image}"
    body = (
        SCRIPT.replace("@IMAGE@", image)
        .replace("@TAG@", a.tag)
        .replace("@COMMON@", AIPERF_COMMON)
        .replace("@CLIENT@", (PAYLOADS / "client.py").read_text().strip("\n"))
        .replace("@EXTRACT@", (PAYLOADS / "extract.py").read_text().strip("\n"))
        .replace("@DECPROBE@", (PAYLOADS / "decprobe.py").read_text().strip("\n"))
        .replace("@HNUM@", (PAYLOADS / "hc_ar_num.py").read_text().strip("\n"))
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = (
        TEMPLATE.replace("@IMAGE@", image)
        .replace("@SCRIPT@", body.strip("\n"))
        .replace("@CENSUS@", "1" if a.census_only else "0")
        .replace("@NUMERICS@", "1" if a.numerics_only else "0")
        .replace("@QUICK@", "1" if a.quick else "0")
        .replace("@MEMORY@", a.memory or ("160Gi" if a.census_only else "96Gi"))
        .replace("@NUMA@", str(a.numa) if a.numa is not None else "")
    )
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
