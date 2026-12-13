#!/usr/bin/env python3
"""Render the KV-offload A/B session: one pod, one image, two arms.

The arms differ by exactly one thing — whether the host KV tier is configured:

  ctl   the production flag set, unchanged (the anchor)
  off   the same flags plus `--kv-offloading-size 8` (8 GiB of host DRAM)

Both arms use the PRODUCTION image (`justai149`): the mechanism is stock code at
that commit, so no new image is built for this measurement. Both arms carry the
production kernel switches and the production engine flags verbatim (TP=2,
FULL_DECODE_ONLY graphs, prefix caching, async scheduling, max-num-seqs 128,
max-num-batched-tokens 4096, gpu-memory-utilization 0.95).

Per arm, back to back in the same pod:
  * a coherence battery (an offload that loads a wrong block returns wrong
    tokens, so every arm is scored on checkable answers),
  * the cap evidence: the engine's own `cpu_kv_cache_size_bytes` and the
    measured host RSS, sampled through every load cell,
  * F2a  c=8,  isl 1024, osl 256, shared prefix 256 — the campaign's number,
  * F64  c=64, same shape — where a host tier would be paid for most,
  * LONG c=32, isl 8192, osl 512, shared prefix 4096, 400 requests — long
    context and prefix-cache churn, i.e. the one workload an offload can
    possibly help.
Two passes per cell.

Usage: make_session.py --image TAG@DIGEST --out SPEC.toml
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PAYLOADS = HERE / "payload"

SERVE = """  local BASE=(vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code
    --served-model-name qwen4-speed --port $PORT
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching
    --seed 42 --generation-config=auto
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096
    --optimization-level 3
    -cc.cudagraph_mode=FULL_DECODE_ONLY
    --max-cudagraph-capture-size 256
    -cc.pass_config.fuse_norm_quant=True)
  if [ "$#" -gt 0 ]; then BASE+=("$@"); fi"""

SCRIPT = (
    r'''
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
# The production deployment's own switches: both arms carry them.
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
# The rest of the production pod's env: allocator behaviour matters to the
# memory numbers, and the two timeouts are what lets a 77 GiB load finish.
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
PORT=8123
CAP_BYTES=$((8 * 1024 * 1024 * 1024))
mkdir -p /work /results
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }

cat > /work/extract.py <<'EXTRACT'
@EXTRACT@
EXTRACT
cat > /work/rss.py <<'RSS'
@RSS@
RSS
cat > /work/coherence.py <<'COH'
@COH@
COH
cat > /work/kvmetrics.py <<'KVM'
@KVM@
KVM

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
python3 -c 'import torch; print("torch", torch.__version__, "devices", torch.cuda.device_count())'
echo "image: @IMAGE@"

echo "=== does the image carry the mechanism? (source, not docs) ==="
python3 - <<'PY'
import importlib.util as u
for mod in (
    "vllm.v1.kv_offload.cpu.spec",
    "vllm.v1.kv_offload.cpu.platforms.rocm",
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector",
):
    print(f"  {mod}: {'PRESENT' if u.find_spec(mod) else 'ABSENT'}")
import dataclasses, vllm.config.cache as c
f = {x.name: x for x in dataclasses.fields(c.CacheConfig)}
for name in ("kv_offloading_size", "kv_offloading_backend"):
    print(f"  CacheConfig.{name}: default={f[name].default!r}")
print("  kv_offloading_size doc:", f["kv_offloading_size"].metadata.get("help", "(none)")[:180])
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
print(f"  requires_piecewise_for_cudagraph(OffloadingConnector) = {OffloadingConnector.requires_piecewise_for_cudagraph({})}")
PY

echo "=== aiperf (pinned, the campaign's version) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version || echo "AIPERF_UNAVAILABLE"

(
  for i in $(seq 1 2000); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!
echo "SAMPLER_PID=$SAMPLER"

alive() {  # a zombie that nobody reaps still satisfies `kill -0`
  local s
  s="$(ps -o stat= -p "$1" 2>/dev/null)"
  s="${s// /}"
  [ -n "$s" ] && [ "${s#Z}" = "$s" ]
}

kill_serves() {  # by INTERPRETER path: the session script's own argv holds
  # "vllm serve", so a loose pattern would take this shell with it.
  local p
  for p in $(pgrep -f -- 'python3 /usr/local/bin/vllm serve' 2>/dev/null); do
    [ "$p" = "$$" ] && continue
    [ "$p" = "$BASHPID" ] && continue
    kill -KILL "$p" 2>/dev/null
  done
}

vram_released() {
  rocm-smi --showmeminfo vram 2>/dev/null | python3 -c '
import re, sys
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \(B\): (\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

set -m

stop_serve() {
  kill -TERM -"$SERVE_PID" 2>/dev/null
  for i in $(seq 1 150); do alive "$SERVE_PID" || break; sleep 1; done
  kill -KILL -"$SERVE_PID" 2>/dev/null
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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -120 "$LOG"; return 1; }
  grep -nE "GPU KV cache size|Maximum concurrency|Performance mode set to|kv cache group sizes|attention block size" "$LOG" | cut -c1-220
  echo "--- serve.log lines: $(wc -l < "$LOG") ---"
  echo "--- offload lines in the log:"
  grep -niE "offload|cpu tier" "$LOG" | cut -c1-220 | head -20
}

start_serve() {  # start_serve <tag> [extra args...]
  local tag="$1"; shift
  LOG="/results/serve-$tag.log"
@SERVE@
  echo "=== vllm serve tag=$tag extra=[$*] ==="
  "${BASE[@]}" > "$LOG" 2>&1 &
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  sleep 3
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "SERVE_PID_DEAD_IMMEDIATELY tag=$tag"; tail -60 "$LOG"; return 1
  fi
  wait_health || return 1
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$tag-loaded.txt" 2>&1
  # The offload config gauge only exists from the first scheduler step, so one
  # request is sent before it is read.
  curl -sf -o /dev/null "http://127.0.0.1:$PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-speed","prompt":"What is 12 * 12? Answer with the number only.","temperature":0,"max_tokens":8}' \
    || echo "WARMUP_REQUEST_FAILED"
  sleep 2
  python3 /work/kvmetrics.py "$tag-loaded" | tee "/results/kvmetrics-$tag-loaded.txt"
  echo "KVMETRICS_${tag}_RC=$?"
  python3 /work/rss.py snapshot "$tag-loaded" | tee "/results/rss-$tag-loaded.txt"
}

cell() {  # cell <tag> <label> <duration-guard> <osl> <aiperf args...>
  local tag="$1" label="$2" guard="$3" osl="$4"; shift 4
  local out="/results/$tag-$label"
  echo "=== $label arm=$tag ==="
  timeout -k 20 900 python3 /work/rss.py watch "$tag-$label" "$guard" > "/results/rsswatch-$tag-$label.txt" 2>&1 &
  local W=$!
  timeout -k 30 3600 /work/av/bin/aiperf profile --model qwen4-speed --streaming \
    --endpoint-type completions --tokenizer "$MODEL" --tokenizer-trust-remote-code \
    --url "http://127.0.0.1:$PORT" --use-server-token-count \
    --random-seed 1234 --ui none --export-level summary \
    --extra-inputs "min_tokens:$osl" \
    --output-artifact-dir "$out" "$@" > "$out.log" 2>&1
  echo "CELL_${tag}_${label}_RC=$?"
  kill "$W" 2>/dev/null; wait "$W" 2>/dev/null
  python3 /work/rss.py snapshot "$tag-$label"
  python3 /work/kvmetrics.py "$tag-$label" >> "/results/kvmetrics-$tag-$label.txt" 2>&1
  python3 /work/extract.py "$out" "$tag-$label"
}

read_arm() {  # read_arm <tag> [extra serve args...]
  local tag="$1"; shift
  start_serve "$tag" "$@" || { echo "ARM_${tag}=SERVE_FAILED"; return 1; }
  echo "=== coherence battery arm=$tag (twice: the determinism floor) ==="
  for rep in a b; do
    timeout -k 30 900 python3 /work/coherence.py --mode greedy --tag "$tag-$rep" \
      || echo "COHERENCE_${tag}_${rep}_GREEDY_FAIL"
  done
  if [ "${CELLS:-full}" = "long" ]; then
    # Mechanism-demonstration shape: the one cell that can force an eviction,
    # once. Not a measurement (one pass), so no table entry rests on it.
    cell "$tag" long-p1 1500 192 --concurrency 32 --request-count 160 --isl 8192 --osl 192 \
      --warmup-request-count 8 --shared-system-prompt-length 4096
    timeout -k 30 900 python3 /work/coherence.py --mode rounds --tag "$tag-reuse" \
      --n 16 --rounds 3 --prefix-tokens 6144 || echo "COHERENCE_${tag}_REUSE_FAIL"
    python3 /work/rss.py snapshot "$tag-final"
    python3 /work/kvmetrics.py "$tag-final" >> "/results/kvmetrics-$tag-final.txt" 2>&1
    stop_serve || echo "STOP_SERVE_FAILED_$tag"
    return 0
  fi
  if [ "${CELLS:-full}" = "small" ]; then
    # Smoke shape: one small cell and a 2-round reuse battery. Enough to prove
    # the tier allocates, fills and reloads; not a measurement.
    cell "$tag" c8-p1 300 256 --concurrency 8 --request-count 16 --isl 1024 --osl 256 \
      --warmup-request-count 4 --shared-system-prompt-length 256
    timeout -k 30 900 python3 /work/coherence.py --mode rounds --tag "$tag-smoke" \
      --n 8 --rounds 2 --prefix-tokens 2048 || echo "COHERENCE_${tag}_SMOKE_FAIL"
    python3 /work/rss.py snapshot "$tag-final"
    python3 /work/kvmetrics.py "$tag-final" >> "/results/kvmetrics-$tag-final.txt" 2>&1
    stop_serve || echo "STOP_SERVE_FAILED_$tag"
    return 0
  fi
  # c=8: the campaign's standard cell.
  cell "$tag" c8-p1 300 256 --concurrency 8 --request-count 32 --isl 1024 --osl 256 \
    --warmup-request-count 8 --shared-system-prompt-length 256
  cell "$tag" c8-p2 300 256 --concurrency 8 --request-count 32 --isl 1024 --osl 256 \
    --warmup-request-count 8 --shared-system-prompt-length 256
  # c=64: the concurrency the host tier is paid for at.
  cell "$tag" c64-p1 900 256 --concurrency 64 --request-count 512 --isl 1024 --osl 256 \
    --warmup-request-count 16 --shared-system-prompt-length 256
  cell "$tag" c64-p2 900 256 --concurrency 64 --request-count 512 --isl 1024 --osl 256 \
    --warmup-request-count 16 --shared-system-prompt-length 256
  # LONG: long context + prefix-cache churn, the one workload an offload helps.
  # CHURN: 8 k prompts with NO shared prefix. This is the pure-cost cell: every
  # request forms its own 7 blocks, the tier stores them (1.3 M prompt tokens
  # through a 392 k-token tier), and nothing is ever read back. A cell with a
  # shared prefix cannot price the store path, and a 1024-token cell cannot
  # reach it at all (one block is 1088 tokens).
  cell "$tag" churn-p1 1200 128 --concurrency 16 --request-count 120 --isl 8192 --osl 128 \
    --warmup-request-count 8
  cell "$tag" churn-p2 1200 128 --concurrency 16 --request-count 120 --isl 8192 --osl 128 \
    --warmup-request-count 8
  # LONG: the decode at an 8 k context runs at ~78 tok/s aggregate on this
  # model (attention-bound), so the cell is sized to ~9 min a pass: 400 requests
  # x 512 tokens would have been 44 min a pass and four passes would not fit the
  # session. 160 requests x 8192 tokens still moves 1.3 M prompt tokens through a
  # 392 k-token host tier, i.e. it fills and evicts it several times over.
  cell "$tag" long-p1 1500 192 --concurrency 32 --request-count 160 --isl 8192 --osl 192 \
    --warmup-request-count 8 --shared-system-prompt-length 4096
  cell "$tag" long-p2 1500 192 --concurrency 32 --request-count 160 --isl 8192 --osl 192 \
    --warmup-request-count 8 --shared-system-prompt-length 4096
  echo "=== reuse rounds (same long prefix, R rounds) arm=$tag ==="
  timeout -k 30 2400 python3 /work/coherence.py --mode rounds --tag "$tag" \
    --n 16 --rounds 3 --prefix-tokens 6144 || echo "COHERENCE_${tag}_ROUNDS_FAIL"
  python3 /work/rss.py snapshot "$tag-final"
  python3 /work/kvmetrics.py "$tag-final" >> "/results/kvmetrics-$tag-final.txt" 2>&1
  stop_serve || echo "STOP_SERVE_FAILED_$tag"
}

@ARMS@
'''
)



ARMS_AB = r"""# ORDER: the CONTROL first. The offload arm is the one that can fail at engine
# init (a refused config, an unsupported hybrid group, a pin that cannot be
# satisfied); if it does, the anchor's numbers must already be on disk.
echo "=== ARM ctl: production flags, no host tier ==="
read_arm ctl || echo "ARM_ctl=FAILED"

echo "=== ARM off: production flags + --kv-offloading-size 8 ==="
read_arm off --kv-offloading-size 8 || echo "ARM_off=FAILED"

kill "$SAMPLER" 2>/dev/null

echo "=== RSS MAXIMA (all arms, from the sampled series) ==="
python3 /work/rss.py peaks

echo "=== THE CAP, from the engine's own arithmetic ==="
grep -h cpu_kv_cache_size_bytes /results/kvmetrics-*.txt 2>/dev/null | sort -u | head -20
python3 - "$CAP_BYTES" <<'CAP'
import re, sys
cap = int(sys.argv[1])
seen = {}
import glob
for f in glob.glob("/results/kvmetrics-*.txt"):
    for line in open(f):
        m = re.search(r'cpu_kv_cache_size_bytes="?(\d+)"?', line)
        if m:
            seen[int(m.group(1))] = f
if not seen:
    print("CAP: NO cpu_kv_cache_size_bytes SERIES — the host tier was never configured")
    raise SystemExit(1)
for n, f in sorted(seen.items()):
    print(f"CAP: {n} bytes = {n / 2**30:.3f} GiB  (limit {cap / 2**30:.0f} GiB) "
          f"over={'NO' if n > cap else 'YES'}  [{f}]")
print(f"CAP_VERDICT={'HOLDS' if max(seen) <= cap else 'EXCEEDED'}")
CAP

echo "=== SUMMARY ==="
for t in ctl off; do
  for c in c8-p1 c8-p2 c64-p1 c64-p2 long-p1 long-p2; do
    echo "--- $t $c ---"
    python3 /work/extract.py "/results/$t-$c" "$t-$c" 2>/dev/null | grep -vE '^\s+\S+: keys' | head -9
  done
done
echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== SESSION END ==="
"""

SMOKE_NOTE = r"""
export CELLS=small
echo "=== SMOKE: the treatment arm only, to prove the mechanism runs ==="
read_arm smoke --kv-offloading-size 8 || { echo "ARM_off=FAILED"; kill "$SAMPLER" 2>/dev/null; exit 1; }
kill "$SAMPLER" 2>/dev/null
echo "=== THE CAP, from the engine's own arithmetic ==="
grep -h cpu_kv_cache_size_bytes /results/kvmetrics-*.txt 2>/dev/null | sort -u | head -20
echo "=== RSS MAXIMA ==="
python3 /work/rss.py peaks
echo "=== SESSION END ==="
exit 0
"""


LOAD_NOTE = r"""
# Mechanism demonstration, NOT a production measurement: the GPU KV pool is
# shrunk to 6 GiB so that a long, shared-prefix load evicts prompt blocks and
# has to fetch them back from the host tier. On the production pool (37.8 GiB /
# rank) the same load never evicts, so the LOAD half of the connector is never
# reached -- which is itself the finding this arm exists to separate from a
# broken load path.
export CELLS=long
echo "=== ARM load: host tier 8 GiB against a 6 GiB GPU pool ==="
read_arm load --kv-offloading-size 8 --kv-cache-memory 6Gi || { echo "ARM_load=FAILED"; kill "$SAMPLER" 2>/dev/null; exit 1; }
kill "$SAMPLER" 2>/dev/null
echo "=== bytes actually moved (the proof the mechanism ran) ==="
grep -h 'kv_offload_total_bytes_total' /results/kvmetrics-load-*.txt 2>/dev/null | sort -u | head -8
echo '--- resident share of the CPU tier, last scrape:'
grep -h 'cpu_cache_resident_perc' /results/kvmetrics-load-final.txt 2>/dev/null | head -2
echo "=== RSS MAXIMA ==="
python3 /work/rss.py peaks
echo "=== SESSION END ==="
exit 0
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("ab", "smoke", "load"), default="ab")
    ap.add_argument("--name", default="", help="session name recorded in the spec")
    a = ap.parse_args()

    script = SCRIPT.replace("@SERVE@", SERVE).replace("@IMAGE@", a.image)
    script = script.replace(
        "@ARMS@",
        {"ab": ARMS_AB, "smoke": SMOKE_NOTE, "load": LOAD_NOTE}[a.mode],
    )
    for name, tag in (
        ("extract.py", "EXTRACT"),
        ("rss.py", "RSS"),
        ("coherence.py", "COH"),
        ("kvmetrics.py", "KVM"),
    ):
        script = script.replace(f"@{tag}@", (PAYLOADS / name).read_text().rstrip("\n"))

    toml = (
        "# kv-offload A/B: production flags, with and without an 8 GiB host KV\n"
        "# tier. One pod, one image, two arms.\n"
        'owner = "aviallon"\n'
        "gpus = 2\n"
        "# The production arm holds numa0; this run owns numa1 by construction.\n"
        "numa = 1\n"
        "lock_clocks = true\n"
        f'image = "{a.image}"\n'
        "active_deadline_seconds = 10800\n"
        "results = true\n"
        'cpu = "16"\n'
        "# 120 Gi is the production limit; +8 GiB of pinned host tier must fit\n"
        '# below it with the measured baseline, and the number is what the cap\n'
        "# proof is read against.\n"
        'memory = "112Gi"\n'
        'shm_size = "16Gi"\n'
        "ttl_seconds_after_finished = 86400\n"
        "\n"
        "host_mounts = [\n"
        '  { path = "/srv/models", mount_path = "/srv/models", read_only = true },\n'
        "]\n"
        "\n"
        "env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = \"0\" }\n"
        "\n"
        "script = '''\n" + script.rstrip("\n") + "\n'''\n"
    )
    pathlib.Path(a.out).write_text(toml)
    print(f"+ wrote {a.out} ({len(toml.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
