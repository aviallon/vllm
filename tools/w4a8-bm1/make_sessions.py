#!/usr/bin/env python3
"""HARNESS: generate the gpu-test session TOMLs for the wave-15 (BM=1) integration.

Three sessions, because a session's script travels as ONE argv element and the
kernel caps a single argument at 128 KiB (`exec /bin/bash: argument list too
long`, measured: a 154 KB body never starts and leaves no log at all):

  w4a8-bm1-art-4    the ARTIFACT gates: the vendored kernel rebuilt in-pod with
                    the image's own hipcc, the harness's internal checksum
                    oracle at M=1, and the external fp64 reference
                    (tools/verify_numeric_bf16.py) at M=1 (GEMV) and M=8 (GEMM).
  w4a8-bm1-seam-5   the SEAM gates: the GPU integration suite, an
                    op-vs-reference check AT THE SERVING SHAPE (the suite's own
                    reduced shape cannot reach the GEMV: it needs inter == 256
                    and hidden % (128*GMAX) == 0), and a rocprofv3 kernel trace
                    naming which kernel ran on each arm.
  w4a8-bm1-serve-4  [already run] Qwen4-35B-A3B W4A8 TP=2 serving.

Payloads are xz+base64 (gzip+b64 put the artifact session over the argv limit).

Usage: python3 make_sessions.py --image TAG@sha256:DIGEST --only art|seam|serve
"""

import argparse
import base64
import hashlib
import io
import lzma
import subprocess
import tarfile
from pathlib import Path

WT = Path.home() / "Programing/Pro/vllm-meta/vllm-w4a8-bm1"
KERNEL_REPO = Path.home() / "Programing/Pro/w4a8-moe-gfx90a"
OUT = WT / "tools/w4a8-bm1/sessions"

KERNEL_SHA = "8ae2e285723de8cbad3b6a7298effe6a89e9334711f36f1401aa87fbd907215a"
KERNEL_COMMIT = "6ba26cea161ef30bd7bf8d6624eacf208380b1ba"

# Our own tarball travels xz'd, so the container needs lzma (python3 stdlib).
XZDECODE = (
    'python3 -c "import base64,lzma,sys;'
    'sys.stdout.buffer.write(lzma.decompress(base64.b64decode(sys.stdin.read())))"'
)

SHIM_CONFTEST = """# HARNESS SHIM: replaces tests/conftest.py for the mini tree.
import pytest


@pytest.fixture()
def should_do_global_cleanup_after_test(request) -> bool:
    return False


@pytest.fixture(autouse=True)
def cleanup_fixture(should_do_global_cleanup_after_test: bool):
    yield
"""

FILES = [
    "tests/__init__.py",
    "tests/kernels/__init__.py",
    "tests/kernels/moe/__init__.py",
    "tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py",
]

SERVE_SHAPE_CHECK = '''"""Op vs the seam's own pipeline reference AT THE SERVING SHAPE.

Why: the GPU integration suite runs at E=16/hidden=256/inter=128/topk=4, which
is a shape the dedicated M=1 GEMV cannot serve (it needs inter == 256 and
hidden % (128*GMAX) == 0), so that suite exercises the GEMM path only. This
driver runs the SAME helpers the suite uses, with the module globals set to the
TP=2 serving shape (E=4, hidden=2048, inter=256, topk=8) so that M=1 lands in
the GEMV band and M=8 does not: one arm proves the new path's arithmetic, the
other is the control.
"""

import importlib.util
import sys

spec = importlib.util.spec_from_file_location("w4a8_gpu_it", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

# the TP=2 Qwen4-35B-A3B shape the wave-14/15 numbers were measured at
m.E, m.H, m.IM, m.TOPK = 4, 2048, 256, 8

GATE = 1e-3
ok = True
for M in (1, 8):
    w13_q, w2_q, w13_s, w2_s = m.make_synthetic_weights(seed=M)
    x, ids, w = m.route(M, seed=M)
    got = m.run_op(x, ids, w, w13_q, w2_q, w13_s, w2_s)
    p13, p2, s13, s2 = m.pack_for_op(w13_q, w2_q, w13_s, w2_s)
    ref = m.reference_w4a8(x, ids, w, p13, s13, p2, s2)
    dev = m.rel_dev(got, ref)
    path = "GEMV band (M==1 && total<=8)" if M == 1 else "GEMM (M>1)"
    print(f"SERVE_SHAPE M={M} path_expected={path} rel_dev={dev:.3e} gate={GATE:g}")
    ok = ok and dev < GATE
print("SERVE_SHAPE_VERDICT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
'''

OP_BENCH = '''"""Call the seam op in a loop so a kernel trace can name which kernel ran."""

import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("w4a8_gpu_it", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
M, reps = int(sys.argv[2]), int(sys.argv[3])

m.E, m.H, m.IM, m.TOPK = 4, 2048, 256, 8

w13_q, w2_q, w13_s, w2_s = m.make_synthetic_weights(seed=7)
x, ids, w = m.route(M, seed=7)
p13, p2, s13, s2 = m.pack_for_op(w13_q, w2_q, w13_s, w2_s)

from vllm import _custom_ops  # noqa: E402

from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (  # noqa: E402
    w4a8_weight_layout,
)

_, layout, pad = w4a8_weight_layout()
print("OP_BENCH layout", w4a8_weight_layout())
out = torch.empty_like(x)
for _ in range(3):  # warm-up: the first call pays the allocation, not the kernel
    _custom_ops.moe_w4a8_moe_gfx90a(out, x, ids, w, p13, s13, p2, s2, m.TOPK, layout, pad)
torch.cuda.synchronize()
for _ in range(reps):
    _custom_ops.moe_w4a8_moe_gfx90a(out, x, ids, w, p13, s13, p2, s2, m.TOPK, layout, pad)
torch.cuda.synchronize()
print(f"OP_BENCH M={M} reps={reps} out_absmax={out.abs().amax().item():.4f}")
'''

ART_SCRIPT = """set -uo pipefail
cd /work
echo "=== identity ==="
echo "IMAGE=__IMAGE__"
python3 -c 'import vllm; print("vllm", vllm.__version__)'
python3 -c 'import torch; [print("dev", i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'
hipcc --version 2>&1 | head -2
rocm-smi --showclocks --showtemp 2>&1 | grep -E "sclk|mclk|Temperature" | head -4

echo "=== payloads (xz+base64: the argv limit is 128 KiB per argument) ==="
__XZDECODE__ > moe_w4a8.hip <<'B64K'
__B64_KERNEL__
B64K
__XZDECODE__ > verify_numeric_bf16.py <<'B64V'
__B64_VERIFY__
B64V
ls -la moe_w4a8.hip verify_numeric_bf16.py
echo "__KERNEL_SHA__  moe_w4a8.hip" | sha256sum -c - || { echo "FATAL: vendored kernel bytes differ"; exit 1; }

echo "=== A. the vendored artifact rebuilds with the image's own hipcc ==="
timeout -k 10 2400 hipcc -x hip --offload-arch=gfx90a -O3 -std=c++17 -o moe_m1 moe_w4a8.hip > build.log 2>&1
BRC=$?
echo "BUILD_RC=$BRC"
if [ "$BRC" != 0 ]; then tail -40 build.log; echo "FATAL: harness build failed"; exit 1; fi

echo "=== B. the harness's internal checksum oracle at M=1 (the GEMV band) ==="
./moe_m1 --experts 4 --topk 8 --hidden 2048 --inter 256 --tokens 1 --wlayout v5 --wpad 512 \\
  --checksum on 2>&1 | grep -iE "gemv|checksum|match|mismatch|rc=" | head -24

echo "=== C. external fp64 reference: M=1 (GEMV) and M=8 (GEMM control) ==="
for M in 1 8; do
  echo "----- dumps M=$M -----"
  ./moe_m1 --experts 256 --topk 8 --hidden 2048 --inter 256 --tokens $M --wlayout v5 --wpad 512 \\
    --checksum off --dump-router num.M$M --dump-mid num.M$M --dump-out num.M$M.out.f32 \\
    2>&1 | grep -E "dump-|gemv|GEMV" | head -12
  python3 verify_numeric_bf16.py num.M$M --rel-tol 1e-4 > verify.M$M.log 2>&1
  VRC=$?
  echo "VERIFY_M${M}_RC=$VRC"
  tail -24 verify.M$M.log
  cp verify.M$M.log /results/ 2>/dev/null || true
done

echo "=== clocks after ==="
rocm-smi --showclocks --showtemp 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== ART SESSION END ==="
"""

SEAM_SCRIPT = """set -uo pipefail
cd /work
echo "=== identity ==="
echo "IMAGE=__IMAGE__"
python3 -c 'import vllm; print("vllm", vllm.__version__)'
python3 -c 'import torch; [print("dev", i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'
RPROF="$(command -v rocprofv3 || true)"
[ -z "$RPROF" ] && [ -x /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/bin/rocprofv3 ] && \\
  RPROF=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/bin/rocprofv3
echo "rocprofv3: ${RPROF:-ABSENT}"

echo "=== payload ==="
__XZDECODE__ > mini.tar <<'B64T'
__B64_TESTS__
B64T
mkdir -p mini && tar -xf mini.tar -C mini
ls mini/tests/kernels/moe/

echo "=== A. the seam's GPU integration suite: default layout (v5), then v1 ==="
cd /work/mini
export PYTHONDONTWRITEBYTECODE=1
timeout -k 10 1800 python3 -m pytest tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py -v --no-header -p no:cacheprovider > /work/pytest-v5.log 2>&1
echo "PYTEST_V5_RC=$?"
grep -E "^E " /work/pytest-v5.log | sort -u | head -8
grep -E "^(FAILED|PASSED)" /work/pytest-v5.log | head -8
cp /work/pytest-v5.log /results/ 2>/dev/null || true
# the suite's dequantiser decodes V1 row-major only (see the report): the v1 arm
# is the same assertions, on a buffer its reference can read.
VLLM_W4A8_WEIGHT_LAYOUT=v1 timeout -k 10 1800 python3 -m pytest tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py -v --no-header -p no:cacheprovider > /work/pytest-v1.log 2>&1
echo "PYTEST_V1_RC=$?"
grep -E "^(FAILED|PASSED)" /work/pytest-v1.log | head -10
grep -E "^E " /work/pytest-v1.log | sort -u | head -8
cp /work/pytest-v1.log /results/ 2>/dev/null || true
cp /work/pytest.log /results/ 2>/dev/null || true
sed -n '/=== FAILURES ===/,/short test summary/p' /work/pytest.log | head -80
grep -E "^E " /work/pytest.log | head -30
tail -12 /work/pytest.log

echo "=== B. op vs reference AT THE SERVING SHAPE: M=1 GEMV band, M=8 control ==="
# The suite's reference dequantiser decodes the V1 row-major buffer only: it
# assumes [E, N, K/2] and cannot de-tile V2/V5 (a PASS at the default V5 needs
# the layout's inverse permutation, which is the loader's job — reported, not
# reinvented here). Pinning V1 makes the op and the reference read the SAME
# bytes, so this arm gates the arithmetic of the GEMV path itself. Which kernel
# runs does not depend on the layout: the band is a shape rule.
export VLLM_W4A8_WEIGHT_LAYOUT=v1
python3 -c 'from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import w4a8_weight_layout as w; print("SEAM layout for the reference arms:", w())'
cd /work
timeout -k 10 1200 python3 mini/serve_shape_check.py /work/mini/tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py
echo "SERVE_SHAPE_RC=$?"

echo "=== C. which kernel ran: rocprofv3 kernel trace, both arms ==="
for M in 1 8; do
  rm -rf /tmp/kt$M && mkdir -p /tmp/kt$M
  if [ -z "$RPROF" ]; then echo "rocprofv3 absent: trace skipped for M=$M"; continue; fi
  "$RPROF" --kernel-trace -f csv -d /tmp/kt$M -o kt -- \\
    python3 /work/mini/op_bench.py /work/mini/tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py $M 20 \\
    > /tmp/kt$M/run.log 2>&1 &
  RPID=$!
  for _ in $(seq 1 100); do kill -0 $RPID 2>/dev/null || break; sleep 3; done
  kill -TERM $RPID 2>/dev/null || true
  wait $RPID 2>/dev/null
  echo "---- trace tail M=$M ----"
  tail -3 /tmp/kt$M/run.log
  mkdir -p /results/kt$M && cp -r /tmp/kt$M/. /results/kt$M/ 2>/dev/null || true
done
python3 - <<'PYEOF'
import collections, csv, glob
for M in (1, 8):
    cnt = collections.Counter()
    for f in glob.glob(f'/tmp/kt{M}/*.csv'):
        for r in csv.DictReader(open(f, newline='')):
            n = (r.get('Kernel_Name') or r.get('KernelName') or '').strip()
            if n:
                cnt[n] += 1
    print(f"KT M={M} total_dispatches={sum(cnt.values())}")
    for n, c in cnt.most_common(14):
        print(f"  KT M={M} {n[:70]:70s} n={c}")
    g = sum(c for n, c in cnt.items() if 'gemv' in n.lower())
    f = sum(c for n, c in cnt.items() if 'gemm' in n.lower())
    print(f"KT M={M} gemv_dispatches={g} gemm_dispatches={f}")
PYEOF

echo "=== SEAM SESSION END ==="
"""

SERVE_SCRIPT = """set -uo pipefail
mkdir -p /work /results
MODEL="/srv/models/Qwen4-35B-A3B-W4A8"
echo "IMAGE=__IMAGE__"
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL absent (host_mounts not applied)"; exit 1; }
echo "=== identity ==="
python3 -c 'import vllm; print("vllm", vllm.__version__)'
python3 -c 'import torch; [print("dev", i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), round(torch.cuda.get_device_properties(i).total_memory/2**30,1), "GiB") for i in range(torch.cuda.device_count())]'
python3 - <<'IDEOF'
import torch
import vllm._rocm_C  # noqa: F401
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import w4a8_weight_layout
print("SEAM_OP_SCHEMA:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a._schemas)
print("W4A8_LAYOUT:", w4a8_weight_layout())
IDEOF
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
grep -E "sclk|mclk|socclk|Temperature" /results/clocks-before.txt | head -6

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1

echo "=== vllm serve (TP=2, the wave-12 campaign's serving flags) ==="
SERVE_ARGS="--tensor-parallel-size 2 --trust-remote-code --served-model-name qwen4-speed --port 8123 --max-num-seqs 128 --async-scheduling --enable-prefix-caching --seed 42 --generation-config=auto --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True --performance-mode interactivity"
echo "SERVE_ARGS $SERVE_ARGS"
vllm serve "$MODEL" $SERVE_ARGS > /results/serve.log 2>&1 &
SERVE_PID=$!
ok=0
for i in $(seq 1 900); do
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
  sleep 2
done
echo "SERVE_HEALTH_OK=$ok"
if [ "$ok" != 1 ]; then tail -60 /results/serve.log; kill $SERVE_PID 2>/dev/null; exit 1; fi
grep -nE "GPU KV cache size|Maximum concurrency|Gfx90aW4A8Int8Experts|MoE backend" /results/serve.log | cut -c1-240 | head -6
rocm-smi --showuse --showmeminfo vram > /results/clocks-loaded.txt 2>&1

echo "=== coherence: greedy completions (a garbage kernel path shows here) ==="
python3 - <<'COHEOF'
import json, urllib.request

CASES = [
    ("The capital of France is", 24),
    ("Compute 17*23. Answer:", 24),
    ("Name the first three prime numbers:", 24),
    ("Q: What is the chemical symbol for gold? A:", 24),
    ("Write one short sentence about the ocean:", 32),
]
bad = 0
for prompt, n in CASES:
    body = json.dumps({"model": "qwen4-speed", "prompt": prompt,
                       "temperature": 0.0, "max_tokens": n}).encode()
    req = urllib.request.Request("http://127.0.0.1:8123/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    t = d["choices"][0]["text"]
    print(f"PROMPT: {prompt}")
    print(f"GENERATED: {t!r}")
    if not t.strip():
        bad += 1
print("COHERENCE_EMPTY_COUNT", bad)
COHEOF

echo "=== deep prompt (~6k tokens, chunked: reaches the separate MoE pipeline) ==="
python3 - <<'DEEPEOF'
import json, urllib.request

filler = ("The archive room held three thousand ledgers, each recording a year of "
          "shipping manifests, port duties, and the names of the clerks who signed "
          "them. ")
prompt = filler * 200 + "\\nQuestion: what is 17*23? Answer:"
body = json.dumps({"model": "qwen4-speed", "prompt": prompt, "temperature": 0.0,
                   "max_tokens": 48}).encode()
req = urllib.request.Request("http://127.0.0.1:8123/v1/completions", data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.load(r)
print("DEEP_PROMPT_TOKENS:", d.get("usage", {}).get("prompt_tokens"))
print("DEEP_GENERATED:", d["choices"][0]["text"][:300])
DEEPEOF

echo "=== latency: c=1 (M=1 decode, the GEMV band) and c=8 (GEMM) ==="
for C in 1 8; do
  timeout -k 10 1800 python3 - "$C" <<'LATEOF'
import json, statistics, sys, time, urllib.request

C = int(sys.argv[1])
REQS = 24 if C == 1 else 48
prompt = "Explain in one paragraph why the sky appears blue:"
its = []

def one():
    body = json.dumps({"model": "qwen4-speed", "prompt": prompt, "temperature": 0.0,
                       "max_tokens": 96, "ignore_eos": True}).encode()
    req = urllib.request.Request("http://127.0.0.1:8123/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    dt = time.time() - t0
    n = d["usage"]["completion_tokens"]
    its.append(dt / max(n, 1))
    return dt, n

one()  # warm-up (also forces the graph capture path)
t0 = time.time()
tot_tok = 0
if C == 1:
    for _ in range(REQS):
        _, n = one()
        tot_tok += n
else:
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(max_workers=C) as ex:
        futs = []
        for _ in range(REQS):
            futs.append(ex.submit(one))
            time.sleep(0.01)
        for f in futs:
            _, n = f.result()
            tot_tok += n
wall = time.time() - t0
its = its[1:]
print(f"LAT c={C} reqs={REQS} wall_s={wall:.2f} out_tok={tot_tok} "
      f"out_tok_per_s={tot_tok / wall:.2f} "
      f"mean_per_token_ms={statistics.mean(its) * 1000:.2f} "
      f"p50_per_token_ms={statistics.median(its) * 1000:.2f}")
LATEOF
done

echo "=== stopping the engine ==="
kill "$SERVE_PID" 2>/dev/null
wait "$SERVE_PID" 2>/dev/null
sleep 5
rocm-smi --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
echo "=== SERVE SESSION END ==="
"""


def b64xz(data: bytes) -> str:
    return base64.b64encode(lzma.compress(data, preset=9)).decode()


def wrap(s: str, w: int = 100) -> str:
    return "\n".join(s[i : i + w] for i in range(0, len(s), w))


def git_show(rev: str, path: str) -> bytes:
    """Read from a git revision, NOT the working tree: the kernel repository is
    checked out on another branch, so its working tree is not what was vendored."""
    return subprocess.run(
        ["git", "-C", str(KERNEL_REPO), "show", f"{rev}:{path}"],
        check=True,
        capture_output=True,
    ).stdout


def build_tar_xz_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for rel in FILES:
            src = WT / rel
            assert src.is_file(), f"missing {rel}"
            tar.add(src, arcname=rel)
        data = SHIM_CONFTEST.encode()
        ti = tarfile.TarInfo("tests/conftest.py")
        ti.size = len(data)
        tar.addfile(ti, io.BytesIO(data))
        # our own drivers ride in the same tarball, so the body stays one argument
        for name, text in (
            ("serve_shape_check.py", SERVE_SHAPE_CHECK),
            ("op_bench.py", OP_BENCH),
        ):
            blob = text.encode()
            ti = tarfile.TarInfo(name)
            ti.size = len(blob)
            tar.addfile(ti, io.BytesIO(blob))
    return b64xz(buf.getvalue())


HEADER = """# gpu-test session -- wave-15 (BM=1) integration, {what}
#
# The image under test is the one that will serve:
#   {image}
# kernel source: w4a8-moe-gfx90a m1-target-v1 @ {commit}
#
# NOTE the size discipline: a session body travels as ONE argv element and the
# kernel caps a single argument at 128 KiB, so payloads are xz+base64 and the
# gates are split across sessions (a 154 KB body never starts and leaves no log).
owner = "aviallon"
gpus = {gpus}
lock_clocks = false
image = "{image}"
active_deadline_seconds = 9000
# keep a finished Job (and its pod log) for an hour: a session that dies in a
# few seconds must leave its own log behind, not vanish with TTL 0.
ttl_seconds_after_finished = 3600
results = true
cpu = "{cpu}"
memory = "{mem}"
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG@sha256:DIGEST")
    ap.add_argument("--only", required=True, choices=["art", "seam", "serve"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.only == "art":
        hip = git_show("m1-target-v1", "kernel/moe_w4a8.hip")
        got = hashlib.sha256(hip).hexdigest()
        assert got == KERNEL_SHA, f"kernel sha256 {got} != {KERNEL_SHA}"
        verify = git_show("m1-target-v1", "tools/verify_numeric_bf16.py")
        script = (
            ART_SCRIPT.replace("__XZDECODE__", XZDECODE)
            .replace("__B64_KERNEL__", wrap(b64xz(hip)))
            .replace("__B64_VERIFY__", wrap(b64xz(verify)))
            .replace("__KERNEL_SHA__", KERNEL_SHA)
            .replace("__IMAGE__", args.image)
        )
        assert "__B64" not in script and "__IMAGE__" not in script
        body = (
            HEADER.format(
                what="session 1 of 2: the ARTIFACT",
                image=args.image,
                commit=KERNEL_COMMIT,
                gpus=1,
                cpu=8,
                mem="32Gi",
            )
            + "\nscript = '''\n"
            + script
            + "'''\n"
        )
        dest = OUT / "w4a8-bm1-art-8.toml"
        dest.write_text(body)
        print("wrote", dest, len(body), "bytes (argv budget 131072)")

    if args.only == "seam":
        script = (
            SEAM_SCRIPT.replace("__XZDECODE__", XZDECODE)
            .replace("__B64_TESTS__", wrap(build_tar_xz_b64()))
            .replace("__IMAGE__", args.image)
        )
        assert "__B64" not in script and "__IMAGE__" not in script
        body = (
            HEADER.format(
                what="session 2 of 2: the SEAM",
                image=args.image,
                commit=KERNEL_COMMIT,
                gpus=1,
                cpu=8,
                mem="32Gi",
            )
            + "\nscript = '''\n"
            + script
            + "'''\n"
        )
        dest = OUT / "w4a8-bm1-seam-12.toml"
        dest.write_text(body)
        print("wrote", dest, len(body), "bytes (argv budget 131072)")

    if args.only == "serve":
        script = SERVE_SCRIPT.replace("__IMAGE__", args.image)
        assert "__IMAGE__" not in script
        body = (
            HEADER.format(
                what="Qwen4-35B-A3B W4A8 TP=2 serving",
                image=args.image,
                commit=KERNEL_COMMIT,
                gpus=2,
                cpu=24,
                mem="120Gi",
            )
            + "\nhost_mounts = [\n"
            + '  { path = "/srv/models", mount_path = "/srv/models", read_only = true },\n'
            + "]\n"
            + '\nenv = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0" }\n'
            + "\nscript = '''\n"
            + script
            + "'''\n"
        )
        dest = OUT / "w4a8-bm1-serve-6.toml"
        dest.write_text(body)
        print("wrote", dest, len(body), "bytes")


if __name__ == "__main__":
    main()
