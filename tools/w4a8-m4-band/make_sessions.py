#!/usr/bin/env python3
"""HARNESS: the GEMV band widening (M==1 -> M<=4), its gates as gpu-test sessions.

Two sessions because a session body travels as ONE argv element and the kernel
caps a single argument at 128 KiB:

  w4a8-m4-band-art-1   the KERNEL gates: the vendored .hip rebuilt in-pod with
                       the image's hipcc, the external fp64 reference
                       (verify_numeric_bf16.py) at M=1 (the shipped band, i.e.
                       the GEMV production already ran), M=2/3/4 (the widened
                       band) and M=8 (the GEMM control), plus the harness's own
                       graph-replay timing per M.
  w4a8-m4-band-seam-2  the SEAM gates, on the image that will serve: the op vs
                       the seam's own reference at M=1,2,3,4,8, and a rocprofv3
                       kernel trace per M naming which kernel ran.

Why --gemv-force in the art session: the *kernel* file is vendored verbatim and
still carries the kernel repository's shipped rule (`M == 1`); the band that
moved is the host wrapper's (csrc/rocm/moe_w4a8_gfx90a.cu), which the standalone
harness does not include. Its `--gemv-force on` arm moves ONLY the band clause
(`M >= 1 && total <= 256`), so at M=2..4 it launches the same two kernels with
the same grid/block/shape clauses the wrapper now selects. The seam session is
what proves the wrapper itself, at the op level, per M.

Usage: python3 make_sessions.py --image TAG@sha256:DIGEST --only art|seam
"""

import argparse
import base64
import hashlib
import io
import lzma
import tarfile
from pathlib import Path

WT = Path.home() / "Programing/Pro/vllm-meta/vllm-w4a8-gemv-band"
KERNEL_WT = Path.home() / "Programing/Pro/w4a8-moe-gfx90a.worktrees/m1-target-v1"
OUT = WT / "tools/w4a8-m4-band/sessions"

KERNEL_SHA = "8ae2e285723de8cbad3b6a7298effe6a89e9334711f36f1401aa87fbd907215a"
KERNEL_COMMIT = "6ba26cea161ef30bd7bf8d6624eacf208380b1ba"

# Our payloads travel xz'd, so the container needs lzma (python3 stdlib).
XZDECODE = (
    'python3 -c "import base64,lzma,sys;'
    'sys.stdout.buffer.write(lzma.decompress(base64.b64decode(sys.stdin.read())))"'
)

FILES = [
    "tests/__init__.py",
    "tests/kernels/__init__.py",
    "tests/kernels/moe/__init__.py",
    "tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py",
]

SHIM_CONFTEST = """# HARNESS SHIM: replaces tests/conftest.py for the mini tree.
import pytest


@pytest.fixture()
def should_do_global_cleanup_after_test(request) -> bool:
    return False


@pytest.fixture(autouse=True)
def cleanup_fixture(should_do_global_cleanup_after_test: bool):
    yield
"""

# The serving-shape driver, extended to every M the widened band covers: M=1..4
# must land in the GEMV, M=8 must stay on the GEMM. Same helpers, same gate as
# the wave-15 arm (the module globals are the TP=2 serving shape).
SERVE_SHAPE_CHECK = '''"""Op vs the seam's own pipeline reference AT THE SERVING SHAPE, M=1..4 and 8.

Why: the GPU integration suite runs at E=16/hidden=256/inter=128/topk=4, which
is a shape the dedicated GEMV cannot serve (it needs inter == 256 and
hidden % (128*GMAX) == 0), so that suite exercises the GEMM path only. This
driver runs the SAME helpers the suite uses, with the module globals set to the
TP=2 serving shape (E=4, hidden=2048, inter=256, topk=8): M=1..4 must land in
the GEMV band, M=8 must not.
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
for M in (1, 2, 3, 4, 8):
    w13_q, w2_q, w13_s, w2_s = m.make_synthetic_weights(seed=M)
    x, ids, w = m.route(M, seed=M)
    got = m.run_op(x, ids, w, w13_q, w2_q, w13_s, w2_s)
    p13, p2, s13, s2 = m.pack_for_op(w13_q, w2_q, w13_s, w2_s)
    ref = m.reference_w4a8(x, ids, w, p13, s13, p2, s2)
    dev = m.rel_dev(got, ref)
    path = "GEMV band (M<=4)" if M <= 4 else "GEMM (M>4)"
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
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4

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

echo "=== B. the band + the exact-integer oracle, per M (E=16: the harness needs topk <= E) ==="
# Raw output to a FILE, grepped from there: an argument the harness refuses
# (E < topk is "need 1 <= topk <= E <= 1024", exit 2) is a single stderr line,
# and a grep filtered through a pipe drops it — which is how the first run of
# this session recorded an empty cell instead of the refusal.
for M in 1 2 3 4 8; do
  F=off; [ "$M" -le 4 ] && F=on
  echo "---- M=$M --gemv-force $F ----"
  ./moe_m1 --experts 16 --topk 8 --hidden 2048 --inter 256 --tokens $M --wlayout v5 --wpad 512 \\
    --checksum on --gemv-force $F > /results/band-M$M.log 2>&1
  echo "BAND_M${M}_RC=$?"
  grep -iE "^gemv|checksum|need 1" /results/band-M$M.log | head -6
done

echo "=== C. external fp64 reference, M=1..4 (GEMV) and M=8 (GEMM control) ==="
for M in 1 2 3 4; do
  F=off; [ "$M" -ne 1 ] && F=on
  echo "----- dumps M=$M (--gemv-force $F) -----"
  ./moe_m1 --experts 256 --topk 8 --hidden 2048 --inter 256 --tokens $M --wlayout v5 --wpad 512 \\
    --checksum off --gemv-force $F --dump-router num.M$M --dump-mid num.M$M --dump-out num.M$M.out.f32 \\
    2>&1 | grep -E "dump-|^gemv" | head -8
  python3 verify_numeric_bf16.py num.M$M --rel-tol 1e-4 > verify.M$M.log 2>&1
  VRC=$?
  echo "VERIFY_M${M}_RC=$VRC"
  tail -26 verify.M$M.log
  cp verify.M$M.log /results/ 2>/dev/null || true
done
echo "----- dumps M=8 (shipped gate: the GEMM control) -----"
./moe_m1 --experts 256 --topk 8 --hidden 2048 --inter 256 --tokens 8 --wlayout v5 --wpad 512 \\
  --checksum off --dump-router num.M8 --dump-mid num.M8 --dump-out num.M8.out.f32 \\
  2>&1 | grep -E "dump-|^gemv" | head -8
python3 verify_numeric_bf16.py num.M8 --rel-tol 1e-4 > verify.M8.log 2>&1
VRC=$?
echo "VERIFY_M8_RC=$VRC"
tail -26 verify.M8.log
cp verify.M8.log /results/ 2>/dev/null || true

echo "=== D. graph-replay timing per M (the wave-15 protocol: EXPERT PATH, clocks locked) ==="
for M in 1 2 3 4 8; do
  F=off; [ "$M" -le 4 ] && F=on
  echo "---- timing M=$M ----"
  ./moe_m1 --experts 256 --topk 8 --hidden 2048 --inter 256 --tokens $M --wlayout v5 --wpad 512 \\
    --checksum off --gemv-force $F --bench-graph --bench-graph-reps 300 2>&1 \\
    | grep -E "^gemv|GRAPH reps|GRAPH nodes" | head -4
done

echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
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
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4

echo "=== payload ==="
__XZDECODE__ > mini.tar <<'B64T'
__B64_TESTS__
B64T
mkdir -p mini && tar -xf mini.tar -C mini
ls mini/tests/kernels/moe/

# The suite's reference dequantiser decodes the V1 row-major buffer only: it
# assumes [E, N, K/2] and cannot de-tile V2/V5. Pinning V1 makes the op and the
# reference read the SAME bytes, which is what this arm gates. Which kernel runs
# does not depend on the layout: the band is a shape rule.
export VLLM_W4A8_WEIGHT_LAYOUT=v1
export PYTHONDONTWRITEBYTECODE=1
python3 -c 'from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import w4a8_weight_layout as w; print("SEAM layout for the reference arms:", w())'

echo "=== A. op vs reference AT THE SERVING SHAPE: M=1,2,3,4 (GEMV band) and M=8 (control) ==="
cd /work
timeout -k 10 1200 python3 mini/serve_shape_check.py /work/mini/tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py
echo "SERVE_SHAPE_RC=$?"

echo "=== B. which kernel ran: rocprofv3 kernel trace per M ==="
for M in 1 2 3 4 8; do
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
for M in (1, 2, 3, 4, 8):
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

echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== SEAM SESSION END ==="
"""

HEADER = """# gpu-test session -- GEMV band M<=4, {what}
#
# The image under test is the one that will serve:
#   {image}
# kernel source: w4a8-moe-gfx90a m1-target-v1 @ {commit}
# band under test: csrc/rocm/moe_w4a8_gfx90a.cu, `(M <= 4) && (total <= 32)`
#
# NOTE the size discipline: a session body travels as ONE argv element and the
# kernel caps a single argument at 128 KiB, so payloads are xz+base64 and the
# gates are split across sessions (a 154 KB body never starts and leaves no log).
owner = "aviallon"
gpus = 1
# clocks locked: the M=8 non-regression is a timing claim against the wave-15
# band (111-115 us), and an unlocked clock turns a 4 % delta into noise.
lock_clocks = true
image = "{image}"
active_deadline_seconds = 9000
# keep a finished Job (and its pod log) for an hour: a session that dies in a
# few seconds must leave its own log behind, not vanish with TTL 0.
ttl_seconds_after_finished = 3600
results = true
cpu = "8"
memory = "32Gi"
"""


def b64xz(data: bytes) -> str:
    # FORMAT_XZ (not RAW): the in-pod decoder is lzma.decompress() with no
    # filter chain, which only understands the container formats.
    return base64.b64encode(
        lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)
    ).decode()


def wrap(b64: str, width: int = 110) -> str:
    return "\n".join(b64[i : i + width] for i in range(0, len(b64), width))


def build_tar() -> bytes:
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
        for name, text in (
            ("serve_shape_check.py", SERVE_SHAPE_CHECK),
            ("op_bench.py", OP_BENCH),
        ):
            blob = text.encode()
            ti = tarfile.TarInfo(name)
            ti.size = len(blob)
            tar.addfile(ti, io.BytesIO(blob))
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG@sha256:DIGEST")
    ap.add_argument("--only", required=True, choices=["art", "seam"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.only == "art":
        hip = (WT / "csrc/rocm/moe_w4a8_gfx90a_kernel.hip").read_bytes()
        got = hashlib.sha256(hip).hexdigest()
        assert got == KERNEL_SHA, f"vendored kernel sha256 {got} != {KERNEL_SHA}"
        verify = (KERNEL_WT / "tools/verify_numeric_bf16.py").read_bytes()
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
                what="session 1 of 2: the ARTIFACT and the numeric gate",
                image=args.image,
                commit=KERNEL_COMMIT,
            )
            + "\nscript = '''\n"
            + script
            + "'''\n"
        )
        dest = OUT / "w4a8-m4-band-art-2.toml"
        dest.write_text(body)
        print("wrote", dest, len(body), "bytes (argv budget 131072)")
        assert len(body) < 128 * 1024, "body over MAX_ARG_STRLEN: split the session"

    if args.only == "seam":
        script = (
            SEAM_SCRIPT.replace("__XZDECODE__", XZDECODE)
            .replace("__B64_TESTS__", wrap(b64xz(build_tar())))
            .replace("__IMAGE__", args.image)
        )
        assert "__B64" not in script and "__IMAGE__" not in script
        body = (
            HEADER.format(
                what="session 2 of 2: the SEAM (op-level numeric + kernel trace)",
                image=args.image,
                commit=KERNEL_COMMIT,
            )
            + "\nscript = '''\n"
            + script
            + "'''\n"
        )
        dest = OUT / "w4a8-m4-band-seam-2.toml"
        dest.write_text(body)
        print("wrote", dest, len(body), "bytes (argv budget 131072)")
        assert len(body) < 128 * 1024, "body over MAX_ARG_STRLEN: split the session"


if __name__ == "__main__":
    main()
