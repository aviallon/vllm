#!/usr/bin/env python3
"""Render the path-N gpu-test session specs (Kueue `gpu-test`).

Three sessions, all rendered from here:

  num         1 GPU. The artifact and the seam, numerically.
              (a) the vendored kernel rebuilt with the IMAGE's own hipcc at
                  -O3, sha256 checked before and after, then its own self-test
                  (`--selftest --path n`, 126 cells against the in-kernel fp64
                  reference) and the split-K fallback (`--no-scratch`);
              (b) the PRODUCTION dispatch — rocm_unquantized_gemm_impl — with
                  VLLM_ROCM_DENSE_GEMM_PATH_N=0 and =1, on every routed (M, K)
                  at n = 6, 7 and 8, against an fp64 reference;
              (c) proof of use: a rocprofv3 kernel trace of the same calls in
                  both arms, so "path N ran" is a kernel name and the arm it
                  replaced is a different kernel name, not an inference from a
                  green line.

  serve-bf16 2 GPUs. Qwen4-35B-A3B bf16 at TP=2, the anchor and path N in the
  serve-w4a8       SAME pod, SAME clocks, TWO passes each: F1 (c=1), F2 (c=8 and
                   c=32), F3 (prefill). The anchor is the same image with
                   VLLM_ROCM_DENSE_GEMM_PATH_N=0, so the A/B is one env var and
                   nothing else.

Everything is @TOKEN@-substituted with .replace(), never str.format(): the
bodies are shell and Python and brace escaping makes a harness that lies.

Usage:
  make_sessions.py --only num      --image TAG@sha256:... > sessions/pathn-num-1.toml
  make_sessions.py --only serve    --arm bf16 --image TAG@sha256:... > ...
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import lzma
import pathlib
import sys

AIPERF = "aiperf==0.14.0"

# The serve flags are the campaign's CURRENT approved set (sub-360's `speed-f3-1`
# session, unchanged through wave-12 and the M<=4 band): the anchor numbers the
# path-N arm is compared against were measured with exactly these, so changing
# one would make the comparison an inter-protocol one.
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

# The baseline flag: it stays ON in both arms — path N was measured against it
# and already beats it, so switching it off would compare against a path the
# deployment does not run.
BASELINE_ENV = "VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1"

AIPERF_COMMON = (
    "--model qwen4-speed --streaming --endpoint-type completions "
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 "
    "--use-server-token-count --random-seed 1234 --ui none --export-level summary"
)

FORM_F1 = """
echo "=== F1 single stream (c=1, 4 requests, isl~1k, osl 512) pass @PASS@ ==="
timeout -k 10 1800 /work/av/bin/aiperf profile \\
@COMMON@ \\
  --concurrency 1 --request-count 4 --isl 1024 --osl 512 --warmup-request-count 2 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:512 \\
  --output-artifact-dir /results/@TAG@-f1-c1-p@PASS@ > /results/@TAG@-f1-c1-p@PASS@.log 2>&1
echo "F1_P@PASS@_RC=$?"
"""

FORM_F2 = """
echo "=== F2a concurrent (c=8, 32 requests, isl~1k, osl 256) pass @PASS@ ==="
timeout -k 10 1800 /work/av/bin/aiperf profile \\
@COMMON@ \\
  --concurrency 8 --request-count 32 --isl 1024 --osl 256 --warmup-request-count 8 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
  --output-artifact-dir /results/@TAG@-f2-c8-p@PASS@ > /results/@TAG@-f2-c8-p@PASS@.log 2>&1
echo "F2A_P@PASS@_RC=$?"

echo "=== F2b concurrent (c=32, 128 requests, isl~1k, osl 256) pass @PASS@ ==="
timeout -k 10 2400 /work/av/bin/aiperf profile \\
@COMMON@ \\
  --concurrency 32 --request-count 128 --isl 1024 --osl 256 --warmup-request-count 32 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
  --output-artifact-dir /results/@TAG@-f2-c32-p@PASS@ > /results/@TAG@-f2-c32-p@PASS@.log 2>&1
echo "F2B_P@PASS@_RC=$?"
"""

FORM_F3 = """
echo "=== F3 prefill (c=1, isl 734003 = 70% of max-model-len, osl<=64, cold) pass @PASS@ ==="
timeout -k 10 3600 /work/av/bin/aiperf profile \\
@COMMON@ \\
  --concurrency 1 --request-count 1 --isl 734003 --isl-stddev 0 --osl 64 \\
  --extra-inputs min_tokens:64 \\
  --output-artifact-dir /results/@TAG@-f3-prefill-p@PASS@ > /results/@TAG@-f3-prefill-p@PASS@.log 2>&1
echo "F3_P@PASS@_RC=$?"
"""

FORM_MODES = {"f1": "interactivity", "f2": "interactivity", "f3": "throughput"}
FORMS = {"f1": FORM_F1, "f2": FORM_F2, "f3": FORM_F3}

SERVE_BLOCK = """
echo "=== vllm serve arm=@ARM@ flag=@FLAG@ mode=@MODE@ (forms @FORMS_NAMES@) ==="
export VLLM_ROCM_DENSE_GEMM_PATH_N=@FLAG@
echo "ROUTING_ENV VLLM_ROCM_DENSE_GEMM_PATH_N=$VLLM_ROCM_DENSE_GEMM_PATH_N @BASELINE_ENV@"
vllm serve "$MODEL" @SERVE@ --performance-mode @MODE@ > /results/serve-@MODE@-flag@FLAG@.log 2>&1 &
SERVE_PID=$!
ok=0
for i in $(seq 1 900); do
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY flag=@FLAG@ mode=@MODE@"; break; fi
  sleep 2
done
echo "SERVE_HEALTH_OK=@MODE@-flag@FLAG@:$ok"
if [ "$ok" = 1 ]; then
  grep -nE "Initializing a V1 LLM engine|GPU KV cache size|Maximum concurrency|Memory after warmup" /results/serve-@MODE@-flag@FLAG@.log | cut -c1-260
  echo "--- path-N routing evidence (the seam's own one-shot lines) ---"
  grep -nE "dense GEMM path N ACTIVE" /results/serve-@MODE@-flag@FLAG@.log | cut -c1-260
  echo "--- cuBLAS/graph capture line (the arm that does NOT route) ---"
  if [ "@FLAG@" = "1" ]; then
    echo "routed_shapes=$(grep -c 'dense GEMM path N ACTIVE' /results/serve-@MODE@-flag@FLAG@.log)"
  else
    echo "routed_shapes=0 (flag 0: the shipped dispatcher, by construction)"
  fi
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-loaded-@MODE@-flag@FLAG@.txt 2>&1

  echo "=== smoke: one greedy completion through /v1/completions ==="
  python3 - <<'SRVEOF'
import json
import urllib.request

body = json.dumps(
    {
        "model": "qwen4-speed",
        "prompt": "The capital of France is",
        "temperature": 0.0,
        "max_tokens": 32,
    }
).encode()
req = urllib.request.Request(
    "http://127.0.0.1:8123/v1/completions",
    data=body,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=300) as r:
    d = json.load(r)
t = d["choices"][0]["text"]
print("SMOKE_GENERATED:", t)
print("SMOKE_OK" if t.strip() else "SMOKE_EMPTY")
SRVEOF
  echo "SMOKE_RC=$?"
@FORMS_BODY@
else
  echo "FATAL: serve (flag=@FLAG@ mode=@MODE@) never became healthy"
  tail -60 /results/serve-@MODE@-flag@FLAG@.log
  FORM_FAILED=1
fi
kill "$SERVE_PID" 2>/dev/null
wait "$SERVE_PID" 2>/dev/null
sleep 15
rocm-smi --showmeminfo vram > /results/vram-after-@MODE@-flag@FLAG@.txt 2>&1
echo "SERVE_STOPPED=@MODE@-flag@FLAG@"
"""

SERVE_TEMPLATE = """\
# Qwen4-35B-A3B SPEED, arm = @ARM@, on the PATH-N wheel (@IMAGE@), TP=2 on
# 2x MI210 (gfx90a). ONE pod, ONE checkpoint, and the two routing arms started
# one after the other with the SAME serve flags and the SAME aiperf seed — the
# only difference is VLLM_ROCM_DENSE_GEMM_PATH_N, which is what makes this an
# A/B rather than an inter-session comparison.
#
# Measured surface: the session-local server INSIDE the pod
# (http://127.0.0.1:8123) — the pod's own serving engine, not a public API.
#
# lock_clocks=false: clocks are not lockable in-session, so rocm-smi snapshots
# are taken before load and after each arm, plus a 5 s sampler for the whole run
# (/results/gpu-sample.txt), so every number carries its conditions.
owner = "aviallon"
gpus = 2
lock_clocks = false
image = "@IMAGE@"
active_deadline_seconds = @DEADLINE@
ttl_seconds_after_finished = 3600
results = true
cpu = "@CPU@"
memory = "@MEMORY@"
shm_size = "16Gi"

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0" }

script = '''
set -uo pipefail
mkdir -p /work /results
MODEL="@MODEL@"
ARM="@ARM@"
echo "=== arm=$ARM model=$MODEL forms=@FORMS_LIST@ tag=@TAG@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent (host_mounts not applied)"; exit 1; }

echo "=== identity (path-N wheel) ==="
python3 -c 'import torch; print("device_count", torch.cuda.device_count()); [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), round(torch.cuda.get_device_properties(i).total_memory/2**30,1), "GiB") for i in range(torch.cuda.device_count())]'
python3 /work/identity.py
echo "checkpoint:"; du -sh "$MODEL"; ls "$MODEL"/*.safetensors | wc -l
sha256sum "$MODEL"/tokenizer_config.json "$MODEL"/tokenization_qwen4.py "$MODEL"/tiktoken.model 2>/dev/null
python3 -c 'import json,os,sys; d=sys.argv[1]; c=json.load(open(os.path.join(d,"config.json"))); print(d, c["max_position_embeddings"])' "$MODEL"
df -h /dev/shm | tail -1

echo "=== GPU clocks/temp BEFORE any GPU work (lock_clocks=false) ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
cat /results/clocks-before.txt

echo "=== aiperf client (@AIPERF@) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install @AIPERF@ >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
tail -2 /results/aiperf-install.log
/work/av/bin/aiperf --version

(
  for i in $(seq 1 3600); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!
echo "SAMPLER_PID=$SAMPLER"

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
@BASELINE_EXPORT@
unset VLLM_LOGGING_LEVEL

FORM_FAILED=0
@SERVE_BLOCKS@
echo "=== GPU clocks/temp AFTER the arms ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after-forms.txt 2>&1
cat /results/clocks-after-forms.txt

echo "=== SUMMARY (parsed from each form's aiperf JSON export) ==="
python3 /work/summarize.py

kill "$SAMPLER" 2>/dev/null
echo "sampler stopped"
echo "=== session files ==="
ls -la /results
echo "=== ARM $ARM DONE (form_failed=$FORM_FAILED) ==="
exit 0
'''"""

NUM_TEMPLATE = """\
# Path-N artifact + seam, numerically: 1x MI210 (gfx90a) on the PATH-N wheel
# (@IMAGE@). No serving, no timing claim — this session answers three questions
# a green test suite does not: does the vendored kernel still compile with the
# image's own hipcc, is the PRODUCTION dispatch arithmetically right at the
# routed shapes, and did path N actually RUN (kernel name in a rocprofv3 trace,
# in both arms).
owner = "aviallon"
gpus = 1
lock_clocks = false
image = "@IMAGE@"
active_deadline_seconds = 5400
ttl_seconds_after_finished = 3600
results = true
cpu = "8"
memory = "32Gi"

script = '''
set -uo pipefail
mkdir -p /work /results
cd /work
echo "=== path-N numerics start $(date -u +%FT%TZ) ==="
export HSA_ENABLE_IPC_MODE_LEGACY=0

python3 -c 'import torch; print("device_count", torch.cuda.device_count()); [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'

echo "=== A. the vendored artifact, unpacked and sha256-checked ==="
echo "@KERNEL_B64@" | base64 -d | xz -d > /work/dense_gemm_bf16.hip
echo "@KERNEL_SHA@  /work/dense_gemm_bf16.hip" | sha256sum -c -
echo "@P_seam@" | base64 -d | xz -d > /work/seam_numerics.py
echo "@P_probe@" | base64 -d | xz -d > /work/probe_once.py
echo "@P_classify@" | base64 -d | xz -d > /work/classify_trace.py
echo "@P_identity@" | base64 -d | xz -d > /work/identity.py
python3 -c 'import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]' \
  /work/seam_numerics.py /work/probe_once.py /work/classify_trace.py /work/identity.py \
  && echo "PAYLOADS_PARSE_OK"

echo "=== A1. identity, in-pod, on the installed package ==="
python3 /work/identity.py 2>&1 | tail -20
echo "IDENTITY_RC=$?"

echo "=== A2. rebuild with the IMAGE's own hipcc, at the campaign's -O3 ==="
hipcc --version 2>&1 | head -2
timeout -k 10 2400 hipcc -x hip --offload-arch=gfx90a -O3 -std=c++17 \
  -o /work/dense_gemm_bf16 /work/dense_gemm_bf16.hip > /results/kernel-build.log 2>&1
echo "BUILD_RC=$?"
tail -5 /results/kernel-build.log
ls -la /work/dense_gemm_bf16 2>/dev/null || echo "FATAL: the vendored kernel did not build"

echo "=== A3. the kernel's OWN self-test, path N (126 cells vs its in-kernel fp64) ==="
timeout -k 10 1800 /work/dense_gemm_bf16 --selftest --path n > /results/selftest-n.log 2>&1
echo "SELFTEST_N_RC=$?"
echo "PASS lines: $(grep -cE "PASS" /results/selftest-n.log)"
grep -E "FAIL|MISMATCH" /results/selftest-n.log | head -5
tail -6 /results/selftest-n.log

echo "=== A4. the split-K fallback (no scratch), the same cells ==="
timeout -k 10 1800 /work/dense_gemm_bf16 --selftest --path n --no-scratch > /results/selftest-n-noscratch.log 2>&1
echo "SELFTEST_N_NOSCRATCH_RC=$?"
echo "PASS lines: $(grep -cE "PASS" /results/selftest-n-noscratch.log)"
grep -E "FAIL|MISMATCH" /results/selftest-n-noscratch.log | head -5

echo "=== B. the PRODUCTION seam: rocm_unquantized_gemm_impl, both arms ==="
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1   # the deployment baseline: ON in both arms
python3 /work/seam_numerics.py > /results/seam-numerics.log 2>&1
echo "SEAM_NUMERICS_RC=$?"
cat /results/seam-numerics.log

echo "=== C. proof of use: rocprofv3 kernel names, both arms ==="
for FLAG in 0 1; do
  echo "--- flag=$FLAG"
  rm -rf /results/prof-flag$FLAG
  mkdir -p /results/prof-flag$FLAG
  VLLM_ROCM_DENSE_GEMM_PATH_N=$FLAG timeout -k 20 3000 rocprofv3 \
    --kernel-trace --output-format csv --output-directory /results/prof-flag$FLAG \
    -- python3 /work/probe_once.py > /results/prof-flag$FLAG.log 2>&1
  echo "ROCPROF_FLAG${FLAG}_RC=$?"
  cat /results/prof-flag$FLAG/*_kernel_trace.csv > /results/prof-flag$FLAG-kernels.csv 2>/dev/null
  echo "path-N kernel names in the trace:"
  grep -oE "dense_gemm_[vmn]_kernel<[^>]*>" /results/prof-flag$FLAG-kernels.csv 2>/dev/null | sort | uniq -c
  python3 /work/classify_trace.py $FLAG
  echo "probe output:"
  tail -6 /results/prof-flag$FLAG.log
done

echo "=== session files ==="
ls -la /results
echo "=== path-N numerics DONE ==="
exit 0
'''"""

HERE = pathlib.Path(__file__).resolve().parent
SESSION_DIR = HERE / "session"
KERNEL = HERE.parents[1] / "csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip"


def blob(path: pathlib.Path) -> str:
    return base64.b64encode(lzma.compress(path.read_bytes(), preset=9)).decode()


def kernel_payload() -> tuple[str, str]:
    """The vendored kernel as xz+base64, plus its sha256.

    Read from the tree, not from the kernel repository: the session must exercise
    the artifact the wheel was built from, and this is the number the image
    build's sha256 gate checks.
    """
    raw = KERNEL.read_bytes()
    return (
        base64.b64encode(lzma.compress(raw, preset=9)).decode(),
        hashlib.sha256(raw).hexdigest(),
    )


def build_num(image: str) -> str:
    b64, sha = kernel_payload()
    out = NUM_TEMPLATE.replace("@IMAGE@", image)
    out = out.replace("@KERNEL_B64@", b64).replace("@KERNEL_SHA@", sha)
    for name in ("seam_numerics", "probe_once", "classify_trace", "identity"):
        out = out.replace(f"@P_{name.split('_')[0]}@", blob(SESSION_DIR / f"{name}.py"))
    return out



def build_coh(model: str, image: str) -> str:
    tpl = (SESSION_DIR / "coh_template.toml.in").read_text()
    out = tpl.replace("@MODEL@", model).replace("@IMAGE@", image)
    out = out.replace("@SERVE@", SERVE_COMMON)
    out = out.replace("@P_coh@", blob(SESSION_DIR / "coherence.py"))
    out = out.replace("@P_cmp@", blob(SESSION_DIR / "coh_compare.py"))
    return out


def render_serve_block(arm: str, mode: str, flag: str, names: str, body: str) -> str:
    return (
        SERVE_BLOCK.replace("@ARM@", arm)
        .replace("@MODE@", mode)
        .replace("@FLAG@", flag)
        .replace("@FORMS_NAMES@", names)
        .replace("@FORMS_BODY@", body)
        .replace("@SERVE@", SERVE_COMMON)
        .replace("@BASELINE_ENV@", BASELINE_ENV)
    )


def build_serve(arm: str, model: str, image: str, forms: list[str], tag: str, args
) -> str:
    serve_blocks = ""
    for mode in ("interactivity", "throughput"):
        mine = [f for f in forms if FORM_MODES[f] == mode]
        if not mine:
            continue
        for flag in ("0", "1"):
            body = ""
            for f in mine:
                for pas in ("1", "2"):
                    body += (
                        FORMS[f]
                        .replace("@COMMON@", AIPERF_COMMON)
                        .replace("@TAG@", f"{tag}-flag{flag}")
                        .replace("@PASS@", pas)
                    )
            serve_blocks += render_serve_block(arm, mode, flag, ",".join(mine), body)
    out = (
        SERVE_TEMPLATE.replace("@ARM@", arm)
        .replace("@MODEL@", model)
        .replace("@IMAGE@", image)
        .replace("@AIPERF@", AIPERF)
        .replace("@TAG@", tag)
        .replace("@DEADLINE@", str(args.deadline))
        .replace("@CPU@", args.cpu)
        .replace("@MEMORY@", args.memory)
        .replace("@FORMS_LIST@", ",".join(forms))
        .replace("@BASELINE_EXPORT@", f"export {BASELINE_ENV}")
        .replace("@SERVE_BLOCKS@", serve_blocks)
    )
    out = out.replace(
        'python3 /work/identity.py',
        'echo "' + blob(SESSION_DIR / "identity.py") + '" | base64 -d | xz -d > /work/identity.py\n'
        "python3 /work/identity.py",
    )
    out = out.replace(
        'python3 /work/summarize.py',
        'echo "' + blob(SESSION_DIR / "summarize.py") + '" | base64 -d | xz -d > /work/summarize.py\n'
        "python3 /work/summarize.py",
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", required=True, choices=["num", "serve", "coh"])
    ap.add_argument("--arm", default="bf16", choices=["bf16", "w4a8"])
    ap.add_argument("--image", required=True, help="TAG@sha256:digest")
    ap.add_argument("--model", default="")
    ap.add_argument("--forms", default="f1,f2,f3")
    ap.add_argument("--tag", default="pathn")
    ap.add_argument("--deadline", default="14400")
    ap.add_argument("--cpu", default="22")
    ap.add_argument("--memory", default="94Gi")
    a = ap.parse_args()

    if a.only == "num":
        sys.stdout.write(build_num(a.image))
        return 0
    if a.only == "coh":
        if not a.model:
            raise SystemExit("--model is required for a coherence session")
        sys.stdout.write(build_coh(a.model, a.image))
        return 0

    if not a.model:
        raise SystemExit("--model is required for a serve session")
    forms = [f.strip() for f in a.forms.split(",") if f.strip()]
    unknown = [f for f in forms if f not in FORMS]
    if unknown:
        raise SystemExit(f"unknown form(s): {unknown}")
    sys.stdout.write(build_serve(a.arm, a.model, a.image, forms, f"{a.tag}-{a.arm}", a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
