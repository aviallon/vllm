#!/usr/bin/env bash
# Session 1 (1 GPU): the FUSE-CHAIN kernel gates.
#
# Rebuilds the vendored kernel with the image's own hipcc, then asks the two
# questions the serving numbers cannot:
#   * does the fp32 arm still pass the external fp64 reference (nothing broken)?
#   * is the bf16 arm BIT-IDENTICAL to it where it must be (x_q, x_scale) and
#     within one bf16 ulp where the atomic order may differ (out)?
# plus the launch-count structure: per-stage graph timings for the triad path
# and for the fused prep.
#
# Payloads (embedded by make_sessions.py): moe_w4a8.hip, verify_numeric_bf16.py.
set -uo pipefail
mkdir -p /work /results
cd /work || exit 1
export HSA_ENABLE_IPC_MODE_LEGACY=0

echo "=== identity ==="
# The kernel source comes from the node's payload dir (hostPath /payload): the
# .hip is 300 KB and an embedded base64 would push the session body within a few
# KB of the 128 KiB argv cap. Staged by tools/w4a8-fuse-chain/make_sessions.py
# --stage, sha256-checked below against the tree's own vendored copy.
cp /payload/moe_w4a8.hip /work/moe_w4a8.hip
date -u +%FT%TZ
python3 -c 'import torch;print("device_count",torch.cuda.device_count());
[print(i,torch.cuda.get_device_properties(i).name,getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'
sha256sum moe_w4a8.hip | tee /results/hip-sha.txt
sha256sum verify_numeric_bf16.py | tee /results/tool-sha.txt
HERE_SHA="$(cut -d' ' -f1 /results/hip-sha.txt)"
echo "EXPECTED_SHA=@HIP_SHA@"

echo "=== A. rebuild the vendored kernel with the image's own hipcc ==="
hipcc --version 2>&1 | head -2
timeout -k 10 2400 hipcc -x hip --offload-arch=gfx90a -O3 -std=c++17 -o moe_m1 \
  moe_w4a8.hip > build.log 2>&1
BRC=$?
echo "BUILD_RC=$BRC"
if [ "$BRC" != 0 ]; then tail -40 build.log; echo "FATAL: harness build failed"; exit 1; fi

echo "=== B. clocks (the point is agreement across arms, not trend) ==="
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4

run() {  # run <tag> <extra args...>
  local tag="$1"; shift
  echo "===== $tag: $* ====="
  ./moe_m1 --experts 256 --topk 8 --hidden 2048 --inter 256 --wlayout v5 --wpad 512 \
    --checksum off --dump-router "$tag" --dump-mid "$tag" --dump-out "$tag.out" \
    "$@" > "$tag.log" 2>&1
  echo "RUN_${tag}_RC=$?"
  grep -E "^gemv|^align|^prep|^ab-casts|^schedule:|^output:|^  bf16|^RESULT|^dump-out" "$tag.log" | head -14
}

echo "=== C. the shipped fp32 arm (control: the fp64 gate must still PASS) ==="
run ctl.M1 --tokens 1
python3 verify_numeric_bf16.py ctl.M1 --rel-tol 1e-4 > verify.ctl.M1.log 2>&1
echo "VERIFY_CTL_M1_RC=$?"
grep -E "^(G[0-9]|VERDICT|I1)" verify.ctl.M1.log | head -12

echo "=== D. W1+W2 arm: bf16 in, bf16 out, lean prep, exact A/B ==="
run fus.M1 --tokens 1 --act-dtype bf16 --out-dtype bf16 --x-round bf16 \
  --prep-fast on --ab-casts on
python3 verify_numeric_bf16.py fus.M1 --rel-tol 1e-4 --x-round bf16 > verify.fus.M1.log 2>&1
echo "VERIFY_FUS_M1_RC=$?"
grep -E "^(G[0-9]|VERDICT|I1)" verify.fus.M1.log | head -12

echo "=== E. M=8 control (the GEMM band must not move) ==="
run ctl.M8 --tokens 8
python3 verify_numeric_bf16.py ctl.M8 --rel-tol 1e-4 > verify.ctl.M8.log 2>&1
echo "VERIFY_CTL_M8_RC=$?"
grep -E "^(G[0-9]|VERDICT)" verify.ctl.M8.log | head -12
# NOTE: M=8 runs the GEMM band, so --out-dtype bf16 is refused BY DESIGN (the
# bf16 output is the GEMV's epilogue). The bf16-input half still applies:
run fus.M8 --tokens 8 --act-dtype bf16 --x-round bf16 --ab-casts on
python3 verify_numeric_bf16.py fus.M8 --rel-tol 1e-4 --x-round bf16 > verify.fus.M8.log 2>&1
echo "VERIFY_FUS_M8_RC=$?"
grep -E "^(G[0-9]|VERDICT)" verify.fus.M8.log | head -12

echo "=== F. launch structure: per-stage graph timings of the whole layer (M=1) ==="
# The pre-wave baseline is the same file built with the four-stage align and the
# separate quantizer (-DMOE_PLUMB_FUSED=0 -DMOE_PREP_FUSED=0), i.e. exactly the
# path the wrapper ran before this wave.
timeout -k 10 2400 hipcc -x hip --offload-arch=gfx90a -O3 -std=c++17 \
  -DMOE_PLUMB_FUSED=0 -DMOE_PREP_FUSED=0 -o moe_triad moe_w4a8.hip > build_triad.log 2>&1
echo "TRIAD_BUILD_RC=$?"
for b in moe_triad moe_m1; do
  echo "---- $b: fp32 arm ----"
  ./$b --experts 256 --topk 8 --hidden 2048 --inter 256 --tokens 1 \
    --wlayout v5 --wpad 512 --checksum off --bench-graph --bench-graph-reps 300 \
    --bench-graph-stages 2>&1 | grep -E "GRAPH reps|^stage" | head -10
  echo "---- $b: bf16/prep-fast arm ----"
  ./$b --experts 256 --topk 8 --hidden 2048 --inter 256 --tokens 1 \
    --wlayout v5 --wpad 512 --checksum off --act-dtype bf16 --x-round bf16 \
    --prep-fast on --bench-graph --bench-graph-reps 300 --bench-graph-stages \
    2>&1 | grep -E "GRAPH reps|^stage" | head -10
done

echo "=== G. clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
cp -f *.log /results/ 2>/dev/null
echo "=== KERNEL GATE SESSION END ==="
