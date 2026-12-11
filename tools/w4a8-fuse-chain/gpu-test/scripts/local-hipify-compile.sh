set -u
# Local, GPU-less compile of exactly what the wheel compiles: hipify the MoE
# sources the way vllm's CMake does, build the TU for gfx90a with the image's own
# hipcc, and keep the object, the ISA and the resource report on disk.
OUT=/out
mkdir -p "$OUT"
rm -rf "$OUT/build"; mkdir -p "$OUT/build"
cd /repo
python3 cmake/hipify.py -p /repo/csrc -o "$OUT/build/csrc" csrc/moe/topk_softmax_kernels.cu > "$OUT/hipify.log" 2>&1
echo "HIPIFY_RC=$?"

TI=/usr/local/lib/python3.12/dist-packages/torch/include
cd /tmp
hipcc -x hip --offload-arch=gfx90a -O3 -std=c++17 -DUSE_ROCM \
  -I"$OUT/build/csrc" -I$TI -I$TI/torch/csrc/api/include \
  -Xclang -Rpass-analysis=kernel-resource-usage -fno-color-diagnostics \
  -c "$OUT/build/csrc/moe/topk_softmax_kernels.hip" -o "$OUT/topk_rocm.o" > "$OUT/cc.log" 2>&1
echo "COMPILE_RC=$?  errors=$(grep -c 'error:' "$OUT/cc.log")"

hipcc -x hip --offload-arch=gfx90a -O3 -std=c++17 -DUSE_ROCM \
  -I"$OUT/build/csrc" -I$TI -I$TI/torch/csrc/api/include \
  -S "$OUT/build/csrc/moe/topk_softmax_kernels.hip" -o "$OUT/topk.s" > "$OUT/s.log" 2>&1
echo "ASM_RC=$?  lines=$(wc -l < "$OUT/topk.s" 2>/dev/null || echo 0)"

python3 - "$OUT" <<'PY'
import re, sys
out = sys.argv[1]
txt = open(f"{out}/cc.log").read()
pat = re.compile(r'Function Name: (\S+)\n.*?VGPRs: (\d+)', re.S)
rows = []
for name, vgpr in pat.findall(txt):
    if 'topkGating' not in name:
        continue
    if 'Li256' not in name:
        continue
    m = re.match(r'_ZN4vllm3moe10topkGatingILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E(\w+?)LNS0_11ScoringFuncE(\d+)ELb(\d)ELb(\d)EEE', name)
    tag = m.group(0) if m else name[:60]
    rows.append((int(vgpr), name))
for vgpr, name in sorted(rows):
    print(f"VGPR={vgpr:>4} {name[:120]}")
PY
