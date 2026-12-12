set -uo pipefail
cd /work
mkdir -p /results
command -v hipcc >/dev/null 2>&1 || { echo "FATAL: no hipcc in the image"; exit 1; }
hipcc --version 2>&1 | head -2
echo "=== sources ==="
# the base64 goes to a FILE first: `base64 -d | gunzip > f <<EOF` would attach the
# heredoc to gunzip, not to base64, and silently decode nothing.
cat > kernel.b64 <<'B64KERNEL'
__KERNEL_B64__
B64KERNEL
base64 -d kernel.b64 | gunzip > dense_gemm_bf16_gfx90a_kernel.hip
cat > gate0.b64 <<'B64GATE0'
__GATE0_B64__
B64GATE0
base64 -d gate0.b64 | gunzip > gate0.hip
wc -c dense_gemm_bf16_gfx90a_kernel.hip gate0.hip
sha256sum dense_gemm_bf16_gfx90a_kernel.hip gate0.hip
cp dense_gemm_bf16_gfx90a_kernel.hip gate0.hip /results/
grep -q 'int main' gate0.hip || { echo "FATAL: the decoded source is empty"; exit 1; }

echo "=== build ==="
timeout -k 30 1800 hipcc -x hip --offload-arch=gfx90a -O3 -std=c++17 gate0.hip -o gate0 \
  > build.log 2>&1
rc=$?
tail -20 build.log
[ $rc -eq 0 ] || { echo "FATAL: build failed (rc=$rc)"; cp build.log /results/; exit 1; }
echo "build ok: $(ls -l gate0 | awk '{print $5}') bytes"
cp build.log gate0 /results/

if [ "${GATE0_STAGES:-all}" = mfma ]; then
  echo "=== MFMA issue rate: int8 vs bf16, no memory at all ==="
  timeout -k 30 600 ./gate0 --mfma-rate > /results/mfma-rate.csv 2>&1
  cat /results/mfma-rate.csv
  echo "=== step width ==="
  timeout -k 30 600 ./gate0 --stepwidth > /results/stepwidth.csv 2>&1
  cat /results/stepwidth.csv
  exit 0
fi

echo "=== static budget of the new instantiations (VGPR/LDS decide occupancy) ==="
timeout 300 ./gate0 --kernels0 2>&1 | tee /results/kernels0.log | tail -12

echo "=== qcheck: is every arm its own exact int64 product? ==="
timeout -k 30 1800 ./gate0 --qcheck --n 1,3,8 --shapes all \
  > /results/qcheck.log 2>&1
echo "qcheck rc=$? fails=$(grep -c ',FAIL$' /results/qcheck.log || true)"
grep -E ',(N|I|Q),' /results/qcheck.log | awk -F, '{if ($12=="FAIL") f[$6]++; else p[$6]++} END {for (k in p) print "PASS arm=" k ": " p[k]; for (k in f) print "FAIL arm=" k ": " f[k]}'

echo "=== step width: same step count, half the bytes per load ==="
timeout -k 30 600 ./gate0 --stepwidth > /results/stepwidth.csv 2>&1
cat /results/stepwidth.csv

echo "=== gate0: plan sweep, three arms, n = 1..8 ==="
timeout -k 30 5400 ./gate0 --gate0 --n 1,2,3,4,5,6,7,8 --shapes all \
  > /results/gate0.csv 2> /results/gate0.err
echo "gate0 rc=$? rows=$(wc -l < /results/gate0.csv)"
tail -3 /results/gate0.err
echo "=== per-(shape,n) best, ms/step over the step's dispatches ==="
python3 - <<'PYEOF'
import collections
best = collections.defaultdict(dict)
per_step = {}
for line in open('/results/gate0.csv'):
    f = line.strip().split(',')
    if f[0] == 'BEST':
        _, name, M, K, n, arm, mt, u, nks, us, gbs, ps = f
        best[(name, int(n))][arm] = (float(us), (mt, u, nks))
        per_step[name] = int(ps)
# the 11 families the dispatcher routes (layers/utils.py _PATH_N_SHAPES)
ROUTED = set(''
    'hc.inject hc.up mlp.gate shared_expert_gate '
    'shared_expert.gate_up shared_expert.down gdn.in_proj_qkvz '
    'gdn.in_proj_ba out_proj qsa.qkv_proj qsa.index_qk_proj'.split())
print('shape,n,N_us,I_us,Q_us,I_vs_N,Q_vs_N,Q_plan,I_plan,N_plan,routed')
for (name, n), d in sorted(best.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    if 'N' not in d:
        continue
    N, I, Q = d['N'][0], d.get('I', (float('nan'),))[0], d.get('Q', (float('nan'),))[0]
    print('%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%s,%s,%s,%d' % (
        name, n, N, I, Q, N / I, N / Q,
        '/'.join(map(str, d['Q'][1])), '/'.join(map(str, d.get('I', (0, (0, 0, 0)))[1])),
        '/'.join(map(str, d['N'][1])), 1 if name in ROUTED else 0))
for label, sel in (('routed 11', lambda x: x in ROUTED), ('all 14', lambda x: True)):
    for n in (1, 8):
        tot = dict.fromkeys('NIQ', 0.0)
        for (name, nn), d in best.items():
            if nn != n or name not in per_step:
                continue
            if not sel(name):
                continue
            for a in tot:
                if a in d:
                    tot[a] += d[a][0] * per_step[name] / 1000.0
        print('%s n=%d ms/step: N=%.3f I=%.3f Q=%.3f  (Q vs N %+.1f%%, I vs N %+.1f%%)' % (
            label, n, tot['N'], tot['I'], tot['Q'],
            100.0 * (tot['Q'] / tot['N'] - 1.0), 100.0 * (tot['I'] / tot['N'] - 1.0)))
PYEOF
