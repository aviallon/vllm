import collections
import csv
import os

CSV = os.path.join(os.path.dirname(__file__), "results/prof-w4a8/serve-w4a8_kernel_trace.csv")
GAP_NS = 10 * 10**9
STEPS = 510  # 2 requests x (256 completion tokens - the prefill step)

rows = []
with open(CSV, newline="", encoding="utf-8", errors="replace") as fh:
    for r in csv.DictReader(fh):
        try:
            s = int(r["Start_Timestamp"])
            e = int(r["End_Timestamp"])
        except (TypeError, ValueError, KeyError):
            continue
        rows.append((s, e - s, r["Kernel_Name"]))
print("DISPATCHES", len(rows))

rows.sort(key=lambda r: r[0])
segs, cur, last_end = [], [], None
for s, d, n in rows:
    if last_end is not None and s - last_end >= GAP_NS:
        segs.append(cur)
        cur = []
    cur.append((s, d, n))
    last_end = max(last_end or 0, s + d)
if cur:
    segs.append(cur)
print("SEGMENTS", len(segs), [len(s) for s in segs])

seg = segs[-2]  # A2_c1heavy
tot = collections.Counter()
cnt = collections.Counter()
for _, d, n in seg:
    tot[n] += d
    cnt[n] += 1
all_us = sum(tot.values()) / 1000.0
span = (max(s + d for s, d, _ in seg) - min(s for s, _, _ in seg)) / 1e9
print(f"\nA2: dispatches={len(seg)} kernel_us={all_us:.1f} "
      f"per_step_us={all_us / STEPS:.1f} span_s={span:.3f}")
print(f"distinct kernels={len(tot)} calls/step={sum(cnt.values()) / STEPS:.1f}")

print(f"\n{'calls/step':>10} {'us/step':>9} {'us/call':>8}  kernel")
for n, d in tot.most_common(70):
    print(f"{cnt[n] / STEPS:>10.2f} {d / 1000 / STEPS:>9.2f} {d / cnt[n] / 1000:>8.2f}  {n[:105]}")
