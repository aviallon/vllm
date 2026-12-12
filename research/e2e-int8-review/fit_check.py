"""Robustness check of the dispatch report's two-term fit on its own table.

The report fits, calls-weighted over the 11 launch geometries,
``t = 6.83 us + bytes / 877 GB/s`` (r2 0.918) and reads the intercept as
"55 % paid per launch". The 11 rows come from research/w4a8-c8-dispatch/occ-c8.txt.
"""

# family, calls/step, us, MB, workgroups
ROWS = [
    ("hc.inject", 80.0, 13.38, 4.46, 68),
    ("gdn.in_proj_qkvz", 30.0, 33.22, 25.17, 192),
    ("gdn.out_proj", 40.0, 21.57, 8.39, 256),
    ("hc.up", 81.0, 10.62, 4.19, 256),
    ("shared_expert.gate_up", 40.0, 9.52, 2.10, 64),
    ("mlp.gate", 40.0, 8.68, 1.05, 64),
    ("qsa.qkv_proj", 10.0, 27.99, 18.87, 288),
    ("shared_expert_gate", 40.0, 6.37, 0.004, 1),
    ("shared_expert.down", 40.0, 4.40, 1.05, 128),
    ("gdn.in_proj_b_a", 30.0, 5.72, 0.13, 16),
    ("qsa.index_qk_proj", 10.0, 8.81, 2.62, 80),
]


def wls(pts: list[tuple[float, float]], w: list[float]) -> tuple[float, float, float]:
    n = len(pts)
    sw = sum(w)
    sx = sum(w[i] * pts[i][0] for i in range(n))
    sy = sum(w[i] * pts[i][1] for i in range(n))
    sxx = sum(w[i] * pts[i][0] ** 2 for i in range(n))
    sxy = sum(w[i] * pts[i][0] * pts[i][1] for i in range(n))
    b = (sxy - sx * sy / sw) / (sxx - sx * sx / sw)
    a = (sy - b * sx) / sw
    ss_res = sum(w[i] * (pts[i][1] - a - b * pts[i][0]) ** 2 for i in range(n))
    ss_tot = sum(w[i] * (pts[i][1] - sy / sw) ** 2 for i in range(n))
    return a, b, 1 - ss_res / ss_tot


us = [r[2] for r in ROWS]
mb = [r[3] for r in ROWS]
calls = [r[1] for r in ROWS]

for label, w in (("calls-weighted", calls), ("unweighted", [1.0] * 11)):
    a, b, r2 = wls(list(zip(mb, us, strict=True)), w)
    print(f"{label:15s} t = {a:6.2f} us + MB / {1e3 / b:7.1f} GB/s   r2 = {r2:.3f}")

# Per-family rate once the report's own intercept is taken out.
print("\nper-family rate after the 6.83 us intercept (MB / (us - 6.83)):")
tot_fixed = tot_bytes = 0.0
for name, n, t, m, wg in ROWS:
    rate = m / (t - 6.83) * 1e3 if t > 6.83 else float("inf")
    tot_fixed += n * 6.83
    tot_bytes += n * m
    print(
        f"  {name:24s} wg={wg:4d}  t={t:6.2f}  MB={m:6.3f}  "
        f"{min(rate, 99999):8.0f} GB/s  share of the call that is the intercept: "
        f"{100 * 6.83 / t:3.0f} %"
    )
tot_time = sum(n * t for n, t in zip(calls, us, strict=True))
print(
    f"\nfixed term {tot_fixed / 1e3:.3f} ms/step of {tot_time / 1e3:.3f} "
    f"({100 * tot_fixed / tot_time:.1f} %); bytes term "
    f"{(tot_time - tot_fixed) / 1e3:.3f} ms"
)

# The same split under a per-geometry memory latency model: a call pays
# ~one round trip before its stream and then streams at the probe's bw@G.
bw_at_g = {
    "hc.inject": 684,
    "gdn.in_proj_qkvz": 1366,
    "gdn.out_proj": 1439,
    "hc.up": 1439,
    "shared_expert.gate_up": 645,
    "mlp.gate": 645,
    "qsa.qkv_proj": 1446,
    "shared_expert_gate": 10,
    "shared_expert.down": 1125,
    "gdn.in_proj_b_a": 158,
    "qsa.index_qk_proj": 801,
}
print("\nwhat each call would cost as bytes at its own grid's pure-read rate:")
resid = 0.0
for name, n, t, m, _ in ROWS:
    stream = m / bw_at_g[name] * 1e3
    resid += n * (t - stream)
    print(
        f"  {name:24s} stream {stream:6.2f} us of {t:6.2f}  -> rest {t - stream:6.2f}"
    )
print(
    f"sum of (call - bytes at bw@G) = {resid / 1e3:.3f} ms/step "
    f"({100 * resid / tot_time:.1f} % of the bucket)"
)
