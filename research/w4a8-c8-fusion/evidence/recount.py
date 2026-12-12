"""Re-divide the c=8 step analysis by the COUNTED steps, not the analyzer's guess.

`analyze_step.py --steps 30` sizes its window from the traced MEAN ITL and then
divides every per-step figure by 30. The window actually holds 36.4 decode steps:
`topkGating` is one launch per MoE op call and there is one MoE op call per MoE
layer (40), so 1456 launches / 40 = 36.4. Everything below is that division, so
the per-layer kernels land on integers.
"""

from __future__ import annotations

import re
import sys

STEPS = 36.4
GUESS = 30.0

BUCKET = re.compile(r"^(\S[^\s]*)\s+(\d+\.\d+)\s+(\d+\.\d+)%\s+(\d+\.\d+)\s+(\d+\.\d+)%\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(.*)$")


def main(path: str) -> int:
    lines = open(path).read().splitlines()
    bucket_start = next(i for i, l in enumerate(lines) if l.startswith("bucket"))
    kernel_start = next(i for i, l in enumerate(lines)
                        if l.strip().startswith("ms/step") and "n/step" in l)

    print(f"# {path}")
    print(f"# divisor: {STEPS} decode steps (1456 topkGating / 40 MoE layers);"
          f" the analyzer used {GUESS}\n")
    print("## buckets")
    print(f"{'bucket':<20} {'ms/step':>9} {'%':>6} {'n/step':>8} | "
          f"{'printed ms':>10} {'printed n':>9}")
    tot_ms = tot_n = 0.0
    for line in lines[bucket_start + 1:kernel_start]:
        m = BUCKET.match(line.strip())
        if not m:
            continue
        name = m.group(1)
        ms, n = float(m.group(2)), float(m.group(4))
        pct = float(m.group(3))
        tot_ms += ms
        tot_n += n
        print(f"{name:<20} {ms * GUESS / STEPS:9.3f} {pct:5.1f}% "
              f"{n * GUESS / STEPS:8.1f} | {ms:10.3f} {n:9.1f}")
    print(f"{'TOTAL':<20} {tot_ms * GUESS / STEPS:9.3f} {'100.0':>6} "
          f"{tot_n * GUESS / STEPS:8.1f} | {tot_ms:10.3f} {tot_n:9.1f}")

    print("\n## per kernel (n/step >= 1.5)")
    print(f"{'ms/step':>9} {'n/step':>8}  kernel")
    rows = []
    for line in lines[kernel_start + 1:]:
        m = re.match(r"^\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(.*)$", line)
        if not m:
            continue
        ms, n = float(m.group(1)), float(m.group(2))
        rows.append((ms * GUESS / STEPS, n * GUESS / STEPS, m.group(3)))
    for ms, n, k in sorted(rows, key=lambda r: -r[0]):
        if n >= 1.5:
            print(f"{ms:9.3f} {n:8.1f}  {k[:96]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "step-c8.txt"))
