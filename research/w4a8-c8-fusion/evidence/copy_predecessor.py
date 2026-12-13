"""Who launches the `__amd_rocclr_copyBuffer` events of a c=8 decode step?

A kernel census names the kernel and nothing else. What names it is its
PREDECESSOR: the copy that trails the last kernel of the MoE op, once per layer,
is the MoE write-back (`TopKWeightAndReduceNoOP.apply` ->
`output.copy_(fused_expert_output)`), not an activation copy of the projection.

Prints, per copyBuffer event, the name of the kernel that ended most recently
before it started, and the distribution of those predecessors.
"""

from __future__ import annotations

import collections
import csv
import sys

COPY = "__amd_rocclr_copyBuffer"


def main(path: str) -> int:
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for e in r:
            try:
                st = int(e["Start_Timestamp"])
                en = int(e["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append((st, en, e["Kernel_Name"], e.get("Stream_Id")))
    rows.sort()
    print(f"{len(rows)} events")

    copies = [(st, en, nm, sd) for st, en, nm, sd in rows if COPY in nm]
    print(f"{len(copies)} copyBuffer events")
    if not copies:
        return 0

    # For each copy, the kernel with the largest end <= copy.start.
    pred = collections.Counter()
    durs = collections.Counter()
    j = 0
    ends = [r[1] for r in rows]
    import bisect

    for st, en, nm, sd in copies:
        i = bisect.bisect_right(ends, st) - 1
        # walk back past the copy itself and past other copies
        while i >= 0 and (rows[i][2] == nm or "copyBuffer" in rows[i][2]):
            i -= 1
        name = rows[i][2] if i >= 0 else "<none>"
        pred[name] += 1
        durs[name] += en - st

    print()
    print(f"{'n':>5} {'us_total':>9} {'us/call':>8}  predecessor of the copy")
    for name, n in pred.most_common(20):
        print(f"{n:5d} {durs[name] / 1e3:9.1f} {durs[name] / n / 1e3:8.2f}  {name[:86]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "pctl-6848.csv"))
