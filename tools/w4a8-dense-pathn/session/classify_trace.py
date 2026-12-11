"""Classify the GEMM dispatches of one rocprofv3 kernel trace.

Answering "which GEMM kernel ran" — not "did the server answer". The three
possible answers are the kernel this campaign adds, the hipBLASLt/Tensile
solution the shipped dispatcher falls through to, and everything else (element-
wise, reductions, attention), which is counted but not named.
"""

import collections
import csv
import os
import sys

flag = sys.argv[1]
path = f"/results/prof-flag{flag}-kernels.csv"

if not os.path.exists(path) or os.path.getsize(path) == 0:
    print("  NO_TRACE_FILE", path)
    sys.exit(0)

rows = collections.Counter()
with open(path, newline="") as fh:
    reader = csv.DictReader(fh)
    key = None
    for name in reader.fieldnames or []:
        low = name.lower()
        if "kernel" in low and "name" in low:
            key = name
            break
    if key is None:
        print("  UNPARSABLE_HEADER", reader.fieldnames)
        sys.exit(0)
    for r in reader:
        rows[(r.get(key) or "?").strip()] += 1

pathn = collections.Counter()
blas = collections.Counter()
tgemm = collections.Counter()
other = collections.Counter()
for name, n in rows.items():
    if name.startswith("dense_gemm_"):
        pathn[name] += n
    elif name.startswith("Cijk_") or "Tensile" in name or "hipblaslt" in name.lower():
        blas[name] += n
    elif "tgemm" in name.lower() or "aiter" in name.lower():
        tgemm[name] += n
    else:
        other[name] += n

print("  PATH_N   :", sum(pathn.values()), dict(pathn))
print("  HIPBLASLT:", sum(blas.values()), dict(list(blas.items())[:3]))
print("  TGEMM    :", sum(tgemm.values()), dict(list(tgemm.items())[:3]))
print("  OTHER    :", sum(other.values()), "of", len(other), "distinct kernels")
for name, n in other.most_common(6):
    print("      %5d %s" % (n, name[:100]))
