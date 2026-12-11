"""Compare the two arms' greedy outputs, token for token."""

import json

a = json.load(open("/results/coh-flag0.json"))
b = json.load(open("/results/coh-flag1.json"))
same = 0
for p in a:
    if a[p] == b[p]:
        same += 1
        print("IDENTICAL:", p[:50])
    else:
        print("DIFFERS  :", p[:50])
        print("   anchor:", a[p][:200])
        print("   pathN :", b[p][:200])
print(f"VERDICT: {same}/{len(a)} prompts identical between the arms")
