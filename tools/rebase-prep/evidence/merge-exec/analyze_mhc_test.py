import ast, pathlib
base = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep/tools/rebase-prep/evidence/merge-exec")
def top(src):
    tree = ast.parse(src)
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = (n.lineno, n.end_lineno)
    return out
ours = top((base/"mhc-test-ours.py").read_text())
theirs = top((base/"mhc-test-theirs.py").read_text())
only_ours = sorted(set(ours)-set(theirs))
only_theirs = sorted(set(theirs)-set(ours))
both = sorted(set(ours)&set(theirs))
print("ONLY OURS (campaign-unique):", len(only_ours))
for n in only_ours: print("  ", n)
print("ONLY THEIRS (upstream-unique):", len(only_theirs))
for n in only_theirs: print("  ", n)
print("BOTH:", len(both))
osrc=(base/"mhc-test-ours.py").read_text().splitlines()
tsrc=(base/"mhc-test-theirs.py").read_text().splitlines()
changed=[]
for n in both:
    ol,oe=ours[n]; tl,te=theirs[n]
    ob="\n".join(osrc[ol-1:oe]); tb="\n".join(tsrc[tl-1:te])
    if ob!=tb: changed.append(n)
print("SHARED but CHANGED:", len(changed))
for n in changed: print("  ", n)