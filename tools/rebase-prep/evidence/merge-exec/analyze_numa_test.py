import ast, pathlib
base = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep/tools/rebase-prep/evidence/merge-exec")
def top(src):
    return {n.name:(n.lineno,n.end_lineno) for n in ast.parse(src).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
osrc=(base/"numa-test-ours.py").read_text(); tsrc=(base/"numa-test-theirs.py").read_text()
ours=top(osrc); theirs=top(tsrc)
print("ONLY OURS:", sorted(set(ours)-set(theirs)))
print("ONLY THEIRS:", sorted(set(theirs)-set(ours)))
both=sorted(set(ours)&set(theirs))
ol=osrc.splitlines(); tl=tsrc.splitlines()
changed=[n for n in both if "\n".join(ol[ours[n][0]-1:ours[n][1]])!="\n".join(tl[theirs[n][0]-1:theirs[n][1]])]
print("SHARED:", len(both), "CHANGED:", changed)
# module-level (non-def) lines differences: imports etc
print("--- ours head ---"); print("\n".join(ol[:40]))