import ast, pathlib
base = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep/tools/rebase-prep/evidence/merge-exec")
osrc=(base/"mhc-test-ours.py").read_text()
tsrc=(base/"mhc-test-theirs.py").read_text()
otree=ast.parse(osrc); ttree=ast.parse(tsrc)
olines=osrc.splitlines(); tlines=tsrc.splitlines()
def spans(tree):
    return {n.name:(n.lineno,n.end_lineno) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
os_=spans(otree); ts_=spans(ttree)
uniq=sorted(set(os_)-set(ts_))
# Extract campaign-unique function source (with decorators)
for n in uniq:
    l,e=os_[n]
    # find decorator start
    node=[x for x in otree.body if getattr(x,'name',None)==n][0]
    start=node.lineno
    if node.decorator_list:
        start=min(d.lineno for d in node.decorator_list)
    print(f"===== {n} (lines {start}-{e}) =====")
    print("\n".join(olines[start-1:e]))
    print()