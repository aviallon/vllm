import ast, pathlib
base = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep/tools/rebase-prep/evidence/merge-exec")
work = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep/tests/utils_/test_numa_utils.py")
osrc=(base/"numa-test-ours.py").read_text(); tsrc=(base/"numa-test-theirs.py").read_text()
otree=ast.parse(osrc); ttree=ast.parse(tsrc)
ol=osrc.splitlines()
def funcnodes(t): return {n.name:n for n in t.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
on=funcnodes(otree); tn=set(funcnodes(ttree))
uniq=sorted(set(on)-tn)
blocks=[]
for n in uniq:
    node=on[n]; start=node.lineno
    if node.decorator_list: start=min(d.lineno for d in node.decorator_list)
    blocks.append("\n".join(ol[start-1:node.end_lineno]))
# campaign-unique module-level assignments (e.g. _TP4_DP2_NODES)
tassign={tg.id for n in ttree.body if isinstance(n,ast.Assign) for tg in n.targets if isinstance(tg,ast.Name)}
consts=[]
for n in otree.body:
    if isinstance(n,ast.Assign):
        names=[tg.id for tg in n.targets if isinstance(tg,ast.Name)]
        if any(nm not in tassign for nm in names) and any(nm.isupper() or nm.startswith("_TP4") for nm in names):
            consts.append("\n".join(ol[n.lineno-1:n.end_lineno]))
merged=tsrc.rstrip()+"\n\n\n"+"\n\n\n".join(consts+blocks)+"\n"
ast.parse(merged)
assert "<<<<<<<" not in merged and ">>>>>>>" not in merged
work.write_text(merged)
print("Wrote", work, "lines:", len(merged.splitlines()))
print("consts:", [c.split('=')[0].strip() for c in consts])
print("appended funcs:", uniq)
print("parses OK, no markers")