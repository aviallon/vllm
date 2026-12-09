import ast, pathlib
base = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep/tools/rebase-prep/evidence/merge-exec")
work = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep/tests/kernels/mhc/test_mhc_kernels.py")
osrc=(base/"mhc-test-ours.py").read_text()
tsrc=(base/"mhc-test-theirs.py").read_text()
otree=ast.parse(osrc)
olines=osrc.splitlines()
def spans(tree):
    return {n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
onodes=spans(otree); tnames=set(spans(ast.parse(tsrc)))
uniq=sorted(set(onodes)-tnames)
# Extract campaign-unique function source incl decorators
blocks=[]
for n in uniq:
    node=onodes[n]
    start=node.lineno
    if node.decorator_list:
        start=min(d.lineno for d in node.decorator_list)
    blocks.append("\n".join(olines[start-1:node.end_lineno]))
# Start from upstream base
merged=tsrc
# 1. add ast + Path imports after the SPDX/header docstring, before 'from functools import partial'
merged=merged.replace("from functools import partial\n",
                      "import ast\nfrom functools import partial\nfrom pathlib import Path\n",1)
# 2. add HAS_MHC_FUSED_SEAM_NORM to the mhc_layers import block
merged=merged.replace("    HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM,\n",
                      "    HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM,\n    HAS_MHC_FUSED_SEAM_NORM,\n",1)
# 3. append campaign-unique tests
merged=merged.rstrip()+"\n\n\n"+"\n\n\n".join(blocks)+"\n"
# validate parses
ast.parse(merged)
work.write_text(merged)
print("Wrote", work, "lines:", len(merged.splitlines()))
print("Appended campaign-unique:", uniq)
# quick free-name sanity: ensure no conflict markers remain
assert "<<<<<<<" not in merged and ">>>>>>>" not in merged
print("No conflict markers; parses OK")