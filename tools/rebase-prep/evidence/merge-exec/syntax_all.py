import py_compile, pathlib, concurrent.futures as cf
root = pathlib.Path("/home/aviallon/Programing/Pro/vllm-meta/vllm-rebase-prep")
files = [l.strip() for l in (root/"tools/rebase-prep/evidence/merge-exec/staged-py.txt").read_text().splitlines() if l.strip()]
def chk(f):
    p=root/f
    if not p.exists(): return (f,"MISSING")
    try:
        py_compile.compile(str(p), doraise=True)
        return None
    except Exception as e:
        return (f, str(e).replace(str(root)+"/","")[:400])
bad=[]
with cf.ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(chk, files):
        if r: bad.append(r)
print(f"checked {len(files)} staged .py files; failures: {len(bad)}")
for f,e in bad[:60]:
    print("FAIL:", f, "::", e)