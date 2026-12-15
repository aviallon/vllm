"""Static missing-import scan over the files the 13 features changed.

A feature authored on the v0.31 campaign lineage and cherry-picked onto the
v0.35.0 tree can import a module that the new base never had (upstream renamed or
removed it). The import is not a build error -- nothing compiles it -- and unit
tests that do not import that file will not see it either. This scan resolves
every `vllm.*` import of the touched files against the tree's own file list.

Usage: missing_imports.py <repo> <base-rev> <head-rev>
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

repo = pathlib.Path(sys.argv[1])
base, head = sys.argv[2], sys.argv[3]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout


changed = [
    p
    for p in git("diff", "--name-only", f"{base}..{head}").splitlines()
    if p.endswith(".py")
]
tree = set()
for p in git("ls-tree", "-r", "--name-only", head).splitlines():
    if p.endswith(".py"):
        tree.add(p[: -len(".py")].replace("/", "."))
        parts = p[: -len(".py")].split("/")
        if parts[-1] == "__init__":
            tree.add(".".join(parts[:-1]))


def resolves(dotted: str) -> bool:
    if dotted in tree:
        return True
    # `from pkg import mod` may name a submodule: pkg.mod
    return dotted in tree


unresolved: dict[str, list[tuple[str, str]]] = {}
scanned = 0
for rel in changed:
    if not (repo / rel).is_file():
        continue
    scanned += 1
    src = (repo / rel).read_text()
    try:
        node = ast.parse(src)
    except SyntaxError as exc:  # a file that does not parse is its own finding
        unresolved.setdefault("SYNTAX", []).append((rel, str(exc)))
        continue
    for sub in ast.walk(node):
        if isinstance(sub, ast.ImportFrom) and sub.module and sub.level == 0:
            if not sub.module.startswith("vllm"):
                continue
            # `from a.b import c` -> c may be a submodule a.b.c
            names = [a.name for a in sub.names] or [""]
            if not resolves(sub.module):
                unresolved.setdefault(sub.module, []).append((rel, sub.module))
                continue
            for n in names:
                if n == "*":
                    continue
                cand = f"{sub.module}.{n}"
                if not resolves(cand):
                    # a plain symbol of the package: check the package's source
                    pkg_src = (repo / (sub.module.replace(".", "/") + "/__init__.py"))
                    mod_src = (repo / (sub.module.replace(".", "/") + ".py"))
                    text = ""
                    for f in (pkg_src, mod_src):
                        if f.is_file():
                            text += f.read_text()
                    # submodules are defined in a directory listing, not in text
                    d = repo / (sub.module.replace(".", "/") + "/" + n + ".py")
                    if text and (f"def {n}" in text or f"class {n}" in text or
                                 f"import {n}" in text or f'"{n}"' in text or
                                 f"{n} =" in text or f"{n}," in text):
                        continue
                    # submodule or package-attribute defined elsewhere: only a
                    # missing SUBMODULE is what this scan is after, so report it
                    # when the package has no attribute-ish mention at all
                    unresolved.setdefault(cand, []).append((rel, cand))

print(f"scanned {scanned} touched .py files (base {base} -> head {head})")
if not unresolved:
    print("no unresolved vllm import")
for name, sites in sorted(unresolved.items()):
    print(f"\nUNRESOLVED {name}")
    for rel, _ in sites:
        print(f"    {rel}")
