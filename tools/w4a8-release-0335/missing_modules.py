"""Find `from vllm.pkg import name` sites in the touched files where `name` is a
module the tree does not have (the rebase-lost-module class of defect).

A name counts as resolved when:
  * `vllm/pkg/name.py` or `vllm/pkg/name/` exists, or
  * any source file under `vllm/pkg/` mentions the name (a re-export through
    `__init__.py`, possibly in a multiline import).

Usage: missing_modules.py <repo> <base> <head>
"""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess
import sys

repo = pathlib.Path(sys.argv[1])
base, head = sys.argv[2], sys.argv[3]


def git(*a: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *a], capture_output=True, text=True, check=True
    ).stdout


changed = [p for p in git("diff", "--name-only", f"{base}..{head}").splitlines()
           if p.endswith(".py")]

pkg_text_cache: dict[str, str] = {}


def pkg_text(dotted: str) -> str:
    if dotted in pkg_text_cache:
        return pkg_text_cache[dotted]
    d = repo / dotted.replace(".", "/")
    text = ""
    if d.is_dir():
        for f in d.rglob("*.py"):
            try:
                text += f.read_text()
            except UnicodeDecodeError:
                pass
    elif d.with_suffix(".py").is_file():
        text = d.with_suffix(".py").read_text()
    pkg_text_cache[dotted] = text
    return text


def resolved(parent: str, name: str) -> bool:
    d = repo / parent.replace(".", "/")
    if (d / f"{name}.py").is_file() or (d / name).is_dir():
        return True
    return re.search(rf"\b{re.escape(name)}\b", pkg_text(parent)) is not None


bad: dict[tuple[str, str], set[str]] = {}
for rel in changed:
    f = repo / rel
    if not f.is_file():
        continue
    try:
        tree = ast.parse(f.read_text())
    except SyntaxError:
        bad.setdefault(("SYNTAX", rel), set()).add(rel)
        continue
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
            continue
        if not node.module.startswith("vllm"):
            continue
        for alias in node.names:
            if alias.name == "*":
                continue
            if not resolved(node.module, alias.name):
                bad.setdefault((node.module, alias.name), set()).add(rel)

print(f"scanned {len(changed)} touched .py files (base {base} -> head {head})")
print(f"unresolved submodule imports: {len(bad)}")
for (parent, name), sites in sorted(bad.items()):
    print(f"\n{parent} has no `{name}` (neither a module nor a re-export)")
    for s in sorted(sites):
        print(f"    {s}")
