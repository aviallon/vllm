"""Prototype: run the missing_modules heuristic over the WHOLE vllm tree.

Question: does it stay quiet on a healthy tree (so it can run without a diff),
or does it flood on legitimate dynamic imports?
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys
import time

repo = pathlib.Path(sys.argv[1])
pkg_text_cache: dict[str, str] = {}


def pkg_text(dotted: str) -> str:
    if dotted in pkg_text_cache:
        return pkg_text_cache[dotted]
    d = repo / dotted.replace(".", "/")
    text = ""
    if d.is_dir():
        for f in d.rglob("*.py"):
            try:
                text += f.read_text(errors="replace")
            except OSError:
                pass
    elif d.with_suffix(".py").is_file():
        text = d.with_suffix(".py").read_text(errors="replace")
    pkg_text_cache[dotted] = text
    return text


def resolved(parent: str, name: str) -> bool:
    d = repo / parent.replace(".", "/")
    if (d / f"{name}.py").is_file() or (d / name).is_dir():
        return True
    if (d.with_suffix(".py")).is_file():
        return re.search(rf"\b{re.escape(name)}\b", pkg_text(parent)) is not None
    return re.search(rf"\b{re.escape(name)}\b", pkg_text(parent)) is not None


start = time.time()
bad: dict[tuple[str, str], set[str]] = {}
scanned = 0
for f in sorted((repo / "vllm").rglob("*.py")):
    rel = f.relative_to(repo)
    try:
        tree = ast.parse(f.read_text(errors="replace"))
    except SyntaxError as e:
        bad.setdefault(("SYNTAX", str(e)), set()).add(str(rel))
        continue
    scanned += 1
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
            continue
        if not node.module.startswith("vllm"):
            continue
        for alias in node.names:
            if alias.name == "*":
                continue
            if not resolved(node.module, alias.name):
                bad.setdefault((node.module, alias.name), set()).add(str(rel))

print(f"scanned {scanned} files in {time.time() - start:.1f}s")
print(f"unresolved: {len(bad)} distinct")
for (parent, name), sites in sorted(bad.items()):
    print(f"  {parent}.{name}: {len(sites)} site(s) e.g. {sorted(sites)[0]}")
