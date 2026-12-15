#!/usr/bin/env python3
"""Refuse a tree that imports a submodule it does not ship.

A rebase or a fold can drop a file a module imports at import time without
touching the import: the release this check was written for lost
`vllm/kernels/triton/ar_norm_quant.py`, which `models/qwen4_exp/amd/ops/hc_ar.py`
imports at module level, so `import` of any Qwen4 model raised `ImportError` and
the service never started -- and nothing in a CPU test image noticed, because the
module is only reached from a model that needs a device.

The scan is limited to the `.py` files the range touches, which is what keeps it
quiet: over the whole tree, a name imported from a compiled extension or from a
vendored package is resolved by no file and is not a defect of this tree.

A name counts as resolved when `vllm/pkg/name.py` or `vllm/pkg/name/` exists, or
when any source file under `vllm/pkg/` mentions it -- a re-export through an
`__init__.py`, possibly inside a multiline import.

Usage: check_missing_modules.py ROOT BASE [HEAD]
       (default HEAD: the working tree of ROOT)

Exit status: 0 every touched import resolves, 1 findings, 2 a range or a
repository git cannot read.
"""

from __future__ import annotations

import ast
import functools
import pathlib
import re
import subprocess
import sys


def git(root: pathlib.Path, *argv: str) -> subprocess.CompletedProcess[str]:
    """Run git against `root`, capturing output."""
    return subprocess.run(
        ["git", "-C", str(root), *argv], capture_output=True, text=True, check=False
    )


def touched(root: pathlib.Path, base: str, head: str) -> list[str]:
    """Return the `.py` paths the range changed, deleted ones included."""
    done = git(root, "diff", "--name-only", f"{base}..{head}")
    if done.returncode != 0:
        print(f"cannot diff {base}..{head}: {done.stderr.strip()}", file=sys.stderr)
        raise SystemExit(2)
    return [path for path in done.stdout.splitlines() if path.endswith(".py")]


@functools.cache
def package_text(root: pathlib.Path, dotted: str) -> str:
    """Return the source of a package (a directory or a module), concatenated."""
    path = root / dotted.replace(".", "/")
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py").read_text(errors="replace")
    if not path.is_dir():
        return ""
    return "".join(file.read_text(errors="replace") for file in path.rglob("*.py"))


def resolves(root: pathlib.Path, parent: str, name: str) -> bool:
    """Tell whether `parent` has a member `name` this tree can resolve."""
    path = root / parent.replace(".", "/")
    if (path / f"{name}.py").is_file() or (path / name).is_dir():
        return True
    return re.search(rf"\b{re.escape(name)}\b", package_text(root, parent)) is not None


def findings(root: pathlib.Path, paths: list[str]) -> dict[tuple[str, str], set[str]]:
    """Return every unresolved `from vllm.<pkg> import <name>`, with its sites."""
    unresolved: dict[tuple[str, str], set[str]] = {}
    for relative in paths:
        file = root / relative
        if not file.is_file():
            continue
        try:
            tree = ast.parse(file.read_text(errors="replace"))
        except SyntaxError as error:
            unresolved.setdefault(("syntax error", str(error)), set()).add(relative)
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level or not node.module or not node.module.startswith("vllm"):
                continue
            for alias in node.names:
                if alias.name != "*" and not resolves(root, node.module, alias.name):
                    unresolved.setdefault((node.module, alias.name), set()).add(
                        relative
                    )
    return unresolved


def main() -> int:
    """Entry point."""
    if len(sys.argv) not in (3, 4):
        print("usage: check_missing_modules.py ROOT BASE [HEAD]", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    base = sys.argv[2]
    head = sys.argv[3] if len(sys.argv) == 4 else "HEAD"
    paths = touched(root, base, head)
    unresolved = findings(root, paths)
    print(f"scanned {len(paths)} touched .py files ({base}..{head})")
    if unresolved:
        print(f"IMPORTS: {len(unresolved)} unresolved")
        for (parent, name), sites in sorted(unresolved.items()):
            print(f"    {parent} has no `{name}`")
            for site in sorted(sites):
                print(f"        {site}")
        return 1
    print("IMPORTS: every touched import resolves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
