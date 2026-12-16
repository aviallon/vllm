#!/usr/bin/env python3
"""Refuse a source tree whose preprocessor (or cmake) conditionals do not balance.

The three integration defects this campaign found are one defect class: when two
features are folded in beside each other, the closer that ended the first
feature's block disappears, and nothing notices until the compiler reaches the
file. `cmake` names the outermost unclosed opener instead of the defect site;
`clang` names only the last line of the file ("expected '}' at end of input").

So this walks the files that can carry conditionals -- C/C++/HIP sources and
headers, and cmake files -- and fails with the exact opener that never closes.

Usage: check_sources_nesting.py ROOT [ROOT...]
"""

from __future__ import annotations

import pathlib
import re
import sys

C_SUFFIX = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip", ".inl"}
CMAKE_SUFFIX = {".cmake"}

CPP_DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b")
CMAKE_DIRECTIVE = re.compile(r"^\s*(if|foreach|function|macro|while|block|end\w+)\s*\(")
CMAKE_CLOSE = {
    "endif": "if",
    "endforeach": "foreach",
    "endfunction": "function",
    "endmacro": "macro",
    "endwhile": "while",
    "endblock": "block",
}


def scan_c(path: pathlib.Path) -> list[str]:
    stack: list[tuple[str, int]] = []
    errors: list[str] = []
    for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        m = CPP_DIRECTIVE.match(line)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            stack.append((f"#{kw}", i))
        elif kw == "endif":
            if stack:
                stack.pop()
            else:
                errors.append(f"{path}:{i}: #endif with no open #if")
    errors += [f"{path}:{line}: {kw} is never closed" for kw, line in stack]
    return errors


def scan_cmake(path: pathlib.Path) -> list[str]:
    stack: list[tuple[str, int]] = []
    errors: list[str] = []
    for i, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        line = re.sub(r"#.*$", "", raw).strip()
        if not line:
            continue
        m = CMAKE_DIRECTIVE.match(line)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "foreach", "function", "macro", "while", "block"):
            stack.append((kw, i))
        elif kw in CMAKE_CLOSE:
            if stack and stack[-1][0] == CMAKE_CLOSE[kw]:
                stack.pop()
            else:
                errors.append(
                    f"{path}:{i}: {kw}() closes {stack[-1] if stack else 'nothing'}"
                )
    errors += [f"{path}:{line}: {kw}() is never closed" for kw, line in stack]
    return errors


def main() -> int:
    roots = [pathlib.Path(r) for r in sys.argv[1:]]
    checked = 0
    all_errors: list[str] = []
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for f in files:
            if not f.is_file() or ".git" in f.parts:
                continue
            if f.suffix in C_SUFFIX:
                checked += 1
                all_errors += scan_c(f)
            elif f.suffix in CMAKE_SUFFIX or f.name == "CMakeLists.txt":
                checked += 1
                all_errors += scan_cmake(f)
    print(f"scanned {checked} files")
    if all_errors:
        print(f"NESTING: {len(all_errors)} finding(s)")
        for e in all_errors:
            print("   ", e)
        return 1
    print("NESTING: every conditional closes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
