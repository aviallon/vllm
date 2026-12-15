#!/usr/bin/env python3
"""Refuse a tree whose conditional directives do not balance.

One integration defect of this class reached a release twice at once: a CMake
`if()` lost its `endif()` when a feature was folded inside it, and a C++
`#ifdef` lost its `#endif` when another feature's registration was inserted into
that block. Neither instrument names the defect: `cmake` reports "flow control
statements are not properly nested" at the outermost unclosed opener, and clang
reports "unterminated #ifdef" at the block's own first line and then
`expected '}' at end of input` at the end of the file. Both speak after a build
has started, so what they cost is the build; this is the same walk in a second.

Usage: check_conditionals.py [ROOT...]
       (default: CMakeLists.txt csrc cmake)

A root is a file or a directory; directories are walked (`.git` and
`third_party` pruned). Two kinds of file are balanced, each against its own
openers:

  * cmake (`CMakeLists.txt`, `*.cmake`): `if` `foreach` `function` `macro`
    `while` `block` against `endif` `endforeach` `endfunction` `endmacro`
    `endwhile` `endblock`;
  * C, C++, HIP and CUDA sources and headers: `#if` `#ifdef` `#ifndef` against
    `#endif`. `#elif` and `#else` do not change the nesting.

Exit status: 0 every conditional closes, 1 findings, 2 a root that is not there.
"""

from __future__ import annotations

import pathlib
import re
import sys

#: The openers each file kind is balanced with, keyed by the closer that ends it.
C_CLOSE = {"endif": ("if", "ifdef", "ifndef")}
C_CMAKE_CLOSE = {
    "endif": ("if",),
    "endforeach": ("foreach",),
    "endfunction": ("function",),
    "endmacro": ("macro",),
    "endwhile": ("while",),
    "endblock": ("block",),
}
CMAKE_SOURCE_SUFFIX = {".cmake"}
C_SUFFIX = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip", ".inl"}
CMAKE_DIRECTIVE = re.compile(r"^\s*([A-Za-z_]+)\s*\(")
C_DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b")
#: Directories never worth walking: the repository's own metadata, and vllm's
#: vendored trees, which are not built by this tree's cmake files.
PRUNED = {".git", ".mypy_cache", ".ruff_cache", "third_party", "node_modules"}


def scan(path: pathlib.Path) -> list[str]:
    """Return one finding per unbalanced directive in `path`."""
    is_cmake = path.name == "CMakeLists.txt" or path.suffix in CMAKE_SOURCE_SUFFIX
    close = C_CMAKE_CLOSE if is_cmake else C_CLOSE
    opens = {word for words in close.values() for word in words}
    findings: list[str] = []
    stack: list[tuple[str, int]] = []
    for number, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        # A cmake file comments with `#`, a C file *begins* its directives with
        # it, so only the cmake line is stripped.
        line = re.sub(r"#.*$", "", raw).strip() if is_cmake else raw
        match = (CMAKE_DIRECTIVE if is_cmake else C_DIRECTIVE).match(line)
        if not match:
            continue
        word = match.group(1)
        if word in close:
            if stack and stack[-1][0] in close[word]:
                stack.pop()
            else:
                opened = (
                    f"{stack[-1][0]} of line {stack[-1][1]}" if stack else "nothing"
                )
                findings.append(f"{path}:{number}: {word} closes {opened}")
        elif word in opens:
            stack.append((word, number))
    findings += [f"{path}:{line}: {word} is never closed" for word, line in stack]
    return findings


def files(roots: list[pathlib.Path]) -> list[pathlib.Path]:
    """Return every file under `roots` that can carry a conditional."""
    found: list[pathlib.Path] = []
    for root in roots:
        if root.is_file():
            found.append(root)
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or PRUNED & set(path.parts):
                continue
            if (
                path.name == "CMakeLists.txt"
                or path.suffix in CMAKE_SOURCE_SUFFIX | C_SUFFIX
            ):
                found.append(path)
    return found


def main() -> int:
    """Entry point."""
    roots = [pathlib.Path(arg) for arg in sys.argv[1:]] or [
        pathlib.Path("CMakeLists.txt"),
        pathlib.Path("csrc"),
        pathlib.Path("cmake"),
    ]
    missing = [str(root) for root in roots if not root.exists()]
    if missing:
        print(f"no such root: {', '.join(missing)}", file=sys.stderr)
        return 2
    checked = files(roots)
    findings = [finding for path in checked for finding in scan(path)]
    print(f"scanned {len(checked)} files")
    if findings:
        print(f"CONDITIONALS: {len(findings)} finding(s)")
        for finding in findings:
            print("   ", finding)
        return 1
    print("CONDITIONALS: every opener closes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
