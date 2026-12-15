#!/usr/bin/env python3
"""Refuse a CMakeLists whose if/endif nesting does not balance.

`cmake` does not diagnose a missing `endif()` where it is missing: it reports
"Flow control statements are not properly nested" at the line of the OUTERMOST
unclosed block, which on this tree was 300 lines away from the defect and inside
an unrelated feature's section. Two `endif()`s were dropped when the W4A8 and
dense-path-N features were integrated next to each other, and the wheel simply
did not configure.

This check is cheap and it fires on exactly that shape: it walks the file,
tracks the opener stack, and fails on an unclosed opener or a closer that does
not match the innermost one -- before cmake, before the compile.

Usage: check_cmake_nesting.py CMakeLists.txt
"""

from __future__ import annotations

import pathlib
import re
import sys

OPEN = {"if", "foreach", "function", "macro", "while", "block"}
CLOSE = {
    "endif": "if",
    "endforeach": "foreach",
    "endfunction": "function",
    "endmacro": "macro",
    "endwhile": "while",
    "endblock": "block",
}


def main() -> int:
    path = pathlib.Path(sys.argv[1])
    stack: list[tuple[str, int]] = []
    errors: list[str] = []
    for i, raw in enumerate(path.read_text().splitlines(), 1):
        line = re.sub(r"#.*$", "", raw).strip()
        if not line:
            continue
        m = re.match(r"([a-zA-Z_]+)\s*\(", line)
        if not m:
            continue
        kw = m.group(1)
        if kw in OPEN:
            stack.append((kw, i))
        elif kw in CLOSE:
            if stack and stack[-1][0] == CLOSE[kw]:
                stack.pop()
            else:
                errors.append(
                    f"{path}:{i}: {kw}() closes {stack[-1] if stack else 'nothing'}"
                )
    for kw, line in stack:
        errors.append(f"{path}:{line}: {kw}() is never closed")
    if errors:
        print("CMake nesting: FAIL")
        for e in errors:
            print("   ", e)
        return 1
    print(f"CMake nesting OK ({path.name}: every opener closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
