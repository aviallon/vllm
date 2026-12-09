"""Measure, per conflicted file, how much of OUR campaign delta is already
carried by the incoming side (the prep branch).

Evidence for conflict resolution: if every line we added relative to the
merge-base already exists in THEIR version of the file, then their version
subsumes our intent and taking it loses nothing.
"""

import subprocess
import sys
from pathlib import Path

BASE = "e37e51dd246cf421c554e7d6f53e178e3fd29085"
OURS = "HEAD"
THEIRS = "origin/rebase-prep-qwen4-20261208"


def run(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    ).stdout


def show(rev: str, path: str) -> str | None:
    r = subprocess.run(
        ["git", "show", f"{rev}:{path}"], capture_output=True, text=True, check=False
    )
    return r.stdout if r.returncode == 0 else None


def added_lines(rev: str, path: str) -> list[str]:
    """Lines added by `rev` relative to BASE, in this file."""
    out = run("diff", "-U0", "--no-color", BASE, rev, "--", path)
    lines = []
    for ln in out.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            body = ln[1:].strip()
            if len(body) >= 4:  # ignore near-empty reindentation noise
                lines.append(body)
    return lines


def coverage(needles: list[str], haystack: str | None) -> tuple[int, int, list[str]]:
    if haystack is None:
        return 0, len(needles), needles
    present = [n for n in needles if n in haystack]
    missing = [n for n in needles if n not in haystack]
    return len(present), len(needles), missing


def main() -> int:
    files = [ln for ln in Path("/tmp/unmerged.txt").read_text().splitlines() if ln]
    rows = []
    for path in files:
        ours_add = added_lines(OURS, path)
        theirs_content = show(THEIRS, path)
        ours_content = show(OURS, path)
        theirs_add = added_lines(THEIRS, path)

        p1, n1, missing = coverage(ours_add, theirs_content)
        p2, n2, _ = coverage(theirs_add, ours_content)

        frac = (100.0 * p1 / n1) if n1 else 100.0
        rows.append(
            {
                "path": path,
                "our_added": n1,
                "in_theirs": p1,
                "pct": frac,
                "missing": missing,
                "theirs_exists": theirs_content is not None,
                "theirs_added": n2,
                "theirs_added_in_ours": p2,
            }
        )

    rows.sort(key=lambda r: (r["pct"], -r["our_added"]))
    print(f"{'pct':>6} {'ours+':>6} {'in_theirs':>9} {'theirs+':>8}  path")
    for r in rows:
        flag = "" if r["theirs_exists"] else "  [DELETED-ON-THEIRS]"
        print(
            f"{r['pct']:6.1f} {r['our_added']:6d} {r['in_theirs']:9d} "
            f"{r['theirs_added']:8d}  {r['path']}{flag}"
        )

    print("\n=== files NOT fully subsumed by theirs (missing lines) ===")
    for r in rows:
        if r["pct"] < 99.5 and r["theirs_exists"]:
            print(f"\n--- {r['path']}  ({r['pct']:.1f}%, {len(r['missing'])} missing)")
            for m in r["missing"][:25]:
                print(f"    MISSING: {m[:160]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
