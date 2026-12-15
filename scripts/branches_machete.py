#!/usr/bin/env python3
"""Write `.git/machete` from `branches.yaml`, so git-machete sees the manifest.

git-machete has no option to read a layout from anywhere but `<git-common-dir>/
machete` (only `machete.worktree.useTopLevelMacheteFile` exists, and it already
defaults to true), so the manifest cannot be that file: it is versioned, one
per ref, while `.git/machete` is a local cache of it. This script is the bridge.

Indentation comes from `depends_on`; the annotation of each branch carries its
domain and its status, plus `rebase=no` for a finished (`ready`) or parked branch
so that `git machete traverse` leaves settled branches alone.

Usage:
    python scripts/branches_machete.py            # write <git-common-dir>/machete
    python scripts/branches_machete.py --stdout    # print it instead
    python scripts/branches_machete.py --check      # fail if it is out of date
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import branch_manifest

_RULE_NOTE = " (git-machete's main-worktree rule)"


def git_out(*args: str) -> str:
    """Run a git command and return its stripped stdout."""
    return subprocess.run(
        ("git", *args), capture_output=True, text=True, check=True
    ).stdout.strip()


def machete_path() -> tuple[Path, str]:
    """Return the path git-machete reads, and how it was found.

    `git machete file` is the authority and is used when git-machete is
    installed. Otherwise its own rule is reproduced: the git dir of the main
    worktree, where "main" is `git rev-parse --git-dir` minus the trailing
    `/worktrees/<name>` pair — and that stripping only fires when the parts are
    literally `.git/worktrees/...`.

    That last point is why this is not simply `--git-path machete` nor
    `--git-common-dir`: this repository is a submodule, so its git dir lives at
    `<superproject>/.git/modules/vllm`, and for a linked worktree of it the
    pattern never matches. Each worktree of the submodule then gets its own
    layout file, which is what `git machete file` reports.
    """
    done = subprocess.run(
        ("git", "machete", "file"), capture_output=True, text=True, check=False
    )
    if done.returncode == 0 and done.stdout.strip():
        return Path(done.stdout.strip()).resolve(), "git machete file"
    git_dir = Path(git_out("rev-parse", "--git-dir"))
    if not git_dir.is_absolute():
        git_dir = Path.cwd() / git_dir
    parts = git_dir.parts
    if len(parts) >= 3 and parts[-3] == ".git" and parts[-2] == "worktrees":
        git_dir = Path(*parts[:-2])
    return (git_dir / "machete").resolve(), "git rev-parse --git-dir" + _RULE_NOTE


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="branches.yaml", type=Path)
    parser.add_argument("--out", type=Path, help="default: <git-common-dir>/machete")
    parser.add_argument("--stdout", action="store_true", help="print, do not write")
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the layout file is missing or out of date",
    )
    args = parser.parse_args(argv)

    try:
        manifest = branch_manifest.load(args.manifest)
    except branch_manifest.ManifestError as exc:
        print(f"branches.yaml: {exc}", file=sys.stderr)
        return 2
    text = branch_manifest.layout(manifest)

    if args.stdout:
        sys.stdout.write(text)
        return 0

    if args.out:
        out, source = args.out, "--out"
    else:
        out, source = machete_path()
    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current != text:
            print(
                f"{out} is out of date; run scripts/branches_machete.py",
                file=sys.stderr,
            )
            return 1
        print(f"{out} is up to date")
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    managed = len(manifest.branches)
    print(
        f"wrote {out} ({managed} branches under {manifest.release}, path from {source})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
