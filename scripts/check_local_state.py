#!/usr/bin/env python3
"""Refuse local refs that the remote release process could never interpret."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import branch_manifest
import release_guard


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ("git", "-C", str(repo), *args),
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    if done.returncode:
        raise release_guard.GuardError(
            f"git {' '.join(args)} failed: {done.stderr.strip()}"
        )
    return done.stdout.strip()


def check(repo: Path, manifest_path: Path) -> list[str]:
    manifest = branch_manifest.load(manifest_path)
    errors: list[str] = []
    local_features = git(
        repo, "for-each-ref", "--format=%(refname:short)", "refs/heads/feat/"
    ).splitlines()
    for name in local_features:
        if name not in manifest.by_name:
            errors.append(
                f"local branch {name} is absent from branches.yaml; declare it "
                "active/ready, infrastructure, blocked or parked before pushing"
            )
    for tag in git(repo, "tag", "--list", "v*+justai*.*").splitlines():
        match = release_guard.TAG_NAME.fullmatch(tag)
        if not match:
            errors.append(f"local tag {tag} is not vX.Y.Z+justaiN.Y")
            continue
        branch = f"release/{match[1]}"
        if not release_guard.ref_exists(repo, release_guard.release_ref(branch)):
            errors.append(f"local tag {tag} has no official {branch}")
            continue
        if git(repo, "cat-file", "-t", tag) != "tag":
            errors.append(f"local tag {tag} is lightweight, not annotated")
        commit = git(repo, "rev-parse", f"{tag}^{{}}")
        if not release_guard.is_ancestor(repo, commit, release_guard.release_ref(branch)):
            errors.append(
                f"local tag {tag} points outside {branch}; keep it as historical "
                "research under a research-specific name, never as a release"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path("branches.yaml"))
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    try:
        errors = check(args.repo, args.manifest)
    except (release_guard.GuardError, branch_manifest.ManifestError) as exc:
        print(f"check_local_state: {exc}", file=sys.stderr)
        return 2
    if errors:
        for error in errors:
            print(f"check_local_state: {error}", file=sys.stderr)
        return 1
    print("local branch/tag attribution OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
