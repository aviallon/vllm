#!/usr/bin/env python3
"""Prove a release's identity and emit complete source provenance.

The branch manifest and the release's own ``Justai-Branch`` trailers are the
source of truth. A production build additionally needs an annotated release tag
at the exact tip of ``origin/release/*``; a feature branch, a detached commit or
an older local release is not interchangeable with it.

``check`` is read-only apart from optional ``git ls-remote`` network reads.
``provenance`` also writes two deterministic manifests and a predicate skeleton:
every git blob in the source tree, and every tracked Python file under ``vllm/``.
The first binds the whole build input; the second is checked against the installed
wheel by ``docker/justai/verify_image.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import branch_manifest
import check_branch_fusion as gate

RELEASE_NAME = re.compile(r"^release/(v\d+\.\d+\.\d+)\+justai([1-9]\d*)$")
TAG_NAME = re.compile(r"^(v\d+\.\d+\.\d+\+justai[1-9]\d*)\.([0-9]+)$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


class GuardError(RuntimeError):
    """The release cannot be identified unambiguously."""


@dataclass(frozen=True)
class Release:
    branch: str
    upstream_tag: str
    commit: str
    tag: str = ""


def git(repo: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    """Run one bounded git command and return its raw stdout."""
    done = subprocess.run(
        ("git", "-C", str(repo), *args),
        input=input_bytes,
        capture_output=True,
        check=False,
        timeout=45,
    )
    if done.returncode:
        raise GuardError(
            f"git {' '.join(args)} failed: "
            + done.stderr.decode(errors="replace").strip()
        )
    return done.stdout


def text(repo: Path, *args: str) -> str:
    return git(repo, *args).decode().strip()


def ref_exists(repo: Path, ref: str) -> bool:
    done = subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "--verify", "--quiet", ref),
        capture_output=True,
        check=False,
        timeout=45,
    )
    return done.returncode == 0


def is_ancestor(repo: Path, older: str, newer: str) -> bool:
    done = subprocess.run(
        ("git", "-C", str(repo), "merge-base", "--is-ancestor", older, newer),
        capture_output=True,
        check=False,
        timeout=45,
    )
    return done.returncode == 0


def release_ref(branch: str) -> str:
    """Return the official remote branch ref; its existence is checked by callers."""
    return f"refs/remotes/origin/{branch}"


def history(
    repo: Path, release: Release, declared: branch_manifest.Manifest
) -> tuple[list[str], list[str]]:
    """Return (declared folded branches, errors) for this release's own commits."""
    by_name = declared.by_name
    raw = text(
        repo,
        "log",
        "--format=%H%x1f%(trailers:key=Justai-Branch,valueonly)%x1e",
        f"{release.upstream_tag}..{release_ref(release.branch)}",
    )
    folded: list[str] = []
    errors: list[str] = []
    for record in raw.split("\x1e"):
        if not record.strip():
            continue
        sha, trailer = record.strip("\n").split("\x1f", 1)
        names = [n.strip() for n in trailer.splitlines() if n.strip()]
        if len(names) != 1:
            errors.append(
                f"{sha[:10]} has {len(names)} Justai-Branch trailers; declare the "
                "feature in branches.yaml and fold it with integrate_release.py"
            )
            continue
        name = names[0]
        if name not in by_name:
            errors.append(
                f"{sha[:10]} names undeclared branch {name}; add its reviewed entry "
                "to branches.yaml rather than exempting the commit"
            )
            continue
        if by_name[name].status not in branch_manifest.FATAL_STATUSES:
            errors.append(f"{sha[:10]} folds {name}, which is not active/ready")
        if name in folded:
            errors.append(f"{name} is folded more than once in {release.branch}")
        folded.append(name)
    return folded, errors


def delivered_tag(repo: Path, branch: str) -> str:
    """Return the release tag already published on this branch, if any."""
    match = RELEASE_NAME.match(branch)
    if not match:
        raise GuardError(f"invalid release branch name: {branch}")
    tags = text(repo, "tag", "--merged", release_ref(branch), "--list", f"{match[1]}+justai{match[2]}.*")
    valid = sorted(tag for tag in tags.splitlines() if TAG_NAME.fullmatch(tag))
    if len(valid) > 1:
        # Several delivery tags on one baseline are legal (justaiX.Y). The
        # highest Y is the current one; their ordering is numeric, not lexical.
        return max(valid, key=lambda tag: int(TAG_NAME.fullmatch(tag)[2]))
    return valid[0] if valid else ""


def pending_features(
    manifest: branch_manifest.Manifest, repo: Path
) -> list[branch_manifest.Branch]:
    """Features not folded into the current release."""
    if not ref_exists(repo, release_ref(manifest.release)):
        raise GuardError(f"origin/{manifest.release} is required for the history check")
    folded, errors = history(
        repo,
        Release(
            manifest.release,
            manifest.upstream_tag,
            text(repo, "rev-parse", release_ref(manifest.release)),
        ),
        manifest,
    )
    if errors:
        raise GuardError("; ".join(errors))
    marked = set(folded)
    return [
        branch
        for branch in manifest.checked()
        if branch.name not in marked and branch.release_impact == "feature"
    ]


def next_release_name(branch: str) -> str:
    """A new feature baseline on the same upstream tag."""
    match = RELEASE_NAME.match(branch)
    if not match:
        raise GuardError(f"invalid release branch name: {branch}")
    return f"release/{match[1]}+justai{int(match[2]) + 1}"


def feature_release_required(manifest: branch_manifest.Manifest, repo: Path) -> list[str]:
    """Names that must move to a new release branch, with an actionable error."""
    pending = pending_features(manifest, repo)
    if pending and delivered_tag(repo, manifest.release):
        return [branch.name for branch in pending]
    return []


def resolve_tag(repo: Path, release: Release, requested: str) -> str:
    """Resolve one exact annotated tag at the official release tip."""
    match = RELEASE_NAME.match(release.branch)
    assert match
    expected_prefix = f"{match[1]}+justai{match[2]}."
    candidates = [
        tag
        for tag in text(repo, "tag", "--points-at", release.commit).splitlines()
        if tag.startswith(expected_prefix) and TAG_NAME.fullmatch(tag)
    ]
    if requested:
        if requested not in candidates:
            raise GuardError(
                f"{requested} is not an annotated release tag at {release.branch}@{release.commit[:10]}; "
                f"expected one of {candidates or ['<none>']}"
            )
        return requested
    if len(candidates) != 1:
        raise GuardError(
            f"{release.branch}@{release.commit[:10]} needs exactly one release tag "
            f"{expected_prefix}Y; found {candidates or ['<none>']}"
        )
    return candidates[0]


def tag_evidence(repo: Path, release: Release) -> dict[str, object]:
    """Bind the annotated tag to the measured candidate and its four bundles."""
    contents = text(repo, "for-each-ref", f"refs/tags/{release.tag}", "--format=%(contents)")

    def field(name: str) -> str:
        values = re.findall(rf"(?m)^{re.escape(name)}: (\S+)$", contents)
        if len(values) != 1:
            raise GuardError(
                f"{release.tag} needs exactly one '{name}: <value>' trailer in its "
                "annotated message; link the measured candidate and evidence bundles"
            )
        return values[0]

    candidate_digest = field("Justai-Candidate-Digest")
    candidate_config_digest = field("Justai-Candidate-Config-Digest")
    candidate_commit = field("Justai-Candidate-Commit")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", candidate_digest):
        raise GuardError(f"invalid Justai-Candidate-Digest in {release.tag}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", candidate_config_digest):
        raise GuardError(f"invalid Justai-Candidate-Config-Digest in {release.tag}")
    if candidate_commit != release.commit:
        raise GuardError(
            f"{release.tag} measures candidate {candidate_commit}, not release {release.commit}"
        )
    gates: dict[str, str] = {}
    for gate_name in ("numeric", "census", "degeneracy", "aiperf"):
        value = field(f"Justai-Gate-{gate_name}")
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise GuardError(f"invalid Justai-Gate-{gate_name} evidence digest in {release.tag}")
        gates[gate_name] = value
    return {
        "candidateDigest": candidate_digest,
        "candidateConfigDigest": candidate_config_digest,
        "candidateCommit": candidate_commit,
        "releaseGates": gates,
    }


def check_branch_remote(repo: Path, release: Release) -> None:
    """Compare the release and CI refs with what origin actually serves."""
    out = text(
        repo,
        "ls-remote",
        "origin",
        f"refs/heads/{release.branch}",
        "refs/heads/justai/ci",
    )
    rows = {ref: sha for sha, ref in (line.split("\t", 1) for line in out.splitlines())}
    if rows.get(f"refs/heads/{release.branch}") != release.commit:
        raise GuardError(f"origin/{release.branch} is not the candidate commit {release.commit}")
    ci_commit = text(repo, "rev-parse", "origin/justai/ci^{commit}")
    if rows.get("refs/heads/justai/ci") != ci_commit:
        raise GuardError(
            "origin/justai/ci is stale or divergent; fetch the official manifest "
            "and release guard instead of trusting a local overlay copy"
        )


def check_remote(repo: Path, release: Release) -> None:
    """Compare the release tag and its branch with what origin serves."""
    check_branch_remote(repo, release)
    out = text(
        repo,
        "ls-remote",
        "origin",
        f"refs/tags/{release.tag}",
        f"refs/tags/{release.tag}^{{}}",
    )
    rows = {ref: sha for sha, ref in (line.split("\t", 1) for line in out.splitlines())}
    if rows.get(f"refs/tags/{release.tag}^{{}}") != release.commit:
        raise GuardError(f"origin tag {release.tag} does not peel to {release.commit}")
    local_tag_object = text(repo, "rev-parse", release.tag)
    if rows.get(f"refs/tags/{release.tag}") != local_tag_object:
        raise GuardError(f"origin tag {release.tag} is not the local annotated tag object")


def validate(
    manifest_path: Path,
    repo: Path,
    requested_tag: str = "",
    require_tag: bool = False,
    online: bool = False,
    head_commit: str = "",
) -> tuple[Release, list[str]]:
    """Validate branch, history and tag; return release and folded branches."""
    manifest = branch_manifest.load(manifest_path)
    match = RELEASE_NAME.match(manifest.release)
    if not match:
        raise GuardError(
            f"release must be release/vX.Y.Z+justaiN, got {manifest.release!r}"
        )
    if manifest.upstream_tag != match[1]:
        raise GuardError(
            f"upstream_tag={manifest.upstream_tag} disagrees with {manifest.release}"
        )
    ref = release_ref(manifest.release)
    if not ref_exists(repo, ref):
        raise GuardError(
            f"{manifest.release} is absent from origin; fetch the official release "
            "branch instead of substituting a local or feature branch"
        )
    commit = text(repo, "rev-parse", f"{ref}^{{commit}}")
    if head_commit and head_commit != commit:
        raise GuardError(
            f"HEAD {head_commit[:10]} is not origin/{manifest.release}@{commit[:10]}; "
            "a candidate must be the exact official release tip"
        )
    release = Release(manifest.release, manifest.upstream_tag, commit)
    base = text(repo, "rev-parse", f"{manifest.upstream_tag}^{{commit}}")
    if not is_ancestor(repo, base, commit):
        raise GuardError(f"{manifest.upstream_tag} is not an ancestor of {manifest.release}")
    folded, errors = history(repo, release, manifest)
    for branch in manifest.checked():
        if not ref_exists(repo, f"refs/remotes/origin/{branch.name}"):
            errors.append(f"declared branch {branch.name} is not pushed to origin")
    if errors:
        raise GuardError("; ".join(errors))
    if require_tag:
        release = Release(
            release.branch,
            release.upstream_tag,
            release.commit,
            resolve_tag(repo, release, requested_tag),
        )
        if text(repo, "cat-file", "-t", release.tag) != "tag":
            raise GuardError(f"{release.tag} is lightweight; use an annotated release tag")
        if text(repo, "rev-parse", f"{release.tag}^{{}}") != commit:
            raise GuardError(f"{release.tag} does not point at the release tip")
        if feature_release_required(manifest, repo):
            names = ", ".join(feature_release_required(manifest, repo))
            raise GuardError(
                f"{names} is a new feature on an already tagged release; create "
                f"{next_release_name(manifest.release)} through ci_release_branch.py"
            )
        if online:
            check_remote(repo, release)
        tag_evidence(repo, release)
    elif online:
        check_branch_remote(repo, release)
    return release, folded


def source_manifest(repo: Path, commit: str) -> tuple[bytes, bytes, int]:
    """Hash every git blob, plus the installed-Python subset, in one batch."""
    listing = git(repo, "ls-tree", "-r", "-z", commit)
    entries: list[tuple[str, str, str]] = []
    for record in listing.rstrip(b"\0").split(b"\0"):
        meta, raw_path = record.split(b"\t", 1)
        mode, kind, oid = meta.decode().split(" ", 2)
        path = raw_path.decode(errors="surrogateescape")
        entries.append((mode, kind, f"{oid}\t{path}"))
    process = subprocess.Popen(
        ("git", "-C", str(repo), "cat-file", "--batch"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdin and process.stdout and process.stderr
    rows: list[str] = []
    for mode, kind, keyed in entries:
        oid, path = keyed.split("\t", 1)
        if kind == "commit":
            rows.append(f"gitlink:{oid}  {path}")
            continue
        if kind != "blob":
            raise GuardError(f"unexpected git tree entry {kind} {mode} {path}")
        process.stdin.write(oid.encode() + b"\n")
        process.stdin.flush()
        header = process.stdout.readline().decode().strip()
        try:
            _header_oid, header_kind, size_text = header.split(" ", 2)
            size = int(size_text)
        except ValueError as exc:
            raise GuardError(f"cannot read blob {oid} for {path}: {header}") from exc
        if header_kind != "blob":
            raise GuardError(f"{path} is {header_kind}, expected blob")
        content = process.stdout.read(size)
        if len(content) != size or process.stdout.read(1) != b"\n":
            raise GuardError(f"short read while hashing {path}")
        rows.append(f"{hashlib.sha256(content).hexdigest()}  {path}")
    process.stdin.close()
    remaining = process.stdout.read()
    errors = process.stderr.read().decode(errors="replace").strip()
    code = process.wait(timeout=45)
    if code or remaining or errors:
        raise GuardError(f"git cat-file --batch failed ({code}): {errors}")
    source = ("\n".join(sorted(rows)) + "\n").encode()
    installed = (
        "\n".join(
            sorted(row for row in rows if row.split("  ", 1)[1].startswith("vllm/") and row.split("  ", 1)[1].endswith(".py"))
        )
        + "\n"
    ).encode()
    return source, installed, len(rows)


def predicate(
    manifest_path: Path, repo: Path, release: Release, image_class: str = "release"
) -> tuple[dict, bytes, bytes]:
    source, installed, count = source_manifest(repo, release.commit)
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    value = {
        "imageClass": image_class,
        "releaseBranch": release.branch,
        "releaseCommit": release.commit,
        "upstreamTag": release.upstream_tag,
        "sourceTree": text(repo, "rev-parse", f"{release.commit}^{{tree}}"),
        "sourceFileCount": count,
        "sourceManifestSha256": hashlib.sha256(source).hexdigest(),
        "installedManifestSha256": hashlib.sha256(installed).hexdigest(),
        "branchManifestSha256": manifest_digest,
    }
    if image_class == "release":
        value["releaseTag"] = release.tag
        value.update(tag_evidence(repo, release))
    return value, source, installed


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "provenance", "candidate", "tree"))
    parser.add_argument("--manifest", type=Path, default=Path("branches.yaml"))
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--release-tag", default="")
    parser.add_argument("--head", default="", help="candidate: exact HEAD commit required")
    parser.add_argument("--commit", default="HEAD", help="tree mode: commit to hash")
    parser.add_argument("--online", action="store_true", help="also verify origin with ls-remote")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command in ("provenance", "candidate", "tree") and not args.output:
        print("release_guard: provenance/candidate/tree needs --output", file=sys.stderr)
        return 2
    try:
        if args.command == "tree":
            commit = text(args.repo, "rev-parse", f"{args.commit}^{{commit}}")
            source, installed, count = source_manifest(args.repo, commit)
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "source-manifest.sha256").write_bytes(source)
            (args.output / "manifest.sha256").write_bytes(installed)
            value = {
                "sourceCommit": commit,
                "sourceTree": text(args.repo, "rev-parse", f"{commit}^{{tree}}"),
                "sourceFileCount": count,
                "sourceManifestSha256": hashlib.sha256(source).hexdigest(),
                "installedManifestSha256": hashlib.sha256(installed).hexdigest(),
            }
            (args.output / "tree-predicate.json").write_text(
                json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(json.dumps(value, indent=2, sort_keys=True))
            return 0
        if args.command == "candidate" and not args.head:
            print("release_guard: candidate needs --head <sha>", file=sys.stderr)
            return 2
        release, folded = validate(
            args.manifest,
            args.repo,
            requested_tag=args.release_tag,
            require_tag=args.command == "provenance",
            online=args.online,
            head_commit=args.head,
        )
        result: dict[str, object] = {
            "releaseBranch": release.branch,
            "releaseCommit": release.commit,
            "releaseTag": release.tag,
            "foldedBranchCount": len(folded),
        }
        if args.command in ("provenance", "candidate"):
            image_class = "release" if args.command == "provenance" else "candidate"
            value, source, installed = predicate(
                args.manifest, args.repo, release, image_class
            )
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "source-manifest.sha256").write_bytes(source)
            (args.output / "manifest.sha256").write_bytes(installed)
            (args.output / f"{image_class}-predicate.json").write_text(
                json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            result.update(value)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (GuardError, branch_manifest.ManifestError, gate.GateError) as exc:
        print(f"release_guard: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
