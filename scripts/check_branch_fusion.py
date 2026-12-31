#!/usr/bin/env python3
"""Merge and test gate for the branches declared in `branches.yaml`.

For every branch whose status is `active` or `ready` — the set the fold also
takes, `parked` and `blocked` aside — it answers three questions:

1. does the branch still merge into the upstream tag the release is based on?
2. does the whole stack still merge (parent and child landing together)?
3. does the release stay linearizable — folding every branch in `order` gives a
   sequence of clean merges, not a conflict between two independent features?

Then it runs the pytest selections the manifest declares for each branch.

One thing is skipped before any of that: a branch the release's own history
carries a `Justai-Branch` trailer for is **in** the release, whatever the
manifest still says about it, so checking it again would be checking a feature
that is already folded. The manifest stays declarative — `order`, `commit:`,
the selections — and its `status:` is not what decides whether a branch is in
the release (`fold_markers`).

This is also why there is no "already in the release" status in the manifest: it
would be a hand-written second copy of a fact the release states itself, and it
would be wrong exactly when it matters — on the release branch cut from a new
tag, where nothing is folded yet. There a `ready` branch is checked and folded
again, and a conflict, or a selection it no longer passes, is reported and
becomes an issue.

The merge checks are `git merge-tree --write-tree --stdin`: no commit, no index,
no working tree is touched, and N merges are answered by one process. Objects
are read from the repository, so nothing here can corrupt the checkout.

Exit status: 0 green, 1 red, 2 unusable manifest or repository.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import branch_manifest
from branch_manifest import Manifest, Test

HEX40 = re.compile(rb"^[0-9a-f]{40}$")
#: Container CLIs a runner may use, in the order they are tried.
CONTAINER_ENGINES = ("podman", "docker")

#: The two spellings of a missing import: `ModuleNotFoundError` on Python 3 and
#: the legacy `ImportError` wording an extension may still raise.
MISSING_MODULE = re.compile(
    r"(?:ModuleNotFoundError|ImportError): No module named ['\"]([^'\"]+)['\"]"
)


def git(
    *args: str,
    stdin: str | None = None,
    check: bool = True,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run git, capturing output."""
    return subprocess.run(
        ("git", *args),
        input=stdin,
        capture_output=True,
        text=True,
        check=check,
        env=env,
    )


def git_out(*args: str) -> str:
    """Run git and return stripped stdout."""
    return str(git(*args).stdout.strip())


def absolute_path(path: str | os.PathLike[str]) -> Path:
    """Return `path` absolute without resolving symlinks.

    A venv's `bin/python` is a symlink to the base interpreter; resolving it
    would leave the venv. Callers use the result across a `cwd` change, so it
    must not be relative.
    """
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


class GateError(RuntimeError):
    """The gate cannot run (repository or manifest problem)."""


@dataclass
class MergeResult:
    """One merge-tree answer."""

    label: str
    conflicted: bool = False
    tree: str = ""
    files: tuple[str, ...] = ()
    error: str = ""


@dataclass
class StepReport:
    """What happened to one branch."""

    name: str
    domain: str
    status: str
    order: int
    ref: str = ""
    versus_tag: MergeResult | None = None
    stack: list[MergeResult] = field(default_factory=list)
    tests: list[dict[str, object]] = field(default_factory=list)

    def failing(self) -> list[str]:
        """Return the reasons this branch makes the gate red."""
        out: list[str] = []
        if self.versus_tag is None:
            return ["declared but not pushed (no origin/ or local branch)"]
        if self.versus_tag.conflicted:
            out.append("conflicts with the tag")
        if self.versus_tag and self.versus_tag.error:
            out.append(self.versus_tag.error)
        out.extend(m.label for m in self.stack if m.conflicted or m.error)
        out.extend(str(t["why"]) for t in self.tests if t["outcome"] == "FAIL")
        return out


def resolve_ref(name: str) -> str | None:
    """Return the ref that exists for a branch: the remote one first."""
    for candidate in (f"refs/remotes/origin/{name}", f"refs/heads/{name}"):
        if (
            git("rev-parse", "--verify", "--quiet", candidate, check=False).returncode
            == 0
        ):
            return candidate
    return None


#: The trailer every fold commit carries: which manifest branch it came from.
#:
#: It is the release's own statement of what is in it, so nothing has to keep a
#: second copy of that fact up to date. `branches.yaml`'s `status:` says what a
#: branch is for; this trailer says whether the feature is already folded, and a
#: branch that carries it is skipped however stale the manifest is.
BRANCH_TRAILER = "Justai-Branch"


def branch_trailer(name: str) -> str:
    """Return the trailer line a fold commit of `name` carries."""
    return f"{BRANCH_TRAILER}: {name}"


def with_branch_trailer(message: str, name: str) -> str:
    """Append the branch trailer to a commit message, in its trailer block.

    `git interpret-trailers` decides where that block is, and that is the whole
    point: a message whose last paragraph already carries trailers
    (`Assisted-by: ...`) gets the line appended to it, while one whose last
    paragraph is prose gets a block of its own, separated by a blank line. A
    line glued onto the body is not a trailer, and `%(trailers:key=...)` would
    read nothing from it.

    Args:
        message: the commit message, subject and body.
        name: the manifest branch the commit was folded from.

    Returns:
        The message with `Justai-Branch: <name>` in its trailer block.

    Raises:
        GateError: git refuses to write the trailer.

    """
    done = git(
        "interpret-trailers",
        "--trailer",
        branch_trailer(name),
        stdin=message.rstrip("\n") + "\n",
        check=False,
    )
    if done.returncode != 0:
        raise GateError(
            f"cannot write the {BRANCH_TRAILER} trailer for {name}: "
            + (done.stderr.strip() or f"git interpret-trailers exit {done.returncode}")
        )
    return str(done.stdout)


def fold_markers(release: str) -> frozenset[str]:
    """Return the branch names the history of `release` says are in it.

    Read as a **trailer**, never as a grep: `%(trailers:key=...)` looks only at
    a commit's trailer block, so a body paragraph that happens to mention
    `Justai-Branch: feat/x` is not a claim. (Measured on a scratch repository:
    `grep` over `%B` matched such a decoy, the trailer parse did not.)

    Args:
        release: the commit the fold starts from; its whole history is read, so
            a branch marked by an earlier fold is found however far back it is.

    Returns:
        The branch names found; empty when the history carries none.

    """
    out = git_out(
        "log", f"--format=%x1e%(trailers:key={BRANCH_TRAILER},valueonly)", release
    )
    return frozenset(record.strip() for record in out.split("\x1e") if record.strip())


def release_markers(manifest: Manifest) -> tuple[frozenset[str], str]:
    """Return the branches the release's history already holds, and its ref.

    The release ref is resolved like a branch ref (origin first, then this
    checkout), because a checkout of the CI branch carries the manifest and not
    necessarily the release. An unreadable release returns an empty set and an
    empty ref: the caller says so rather than silently deciding from the
    manifest alone, which is the behaviour this marker exists to replace.

    Args:
        manifest: the manifest, for the release ref's name.

    Returns:
        The marked branch names, and the ref they were read from (empty when
        the release is not in this checkout).

    """
    ref = resolve_ref(manifest.release)
    if ref is None:
        return frozenset(), ""
    return fold_markers(ref), ref


def release_version(tag: str) -> tuple[int, int, int] | None:
    """Return the (major, minor, patch) of a final release tag, or None."""
    match = branch_manifest.FINAL_TAG.match(tag)
    if match is None:
        return None
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)


def sort_tags(tags: Iterable[str]) -> list[str]:
    """Keep only final release tags, ordered by version."""
    final = [t for t in tags if release_version(t) is not None]
    return sorted(final, key=lambda t: release_version(t) or (0, 0, 0))


def final_tags() -> list[str]:
    """Return the local upstream tags that are real releases (no rc)."""
    return sort_tags(git_out("tag", "--list", "v*").split())


def remote_final_tags(remote: str) -> list[str]:
    """List the final release tags of a remote without fetching any object."""
    out = git_out("ls-remote", "--tags", remote)
    names = {
        line.split("refs/tags/", 1)[1].removesuffix("^{}")
        for line in out.splitlines()
        if "refs/tags/" in line
    }
    return sort_tags(names)


def ensure_tag(tag: str, remote: str, fetch: bool) -> str:
    """Return the commit a tag points at, fetching that single tag if needed."""
    if git("cat-file", "-e", f"{tag}^{{commit}}", check=False).returncode != 0:
        if not fetch:
            raise GateError(f"{tag} is not in this repository and --no-fetch was given")
        git("fetch", "--no-tags", remote, f"refs/tags/{tag}:refs/tags/{tag}")
    return git_out("rev-parse", "--verify", f"{tag}^{{commit}}")


def parse_batch(blob: bytes, expected: int) -> list[MergeResult]:
    """Parse a `git merge-tree --stdin` output.

    The layout with `--stdin` (which implies `-z`) is one record per input line:
    `<status> NUL <tree oid> NUL <conflicted paths, NUL-separated> NUL
    <informational messages> NUL`. The messages section is free-form, so records
    are located by their head — a status byte followed by a 40-hex oid — and the
    count is asserted: a misparse is a bug, never a silent "clean".

    Args:
        blob: raw stdout of `git merge-tree --write-tree --stdin`.
        expected: how many merges were asked for.

    Returns:
        One result per merge, in input order.

    Raises:
        GateError: the output does not hold exactly `expected` records.

    """
    tokens = blob.split(b"\0")
    heads = [
        i
        for i, token in enumerate(tokens[:-1])
        if token in (b"0", b"1") and HEX40.match(tokens[i + 1])
    ]
    if len(heads) != expected:
        raise GateError(
            f"merge-tree batch returned {len(heads)} records for {expected} merges"
        )
    results: list[MergeResult] = []
    for index, head in enumerate(heads):
        end = heads[index + 1] if index + 1 < len(heads) else len(tokens)
        files: list[str] = []
        cursor = head + 2
        while cursor < end and tokens[cursor]:
            files.append(tokens[cursor].decode("utf-8", "surrogateescape"))
            cursor += 1
        results.append(
            MergeResult(
                label="",
                conflicted=tokens[head] == b"0",
                tree=tokens[head + 1].decode(),
                files=tuple(files),
            )
        )
    return results


MergeRequest = tuple[str, str] | tuple[str, str, str | None]


def merge_batch(requests: Sequence[MergeRequest]) -> list[MergeResult]:
    """Ask merge-tree for N merges in one process.

    A request is `(left, right)` for a natural merge base, or
    `(left, right, base)` to pass an explicit base on its input line (the
    `--stdin` format accepts `<base> -- <left> <right>`); a `None` base means
    the natural one.
    """
    if not requests:
        return []
    lines: list[str] = []
    for request in requests:
        if len(request) == 2:
            left, right = request
            base = None
        else:
            left, right, base = request
        if base:
            lines.append(f"{base} -- {left} {right}\n")
        else:
            lines.append(f"{left} {right}\n")
    done = git(
        "merge-tree",
        "--write-tree",
        "--stdin",
        "--name-only",
        stdin="".join(lines),
        check=False,
    )
    if done.returncode not in (0, 1):
        raise GateError(f"merge-tree failed: {done.stderr.strip()}")
    return parse_batch(done.stdout.encode(), len(requests))


def merge_base(left: str, right: str) -> str | None:
    """Return the merge base of two commits, or None when they share no history."""
    done = git("merge-base", left, right, check=False)
    return done.stdout.strip().splitlines()[0] if done.stdout.strip() else None


def ancestor_of(older: str, newer: str) -> bool:
    """Tell whether `older` is reachable from `newer`."""
    return git("merge-base", "--is-ancestor", older, newer, check=False).returncode == 0


@dataclass(frozen=True)
class DerivedBase:
    """A merge base rebuilt from a tag and the declared parents' blobs."""

    commit: str
    tree: str
    paths: tuple[str, ...] = ()
    parents: tuple[str, ...] = ()
    provenance: tuple[tuple[str, str], ...] = ()


def changed_paths(tag: str, child: str) -> tuple[str, ...]:
    """Return the paths `child` changes relative to `tag`."""
    done = git(
        "diff",
        "--name-only",
        "--no-renames",
        "-z",
        f"{tag}^{{tree}}",
        f"{child}^{{tree}}",
        check=False,
    )
    if done.returncode != 0:
        raise GateError(f"cannot diff {tag}..{child}: {done.stderr.strip()}")
    return tuple(path for path in done.stdout.split("\0") if path)


def tree_entries(
    commit: str, paths: Sequence[str]
) -> dict[str, tuple[str, str, str]]:
    """Return `{path: (mode, type, oid)}` for `paths` at `commit`."""
    if not paths:
        return {}
    done = git(
        "ls-tree", "-r", "-z", f"{commit}^{{tree}}", "--", *paths, check=False
    )
    if done.returncode != 0:
        raise GateError(f"cannot list {commit}: {done.stderr.strip()}")
    entries: dict[str, tuple[str, str, str]] = {}
    for record in done.stdout.split("\0"):
        if not record:
            continue
        meta, separator, path = record.partition("\t")
        if not separator:
            continue
        mode, kind, oid = meta.split()
        entries[path] = (mode, kind, oid)
    return entries


def content_distances(
    child: str, parent: str, paths: Sequence[str]
) -> dict[str, int | None]:
    """Return added+deleted lines between `parent` and `child`, per path."""
    if not paths:
        return {}
    done = git(
        "diff",
        "--numstat",
        "--no-renames",
        "-z",
        parent,
        child,
        "--",
        *paths,
        check=False,
    )
    if done.returncode != 0:
        raise GateError(
            f"cannot diff {parent}..{child}: {done.stderr.strip()}"
        )
    distances: dict[str, int | None] = {}
    binary: list[str] = []
    for record in done.stdout.split("\0"):
        if not record:
            continue
        added, separator, rest = record.partition("\t")
        deleted, separator2, path = rest.partition("\t")
        if not separator or not separator2:
            continue
        if added == "-" or deleted == "-":
            distances[path] = None
            binary.append(path)
        else:
            distances[path] = int(added) + int(deleted)
    if binary:
        fallback = git(
            "diff",
            "--numstat",
            "--no-renames",
            "--text",
            "-z",
            parent,
            child,
            "--",
            *binary,
            check=False,
        )
        if fallback.returncode == 0:
            for record in fallback.stdout.split("\0"):
                if not record:
                    continue
                added, separator, rest = record.partition("\t")
                deleted, separator2, path = rest.partition("\t")
                if not separator or not separator2:
                    continue
                if added != "-" and deleted != "-":
                    distances[path] = int(added) + int(deleted)
    return distances


def derive_base(
    tag: str,
    child: str,
    parents: Sequence[tuple[str, str]] = (),
    *,
    label: str = "",
    left: str = "",
) -> DerivedBase:
    """Build a merge base for `child` from the tag and its declared parents.

    The base starts as the tag tree. For every path `child` changes against the
    tag, if declared parents change it too, the base takes that parent's entry
    (blob and mode, or deletion): the child's change is then measured against
    the content it inherited rather than against the tag. A path only a parent
    touches stays at the tag in the base, so merging onto a tree holding that
    parent keeps the parent-only path instead of deleting it.

    Several parents may change the same path. The rule is deterministic:

    1. a parent whose entry equals the child's wins (first in `depends_on`
       order);
    2. when the fold side `left` already holds a candidate parent's entry, that
       entry wins: the fold already materialised that parent's content, so the
       child's change applies to it instead of re-reading the tag;
    3. otherwise a parent that is an ancestor of another candidate is dropped,
       because the descendant carries the derived content of that chain;
    4. among the remaining candidates the parent closest to the child's whole
       tree wins: most identical entries over the child-changed paths, then
       fewest changed lines against the child, ties broken by `depends_on`
       order.

    The base is written through a temporary index, so no worktree or existing
    ref is touched.
    """
    tag_tree = git_out("rev-parse", "--verify", f"{tag}^{{tree}}")
    paths = changed_paths(tag, child)
    if not paths or not parents:
        return DerivedBase(commit=tag, tree=tag_tree)
    tag_entries = tree_entries(tag_tree, paths)
    child_entries = tree_entries(child, paths)
    left_entries = tree_entries(left, paths) if left else {}
    parent_entries = [
        (name, tree_entries(ref, paths)) for name, ref in parents
    ]
    ancestors: dict[tuple[int, int], bool] = {}
    for i, (_, ref_i) in enumerate(parents):
        for j, (_, ref_j) in enumerate(parents):
            if i != j:
                ancestors[(i, j)] = ref_i != ref_j and ancestor_of(ref_i, ref_j)

    choices: list[tuple[str, tuple[str, str, str] | None, list[int]]] = []
    ambiguous: set[str] = set()
    provenance_by_path: dict[str, str] = {}
    for path in paths:
        tag_entry = tag_entries.get(path)
        candidates = [
            (index, name, entries.get(path))
            for index, (name, entries) in enumerate(parent_entries)
            if entries.get(path) != tag_entry
        ]
        if not candidates:
            continue
        child_entry = child_entries.get(path)
        exact = [
            candidate
            for candidate in candidates
            if candidate[2] == child_entry
        ]
        if exact:
            _, chosen_name, chosen_entry = exact[0]
            choices.append((path, chosen_entry, [exact[0][0]]))
            provenance_by_path[path] = chosen_name
            continue
        if left:
            left_entry = left_entries.get(path)
            matched_left = [
                candidate
                for candidate in candidates
                if candidate[2] == left_entry
            ]
            if matched_left:
                index, chosen_name, chosen_entry = matched_left[0]
                choices.append((path, chosen_entry, [index]))
                provenance_by_path[path] = chosen_name
                continue
        maximal = [
            candidate
            for candidate in candidates
            if not any(
                ancestors.get((candidate[0], other[0]), False)
                for other in candidates
                if other[0] != candidate[0]
            )
        ]
        if len(maximal) == 1:
            index, chosen_name, chosen_entry = maximal[0]
            choices.append((path, chosen_entry, [index]))
            provenance_by_path[path] = chosen_name
            continue
        ambiguous.add(path)
        choices.append((path, None, [candidate[0] for candidate in maximal]))
        provenance_by_path[path] = maximal[0][1]

    if ambiguous:
        candidate_indices = sorted(
            {
                index
                for path, _entry, indices in choices
                if path in ambiguous
                for index in indices
            }
        )
        match_counts = {
            index: sum(
                1
                for path in paths
                if parent_entries[index][1].get(path) == child_entries.get(path)
            )
            for index in candidate_indices
        }
        diff_totals: dict[int, int] = {}
        for index in candidate_indices:
            _, ref = parents[index]
            measured = content_distances(child, ref, paths)
            diff_totals[index] = sum(
                value for value in measured.values() if value is not None
            )
        resolved: list[tuple[str, tuple[str, str, str] | None, list[int]]] = []
        for path, entry, indices in choices:
            if path not in ambiguous:
                resolved.append((path, entry, indices))
                continue
            best_index = min(
                indices,
                key=lambda index: (
                    -match_counts[index],
                    diff_totals[index],
                    index,
                ),
            )
            chosen_name, chosen_entries = parent_entries[best_index]
            resolved.append((path, chosen_entries.get(path), indices))
            provenance_by_path[path] = chosen_name
        choices = resolved

    overrides = {path: entry for path, entry, _indices in choices}
    provenance = [(path, provenance_by_path[path]) for path in paths if path in overrides]
    if not overrides:
        return DerivedBase(commit=tag, tree=tag_tree)
    with tempfile.TemporaryDirectory(prefix="vllm-derived-base-") as scratch:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index")}

        def plumbing(*argv: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ("git", *argv), env=env, capture_output=True, text=True, check=False
            )

        done = plumbing("read-tree", tag_tree)
        if done.returncode != 0:
            raise GateError(f"cannot read tree {tag_tree}: {done.stderr.strip()}")
        for path, entry in overrides.items():
            if entry is None:
                done = plumbing("update-index", "--force-remove", "--", path)
            else:
                mode, _kind, oid = entry
                done = plumbing(
                    "update-index",
                    "--add",
                    "--replace",
                    "--cacheinfo",
                    f"{mode},{oid},{path}",
                )
            if done.returncode != 0:
                raise GateError(
                    f"cannot set {path} in derived base: {done.stderr.strip()}"
                )
        written = plumbing("write-tree")
        if written.returncode != 0:
            raise GateError(f"cannot write derived base: {written.stderr.strip()}")
        tree = written.stdout.strip()
    commit = commit_tree(
        tree,
        [tag],
        f"derived merge base for {label or child}",
        date=DERIVED_BASE_DATE,
    )
    return DerivedBase(
        commit=commit,
        tree=tree,
        paths=tuple(sorted(overrides)),
        parents=tuple(sorted({name for _path, name in provenance})),
        provenance=tuple(provenance),
    )


class DerivedBaseResolver:
    """Memoise derived bases for the branches a manifest declares."""

    def __init__(
        self,
        tag: str,
        manifest: Manifest,
        branch_refs: Mapping[str, str],
        *,
        resolve_missing: bool = False,
    ) -> None:
        self.tag = tag
        self.manifest = manifest
        self.refs = dict(branch_refs)
        self.resolve_missing = resolve_missing
        self._cache: dict[str, DerivedBase | None] = {}

    def _ref(self, name: str) -> str | None:
        ref = self.refs.get(name)
        if ref is None and self.resolve_missing:
            ref = resolve_ref(name)
        return ref

    def for_branch(
        self, name: str, *, left: str = ""
    ) -> DerivedBase | None:
        """Return the derived base of `name`, or None when it has no parents.

        When `left` is given and its tree differs from the tag, the derived
        base is adapted to the content the fold already holds (see
        `derive_base`), and memoised per (branch, left tree).
        """
        left_key = ""
        tag_tree = ""
        if left:
            tag_tree = git_out("rev-parse", "--verify", f"{self.tag}^{{tree}}")
            left_tree = git_out("rev-parse", "--verify", f"{left}^{{tree}}")
            if left_tree != tag_tree:
                left_key = left_tree
        key: object = (name, left_key) if left_key else name
        if key in self._cache:
            return self._cache[key]
        entry = self.manifest.by_name.get(name)
        child_ref = self._ref(name)
        result: DerivedBase | None = None
        if entry is not None and child_ref is not None and entry.depends_on:
            parents = [
                (parent, parent_ref)
                for parent in entry.depends_on
                if (parent_ref := self._ref(parent)) is not None
            ]
            if parents:
                result = derive_base(
                    self.tag,
                    child_ref,
                    parents,
                    label=name,
                    left=left if left_key else "",
                )
        self._cache[key] = result
        return result


def resolve_branch_refs(
    manifest: Manifest, names: Iterable[str]
) -> dict[str, str]:
    """Resolve `names` and their declared parent closure to branch refs."""
    refs: dict[str, str] = {}
    pending = list(names)
    while pending:
        name = pending.pop()
        if name in refs:
            continue
        ref = resolve_ref(name)
        if ref is not None:
            refs[name] = ref
        entry = manifest.by_name.get(name)
        if entry is not None:
            pending.extend(parent for parent in entry.depends_on if parent not in refs)
    return refs


def base_for(
    branch: str,
    reference: str,
    left: str,
    *,
    tag: str = "",
    manifest: Manifest | None = None,
    branch_refs: Mapping[str, str] | None = None,
    resolver: DerivedBaseResolver | None = None,
) -> str | None:
    """Return the merge base a fold step must use, when git cannot find it.

    A declared parent chain's base is the derived base built by `derive_base`
    (tag plus the parents' blobs on the paths the child changes). That never
    uses a parent tip as the base: a partially cumulative child would lose the
    parent-only paths. Without a resolver, the old lineage base (`reference`)
    is tried only when it is not already an ancestor of `left`.

    Args:
        branch: the branch name (or commit) being folded.
        reference: the lineage the branch's base is read from (the release).
        left: what the fold has materialised so far.
        tag: upstream tag used for a derived base; defaults to `reference`.
        manifest: parsed manifest, to read `depends_on`.
        branch_refs: branch name to ref map.
        resolver: an existing `DerivedBaseResolver`.

    Returns:
        The base to pass to `git merge-tree --merge-base`, or None to let git
        compute it.

    """
    if resolver is None and manifest is not None and branch_refs is not None:
        resolver = DerivedBaseResolver(tag or reference, manifest, branch_refs)
    if resolver is not None:
        derived = resolver.for_branch(branch, left=left)
        if derived is not None:
            return derived.commit
    if not reference:
        return None
    ref = resolver.refs.get(branch, branch) if resolver is not None else (
        (branch_refs or {}).get(branch, branch)
    )
    base = merge_base(reference, ref)
    if base is None or ancestor_of(base, left):
        return None
    return base


def merge_one(left: str, right: str, base: str | None = None) -> MergeResult:
    """Merge two commits and keep the conflicted file list, via the simple format.

    Used for the release simulation, where each step depends on the previous
    one, and as the fallback reader when a batch cannot be parsed.

    Args:
        left: what the branch lands on.
        right: the branch.
        base: the merge base to use instead of the computed one (`base_for`).

    """
    argv = ["merge-tree", "--write-tree", "--name-only"]
    if base is not None:
        argv.append(f"--merge-base={base}")
    argv += [left, right]
    done = git(*argv, check=False)
    if done.returncode not in (0, 1):
        return MergeResult(label=f"{left} + {right}", error=done.stderr.strip())
    lines = done.stdout.splitlines()
    tree = lines[0].strip() if lines else ""
    files: list[str] = []
    for line in lines[1:]:
        # A blank line ends the conflicted-file section; what follows is the
        # informational messages, whose text is localized and free-form.
        if not line.strip():
            break
        files.append(line)
    return MergeResult(
        label=f"{left} + {right}",
        conflicted=done.returncode == 1,
        tree=tree,
        files=tuple(files),
    )


#: Identity of the commits this module writes: a machine built them, not a person.
BOT_IDENT = ("branch-fusion", "branch-fusion@localhost")
#: Fixed date for synthetic derived-base commits, so their ids are reproducible.
DERIVED_BASE_DATE = "2000-01-01T00:00:00 +0000"


def commit_tree(
    tree: str,
    parents: list[str],
    message: str,
    *,
    ident: tuple[str, str] = BOT_IDENT,
    sign: bool = False,
    date: str = "",
) -> str:
    """Materialize a merge result as a commit object (no ref, no worktree).

    The simulation needs a commit as the left side of the next merge; commit
    objects written here are unreferenced and are dropped by the next gc.

    Args:
        tree: the tree the commit points at.
        parents: parents of the commit, in order.
        message: full commit message.
        ident: (name, email) of author and committer.
        sign: sign the commit. Off by default: a chain of candidates is written
            before anything is decided, and a pinentry prompt cannot be
            answered from a script.
        date: fixed author/committer date for reproducible synthetic commits;
            empty uses the current time.

    """
    args = ["-c", f"user.name={ident[0]}", "-c", f"user.email={ident[1]}"]
    args += ["-c", f"commit.gpgsign={'true' if sign else 'false'}", "commit-tree"]
    if sign:
        args += ["-S"]
    args += [tree]
    for parent in parents:
        args += ["-p", parent]
    args += ["-m", message]
    if not date:
        return git_out(*args)
    env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    return git(*args, env=env).stdout.strip()


def tree_without(tree: str, paths: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    """Return `tree` minus `paths`, and which of them it had.

    A branch that was cut from an older release carries that release's CI
    overlay: `branches.yaml`, the gate, the workflow. Those paths are not part
    of any feature, and folding them would not only put the overlay back into a
    release that no longer holds it -- the second branch carrying an older copy
    of `branches.yaml` would conflict with the first, on a file no feature
    touches.

    The rewrite is a temporary index and three plumbing commands, so no
    checkout and no working tree is involved.

    Args:
        tree: the tree to strip.
        paths: repository-relative paths to remove (absent ones are ignored).

    Returns:
        The new tree (or `tree` itself when it had none of the paths), and the
        paths that were removed.

    Raises:
        GateError: git refuses to read or write the tree.

    """
    paths = tuple(paths)
    if not paths:
        return tree, ()
    with tempfile.TemporaryDirectory(prefix="vllm-overlay-") as scratch:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index")}

        def plumbing(*argv: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ("git", *argv), env=env, capture_output=True, text=True, check=False
            )

        done = plumbing("read-tree", tree)
        if done.returncode != 0:
            raise GateError(f"cannot read tree {tree}: {done.stderr.strip()}")
        listing = plumbing("ls-files", "-z", "--", *paths)
        present = tuple(name for name in listing.stdout.split("\0") if name)
        if not present:
            return tree, ()
        done = plumbing("update-index", "--force-remove", "--", *present)
        if done.returncode != 0:
            raise GateError(f"cannot strip {tree}: {done.stderr.strip()}")
        written = plumbing("write-tree")
        if written.returncode != 0:
            raise GateError(f"cannot write {tree}: {written.stderr.strip()}")
        return written.stdout.strip(), present


def landable(ref: str, overlay: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    """Return what a branch contributes to a fold, and what was kept out.

    The commit returned is the branch as it lands: its own tree, without the CI
    overlay it inherited from the release it was cut from. Its parent is the
    branch, so merge bases are computed exactly as they would be for the branch
    itself; only the tree it offers is narrower.

    Args:
        ref: the branch commit.
        overlay: the manifest's `overlay:` paths.

    Returns:
        The commit to merge (the branch when it carries no overlay path) and the
        paths that were removed.

    """
    tree = git_out("rev-parse", f"{ref}^{{tree}}")
    stripped, dropped = tree_without(tree, overlay)
    if not dropped:
        return ref, ()
    return (
        commit_tree(stripped, [ref], f"fold source: {ref} without the CI overlay"),
        dropped,
    )


def simulate(
    refs: list[tuple[str, str]],
    tag: str,
    overlay: Iterable[str] = (),
    reference: str = "",
    *,
    manifest: Manifest | None = None,
    branch_refs: Mapping[str, str] | None = None,
    resolver: DerivedBaseResolver | None = None,
) -> list[MergeResult]:
    """Fold the branches onto the tag in order, as the release will.

    Args:
        refs: (branch name, ref) pairs, already in integration order.
        tag: the upstream tag the release is based on.
        overlay: paths no branch contributes (see `landable`).
        reference: the lineage each branch's base is read from, when the fold
            is not advancing the release the branches know (`base_for`).
        manifest: parsed manifest, to derive each branch's base from its
            declared parents.
        branch_refs: branch name to ref map for the parent refs.
        resolver: an existing `DerivedBaseResolver`.

    Each clean step is materialised as a one-parent commit, as
    `integrate_release.build_candidate` does: a merge commit here would give a
    replayed branch a second merge base with the fold and turn its virtual base
    into a false conflict.

    Returns:
        One result per step, the last one being the first conflict.

    """
    if resolver is None and manifest is not None and branch_refs is not None:
        resolver = DerivedBaseResolver(tag, manifest, branch_refs)
    steps: list[MergeResult] = []
    previous = tag
    for name, ref in refs:
        land, _kept_out = landable(ref, overlay)
        if resolver is not None:
            base = base_for(
                name, reference, previous, tag=tag, resolver=resolver
            )
        else:
            base = base_for(ref, reference, previous) if reference else None
        result = merge_one(previous, land, base)
        result.label = f"fold {name}"
        steps.append(result)
        if result.conflicted or result.error:
            break
        if result.tree == git_out("rev-parse", f"{previous}^{{tree}}"):
            continue
        previous = commit_tree(
            result.tree, [previous], f"fusion simulation: {name}"
        )
    return steps


# ---------------------------------------------------------------------------
# how a selection is run
# ---------------------------------------------------------------------------


class Runner:
    """The interpreter one declared selection is executed with.

    The plain form is an interpreter that has pytest: enough for a selection
    that is pure Python, and visibly not enough for one that imports `torch`.

    The container form mounts the checkout **read-only** at `/src` and puts it
    on `PYTHONPATH`, so what runs is that checkout and never an installed copy
    of vllm, and the image supplies the dependencies a bare interpreter lacks.
    It runs with `--network none`: a selection that needs the network is not a
    selection about this candidate, and an offline run cannot be flaky for a
    reason that is not the code's.
    """

    def __init__(
        self,
        python: str = "",
        *,
        engine: str = "",
        image: str = "",
        scratch: Path | None = None,
    ) -> None:
        self.python = (
            str(absolute_path(python))
            if python and (os.sep in python or python.startswith("~"))
            else python
        )
        self.engine = engine
        self.image = image
        self.scratch = scratch

    def describe(self) -> str:
        """Name what runs the selection, for a report."""
        if not self.image:
            return self.python
        return f"{self.image} ({self.engine}, no network)"

    def command(self, tree: Path | None, argv: list[str]) -> list[str]:
        """Return the argv that runs `python <argv>`, against `tree` if given."""
        if not self.image:
            return [self.python, *argv]
        assert self.scratch is not None
        mounts = ["--volume", f"{self.scratch}:/work"]
        if tree is not None:
            mounts += ["--volume", f"{tree}:/src:ro"]
        return [
            self.engine,
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp",
            *mounts,
            "--workdir",
            "/src" if tree is not None else "/work",
            "--env",
            "PYTHONPATH=/src",
            "--env",
            "HOME=/work",
            self.image,
            "python",
            *argv,
        ]

    def close(self) -> None:
        """Drop the writable directory the container was given."""
        if self.scratch is not None:
            shutil.rmtree(self.scratch, ignore_errors=True)


def container_runner(image: str, engine: str = "") -> Runner:
    """Return a runner that tests a checkout inside `image`.

    The image is checked before any selection runs: an image without pytest
    would otherwise report every selection as a failure of the candidate.

    Raises:
        GateError: no container CLI on PATH, or an image that cannot import what
            the selections and the manifest need.

    """
    cli = engine or next((n for n in CONTAINER_ENGINES if shutil.which(n)), "")
    if not cli:
        raise GateError(
            f"no container engine among {list(CONTAINER_ENGINES)}; install one, "
            "name one with --container-engine, or run with --no-container"
        )
    root = absolute_path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    scratch = root / "vllm-integration"
    scratch.mkdir(parents=True, exist_ok=True)
    scratch = absolute_path(tempfile.mkdtemp(prefix="vllm-run-", dir=scratch))
    runner = Runner(engine=cli, image=image, scratch=scratch)
    done = subprocess.run(
        runner.command(None, ["-c", "import pytest, yaml"]),
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        runner.close()
        raise GateError(
            f"{image} cannot `import pytest, yaml`: "
            f"{(done.stdout + done.stderr).strip()[-400:]}"
        )
    return runner


def checkout_tree(tree: str, label: str) -> tuple[Path, Path]:
    """Materialise `tree` as a throwaway detached worktree.

    A merge result is a tree, not a commit, so it is wrapped in an
    unreferenced commit first. The caller must pass the returned paths to
    `remove_checkout` in a `finally`: the worktree is registered in the
    repository and leaves files on disk otherwise.

    Args:
        tree: tree oid to check out.
        label: branch name used in the synthetic commit message.

    Returns:
        The scratch directory holding the worktree and the checkout path.

    """
    root = absolute_path(
        os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    )
    root = root / "vllm-integration"
    root.mkdir(parents=True, exist_ok=True)
    scratch = absolute_path(tempfile.mkdtemp(prefix="vllm-gate-", dir=root))
    path = scratch / "tree"
    try:
        commit = commit_tree(tree, [], f"gate test tree: {label}")
        git("worktree", "add", "--detach", str(path), commit)
    except Exception:
        shutil.rmtree(scratch, ignore_errors=True)
        git("worktree", "prune", check=False)
        raise
    return scratch, path


def remove_checkout(scratch: Path, path: Path) -> None:
    """Remove a worktree materialised by `checkout_tree`, even after failure."""
    git("worktree", "remove", "--force", str(path), check=False)
    shutil.rmtree(path, ignore_errors=True)
    shutil.rmtree(scratch, ignore_errors=True)
    git("worktree", "prune", check=False)


def module_in_tree(worktree: Path, module: str) -> bool:
    """Tell whether the top-level module ships in this checkout."""
    top = module.split(".")[0]
    if not top:
        return False
    for prefix in (Path(), Path("src")):
        base = worktree / prefix
        if (base / top).exists() or (base / f"{top}.py").exists():
            return True
        if any(base.glob(f"{top}.*.so")) or any(base.glob(f"{top}.so")):
            return True
    return False


def missing_environment_module(
    worktree: Path,
    output: str,
    *,
    container: bool = False,
) -> str:
    """Return the missing module when a run failed only on the environment.

    Only a missing-module error (`ModuleNotFoundError: No module named 'x'`) is
    an environment gap, and only when none of the named modules ships in
    `worktree` as a package, `x.py` or an extension under its root or `src/`.
    A module the tree does ship is a candidate defect; an image supplies the
    dependencies on purpose, so a container run never excuses one. Every other
    error -- a symbol `ImportError`, `SyntaxError`, an assertion, a failing test
    -- stays the candidate's.
    """
    if container:
        return ""
    found = MISSING_MODULE.findall(output)
    if not found:
        return ""
    if any(module_in_tree(worktree, module) for module in found):
        return ""
    return found[-1]


def run_tests(
    test: Test,
    branch: str,
    repo: Path,
    plugin_root: Path | None,
    timeout: int,
    *,
    runner: Runner | None = None,
) -> dict[str, object]:
    """Run one declared pytest selection.

    A bare interpreter lacks the dependencies a vLLM selection imports, and
    pytest reports that as a collection/import interruption (exit 2, or 4 on a
    runner that maps it there) naming a module the checkout does not ship. Such
    a run is a SKIP labelled `environment gap: missing module <x>`, never a
    verdict on the candidate; with a container image, or for a module the tree
    ships, or for any other failure, the selection stays FAIL. A selection
    whose tests skip normally stays PASS, and one skipped at module level
    (pytest exit 5 with skipped items) stays SKIP.

    Args:
        test: the declared selection.
        branch: branch it belongs to, for the report.
        repo: root of this checkout, where `repo: fork` selections run.
        plugin_root: plugin checkout, where `repo: plugin` selections run.
        timeout: seconds before a selection is a failure.
        runner: how to run it; the gate uses this interpreter, the integration
            tool passes the venv or image it tests a candidate in.

    """
    entry: dict[str, object] = {
        "branch": branch,
        "repo": test.repo,
        "path": test.path,
        "k": test.k,
        "outcome": "PASS",
        "why": "",
        "seconds": 0.0,
    }
    if test.repo == "plugin" and plugin_root is None:
        entry["outcome"] = "SKIP"
        entry["why"] = f"plugin checkout absent ({test.describe()})"
        return entry
    cwd = absolute_path(repo if test.repo == "fork" else plugin_root)
    how = runner or Runner(python=sys.executable)
    command = how.command(cwd, ["-m", "pytest", "-p", "no:cacheprovider", test.path])
    if test.k:
        command += ["-k", test.k]
    started = time.monotonic()
    try:
        done = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        entry["seconds"] = round(time.monotonic() - started, 1)
        if done.returncode != 0:
            combined = done.stdout + done.stderr
            gap = ""
            if done.returncode in (2, 4):
                gap = missing_environment_module(
                    cwd, combined, container=bool(how.image)
                )
            if gap:
                entry["outcome"] = "SKIP"
                entry["why"] = f"environment gap: missing module {gap}"
            elif done.returncode == 5 and re.search(
                r"\b\d+ skipped\b", combined
            ):
                entry["outcome"] = "SKIP"
                entry["why"] = "pytest skipped every test (exit 5)"
            else:
                entry["outcome"] = "FAIL"
                entry["why"] = f"pytest exit {done.returncode}"
                entry["tail"] = "\n".join(combined.splitlines()[-25:])
    except subprocess.TimeoutExpired:
        entry["outcome"] = "FAIL"
        entry["why"] = f"pytest timed out after {timeout}s"
        entry["seconds"] = round(time.monotonic() - started, 1)
    return entry


def unlisted_branches(manifest: Manifest) -> list[str]:
    """Return pushed feat/* and parking/* branches the manifest does not declare."""
    out = git_out(
        "for-each-ref", "--format=%(refname:lstrip=3)", "refs/remotes/origin/feat/"
    )
    out += "\n" + git_out(
        "for-each-ref", "--format=%(refname:lstrip=3)", "refs/remotes/origin/parking/"
    )
    declared = set(manifest.by_name)
    return sorted(n for n in out.split() if n and n not in declared)


def markdown(
    reports: list[StepReport],
    summary: str,
    tag: str,
    runner: str = "",
    in_release: Iterable[branch_manifest.Branch] = (),
    marker_ref: str = "",
) -> str:
    """Render the report as markdown, for a log or for $GITHUB_STEP_SUMMARY."""
    lines = [f"## branch-fusion against `{tag}`", ""]
    already = list(in_release)
    if not reports and not already:
        lines += ["Nothing to check: the manifest declares no active branch.", ""]
    for report in reports:
        head = (
            f"`{report.name}` — {report.domain}, {report.status}, order {report.order}"
        )
        versus = report.versus_tag
        if versus is None:
            lines.append(f"- {head}: **not pushed**")
            continue
        state = (
            "CONFLICT" if versus.conflicted else ("ERROR" if versus.error else "clean")
        )
        lines.append(f"- {head}: `{state}` vs the tag")
        for path in versus.files:
            lines.append(f"    - `{path}`")
        if versus.error:
            lines.append(f"    - {versus.error}")
        for step in report.stack:
            if step.conflicted or step.error:
                lines.append(f"    - {step.label}: CONFLICT")
                for path in step.files:
                    lines.append(f"        - `{path}`")
        for test in report.tests:
            if test["outcome"] == "PASS":
                continue
            lines.append(
                f"    - test {test['repo']}:{test['path']}: "
                f"{test['outcome']} ({test['why']})"
            )
            for tail_line in str(test.get("tail", "")).splitlines()[-6:]:
                lines.append(f"        {tail_line}")
    for branch in already:
        lines.append(
            f"- `{branch.name}` — {branch.domain}, {branch.status}, "
            f"order {branch.order}: already in the release "
            f"(`{BRANCH_TRAILER}` in `{marker_ref}`), not re-checked"
        )
    inspected = [r for r in reports if r.tests]
    if inspected:
        passed = sum(1 for r in inspected for t in r.tests if t["outcome"] == "PASS")
        skipped = sum(1 for r in inspected for t in r.tests if t["outcome"] == "SKIP")
        total = sum(len(r.tests) for r in inspected)
        lines.append("")
        lines.append(
            f"pytest: {passed}/{total} passing selections, {skipped} skipped"
            + (f", run in {runner}" if runner else "")
        )
    lines += ["", summary, ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="branches.yaml", type=Path)
    parser.add_argument("--tag", default="", help="upstream tag; default: latest")
    parser.add_argument(
        "--remote", default="upstream", help="remote or URL of upstream"
    )
    parser.add_argument("--no-fetch", action="store_true", help="never go online")
    parser.add_argument("--no-simulation", action="store_true")
    parser.add_argument(
        "--tests",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="run declared tests",
    )
    parser.add_argument(
        "--container",
        default="",
        metavar="IMAGE",
        help=(
            "run the declared selections inside IMAGE; default: the manifest's "
            "integration_image, if it declares one"
        ),
    )
    parser.add_argument(
        "--no-container", action="store_true", help="test with this interpreter"
    )
    parser.add_argument(
        "--container-engine",
        default="",
        help=(
            f"podman or docker; default: the first of {list(CONTAINER_ENGINES)} on PATH"
        ),
    )
    parser.add_argument("--skip-gpu", action="store_true", help="skip needs_gpu tests")
    parser.add_argument("--plugin-root", type=Path, default=None)
    parser.add_argument("--test-timeout", type=int, default=1800)
    parser.add_argument("--strict", action="store_true", help="unlisted pushes fail")
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="write the full report, the per-branch verdict included",
    )
    parser.add_argument("--summary-markdown", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        manifest = branch_manifest.load(args.manifest)
    except branch_manifest.ManifestError as exc:
        print(f"branches.yaml: {exc}", file=sys.stderr)
        return 2

    try:
        tag = args.tag
        fetch = not args.no_fetch
        if not tag:
            candidates = remote_final_tags(args.remote) if fetch else final_tags()
            if not candidates:
                raise GateError(f"no upstream release tag found on {args.remote}")
            tag = candidates[-1]
        tag_commit = ensure_tag(tag, args.remote, fetch)
    except (GateError, subprocess.CalledProcessError) as exc:
        print(f"gate: {exc}", file=sys.stderr)
        return 2
    tag_title = f"{tag} ({tag_commit[:10]})"

    marked, marked_ref = release_markers(manifest)
    declared = manifest.checked()
    checked = tuple(b for b in declared if b.name not in marked)
    in_release = tuple(b for b in declared if b.name in marked)
    if declared and not marked_ref:
        print(
            f"warning: `{manifest.release}` is not in this checkout, so no "
            f"`{BRANCH_TRAILER}` marker could be read: every declared branch is "
            "checked, including the ones a release may already hold",
            file=sys.stderr,
        )
    reports: list[StepReport] = []
    by_name: dict[str, StepReport] = {}
    branch_refs: dict[str, str] = {}
    for branch in checked:
        report = StepReport(
            name=branch.name,
            domain=branch.domain,
            status=branch.status,
            order=branch.order,
        )
        ref = resolve_ref(branch.name)
        if ref is not None:
            report.ref = ref
            branch_refs[branch.name] = ref
        reports.append(report)
        by_name[branch.name] = report
    present = [r for r in reports if r.ref]

    resolver = DerivedBaseResolver(
        tag_commit, manifest, branch_refs, resolve_missing=True
    )
    tag_pairs: list[MergeRequest] = [
        (tag_commit, branch_refs[r.name]) for r in present
    ]
    edge_names = [
        (parent, child)
        for parent, child in branch_manifest.iter_ref_test_pairs(manifest)
        if parent in branch_refs and child in branch_refs
    ]
    edges: list[MergeRequest] = []
    for parent, child in edge_names:
        # Each declared edge is tested against that parent only: the child's
        # other declared parents land in the fold, not in this stack check, and
        # including them in the base would make their paths look deleted here.
        derived = derive_base(
            tag_commit,
            branch_refs[child],
            [(parent, branch_refs[parent])],
            label=f"{parent} -> {child}",
        )
        edges.append((branch_refs[parent], branch_refs[child], derived.commit))
    requests = tag_pairs + edges
    try:
        results = merge_batch(requests)
    except GateError as exc:
        print(f"{exc}; one merge-tree run per pair instead", file=sys.stderr)
        results = []
        for request in requests:
            base = request[2] if len(request) == 3 else None
            results.append(merge_one(request[0], request[1], base))

    for report, result in zip(present, results[: len(tag_pairs)]):
        result.label = f"vs {tag_title}"
        report.versus_tag = result
    for result, (parent, child) in zip(results[len(tag_pairs) :], edge_names):
        result.label = f"stack {parent} with {child}"
        by_name[child].stack.append(result)

    simulation: list[MergeResult] = []
    if len(branch_refs) > 1 and not args.no_simulation:
        ordered = [(r.name, branch_refs[r.name]) for r in present]
        simulation = simulate(
            ordered,
            tag_commit,
            manifest.overlay,
            manifest.release,
            resolver=resolver,
        )
        for (name, _ref), step in zip(ordered, simulation):
            by_name[name].stack.append(step)

    image = args.container or ("" if args.no_container else manifest.integration_image)
    runner: Runner | None = None
    if args.tests:
        try:
            runner = (
                container_runner(image, args.container_engine)
                if image
                else Runner(python=sys.executable)
            )
        except GateError as exc:
            print(f"gate: {exc}", file=sys.stderr)
            return 2
        plugin_root = absolute_path(args.plugin_root) if args.plugin_root else None
        try:
            for branch in checked:
                report = by_name[branch.name]
                checkout: tuple[Path, Path] | None = None
                try:
                    for test in branch.tests:
                        if test.needs_gpu and args.skip_gpu:
                            report.tests.append(
                                {
                                    "branch": branch.name,
                                    "repo": test.repo,
                                    "path": test.path,
                                    "k": test.k,
                                    "outcome": "SKIP",
                                    "why": "needs a ROCm runner",
                                    "seconds": 0.0,
                                }
                            )
                            continue
                        repo_for_test = plugin_root
                        if test.repo == "fork":
                            tree = (
                                report.versus_tag.tree
                                if report.versus_tag is not None
                                else ""
                            )
                            if not tree:
                                report.tests.append(
                                    {
                                        "branch": branch.name,
                                        "repo": test.repo,
                                        "path": test.path,
                                        "k": test.k,
                                        "outcome": "SKIP",
                                        "why": "no merged tree to test (branch missing)",
                                        "seconds": 0.0,
                                    }
                                )
                                continue
                            if checkout is None:
                                checkout = checkout_tree(tree, branch.name)
                            repo_for_test = checkout[1]
                        report.tests.append(
                            run_tests(
                                test,
                                branch.name,
                                repo_for_test if repo_for_test is not None else Path(),
                                plugin_root,
                                args.test_timeout,
                                runner=runner,
                            )
                        )
                finally:
                    if checkout is not None:
                        remove_checkout(*checkout)
        finally:
            runner.close()

    failures: list[str] = []
    for report in reports:
        failures.extend(f"{report.name}: {reason}" for reason in report.failing())

    unlisted = unlisted_branches(manifest)
    if unlisted:
        message = "pushed but not in branches.yaml: " + ", ".join(unlisted)
        if args.strict:
            failures.append(message)
        else:
            print(f"warning: {message}", file=sys.stderr)

    clean = len(present) - len([r for r in present if r.failing() != []])
    counted = (
        f"{len(declared)} declared for the fold, {len(checked)} to check, "
        f"{len(present)} pushed, {clean} clean, {len(failures)} failure(s)"
    )
    if in_release:
        counted += f"; {len(in_release)} already in the release"
    text = markdown(
        reports,
        counted,
        tag_title,
        runner.describe() if runner else "",
        in_release,
        marked_ref,
    )
    print(text)
    if args.summary_markdown:
        args.summary_markdown.write_text(text, encoding="utf-8")
    if args.json:
        started = time.time()
        args.json.write_text(
            json.dumps(
                {
                    "generated_unix": int(started),
                    "tag": tag,
                    "tag_commit": tag_commit,
                    "manifest": str(args.manifest),
                    "release": manifest.release,
                    "marker_ref": marked_ref,
                    "already_in_release": [b.name for b in in_release],
                    "branches": [
                        {
                            "name": r.name,
                            "domain": r.domain,
                            "status": r.status,
                            "order": r.order,
                            "ref": r.ref,
                            "versus_tag": _merge_dict(r.versus_tag),
                            "stack": [_merge_dict(m) for m in r.stack],
                            "tests": r.tests,
                            # The verdict per branch, not only the flat list
                            # below: one issue per failing branch is written
                            # from this by scripts/ci_report_issues.py, and
                            # recomputing it there would be a second opinion.
                            "failures": r.failing(),
                        }
                        for r in reports
                    ],
                    "simulation": [_merge_dict(m) for m in simulation],
                    "failures": failures,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    return 1 if failures else 0


def _merge_dict(result: MergeResult | None) -> dict[str, object] | None:
    if result is None:
        return None
    return {
        "label": result.label,
        "conflicted": result.conflicted,
        "tree": result.tree,
        "files": list(result.files),
        "error": result.error,
    }


if __name__ == "__main__":
    sys.exit(main())
