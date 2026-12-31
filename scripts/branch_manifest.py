"""Loader, validator and layout writer for `branches.yaml`.

The manifest is the only place that says which branch is what; this module is
shared by `scripts/branches_machete.py` (writes `.git/machete`) and by
`scripts/check_branch_fusion.py` (the merge/test gate), so the two can never
disagree about the rules.

See the header of `branches.yaml` for the schema.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

#: The areas a branch name may carry. `tests` is the one that names no code: a
#: branch whose whole change is an existing suite, which has no other domain to
#: be filed under without lying about what it touches.
DOMAINS = (
    "moe",
    "quant",
    "ar",
    "attn",
    "build",
    "ci",
    "docs",
    "perf",
    "tests",
    "kv",
    "lora",
    "capture",
    "mooncake",
)

#: Statuses the gate checks, for which a merge conflict or a failing test is
#: fatal, and which the fold considers.
#:
#: There is no "this one is already in the release" status, and there must not be:
#: that is not a fact about the branch, it is a fact about *a release*, and the
#: release states it itself -- a `Justai-Branch: <name>` trailer in its history.
#: A status would be a second copy of that fact, written by hand, wrong the day a
#: release branch is cut from a new tag (where nothing is folded yet). So the
#: fold and the gate subtract what the release's history marks, and a `ready`
#: branch is folded again on a release that does not hold it.
FATAL_STATUSES = frozenset({"active", "ready"})
#: The branch is over and abandoned: never folded, never checked.
PARKED_STATUSES = frozenset({"parked"})
#: Status the gate reports without failing: a known-broken branch is a fact.
WARN_STATUSES = frozenset({"blocked"})
#: CI-only work: the overlay is stripped from a release, so there is no source
#: change to fold and no Justai-Branch trailer to expect.
INFRA_STATUSES = frozenset({"infrastructure"})
#: Statuses a `.git/machete` reader is told not to rebase (`rebase=no`): a
#: finished branch waiting for its squash, and an abandoned one. Rebasing either
#: would rewrite the content an integration is about to take.
FROZEN_STATUSES = frozenset({"ready", "parked"})
#: A status this file used to accept. It is refused by name below, so a file that
#: still carries one is told why rather than silently reinterpreted.
RETIRED_STATUS = "merged"

TEST_REPOS = frozenset({"fork", "plugin"})
RELEASE_IMPACTS = frozenset({"feature", "fix"})

FEAT_NAME = re.compile(r"^feat/(?:(?P<domain>[^/]+)/)?(?P<slug>[^/]+)$")
PARKING_NAME = re.compile(r"^parking/(?:[^/]+/)?(?P<slug>[^/]+)$")
FINAL_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")

#: A release commit subject: stacked `[Tag]`s, one space, the description, then
#: the fork's marker. `docs/contributing/README.md` fixes the tag half upstream.
COMMIT_SUBJECT = re.compile(r"^(?:\[[^\[\]]+\])+ \S.* \(JUSTAI\)$")
#: What the subject must not carry: we invent no upstream PR number.
PR_NUMBER = re.compile(r"\(#\d+\)")
#: A subject longer than this is padded, not described; `git log --oneline` truncates.
COMMIT_SUBJECT_LIMIT = 72


class ManifestError(ValueError):
    """The manifest is malformed; the message names the offending entry."""


@dataclass(frozen=True)
class Test:
    """One pytest invocation declared by a branch."""

    repo: str
    path: str
    k: str | None = None
    needs_gpu: bool = False

    def describe(self) -> str:
        where = f"{self.repo}:{self.path}"
        if self.k:
            where += f" -k {self.k!r}"
        return where + (" [needs GPU]" if self.needs_gpu else "")


@dataclass(frozen=True)
class Branch:
    """One declared branch."""

    name: str
    domain: str
    status: str
    order: int
    depends_on: tuple[str, ...] = ()
    tests: tuple[Test, ...] = ()
    notes: str = ""
    epitaph: str = ""
    commit: str = ""
    body: str = ""
    release_impact: str = "feature"

    @property
    def message(self) -> str:
        """Return the whole message the release commit carries, verbatim.

        The manifest, not the tool, writes the history: a subject that follows
        upstream's tag convention and a body for what the diff cannot say.
        """
        return self.commit + (f"\n\n{self.body}" if self.body else "")

    @property
    def is_fatal(self) -> bool:
        return self.status in FATAL_STATUSES

    @property
    def is_parked(self) -> bool:
        return self.status in PARKED_STATUSES

    @property
    def is_frozen(self) -> bool:
        return self.status in FROZEN_STATUSES


@dataclass(frozen=True)
class Manifest:
    """The parsed manifest."""

    release: str
    upstream_tag: str
    plugin_repo: str
    branches: tuple[Branch, ...]
    by_name: Mapping[str, Branch]
    integration_image: str = ""
    overlay: tuple[str, ...] = ()

    def fatal(self) -> tuple[Branch, ...]:
        return tuple(b for b in self.branches if b.is_fatal)

    def checked(self) -> tuple[Branch, ...]:
        """Branches the gate and the fold consider, in integration order.

        This is the manifest's *candidate* set, not its verdict: both users then
        subtract what the release's history says it already holds
        (`check_branch_fusion.fold_markers`). Nothing here decides that a branch
        is in the release -- only its trailer does.
        """
        return tuple(sorted(self.fatal(), key=_sort_key))

    def parked(self) -> tuple[Branch, ...]:
        """Branches that are over; neither tool looks at them."""
        return tuple(sorted((b for b in self.branches if b.is_parked), key=_sort_key))


def _sort_key(branch: Branch) -> tuple[int, str]:
    return (branch.order, branch.name)


def _test_from_raw(raw: object, branch: str) -> Test:
    repo: object = "fork"
    path: object = None
    k: object = None
    gpu = False
    if isinstance(raw, str):
        path = raw
    elif isinstance(raw, Mapping):
        repo = raw.get("repo", "fork")
        path = raw.get("path")
        k = raw.get("k")
        gpu = bool(raw.get("needs_gpu", False))
    else:
        raise ManifestError(f"{branch}: a test entry must be a path or a mapping")
    if repo not in TEST_REPOS:
        raise ManifestError(f"{branch}: test repo must be one of {sorted(TEST_REPOS)}")
    if not isinstance(path, str) or not path:
        raise ManifestError(f"{branch}: test entry has no path")
    if path.startswith("/") or ".." in Path(path).parts:
        raise ManifestError(f"{branch}: test path must stay inside the repo: {path}")
    if k is not None and not isinstance(k, str):
        raise ManifestError(f"{branch}: -k expression must be a string")
    return Test(repo=str(repo), path=path, k=k, needs_gpu=gpu)


def _branch_from_raw(raw: object, index: int) -> Branch:
    if not isinstance(raw, Mapping):
        raise ManifestError(f"branch #{index} is not a mapping")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise ManifestError(f"branch #{index} has no name")
    feat, parking = FEAT_NAME.match(name), PARKING_NAME.match(name)
    if not (feat or parking):
        raise ManifestError(
            f"{name}: a branch is either feat/<domain>/<slug>, feat/<slug> "
            "(legacy) or parking/<slug>"
        )
    domain = raw.get("domain")
    if domain not in DOMAINS:
        raise ManifestError(f"{name}: domain must be one of {list(DOMAINS)}")
    if feat and feat.group("domain") and feat.group("domain") != domain:
        raise ManifestError(
            f"{name}: the domain in the name ({feat.group('domain')}) and in the "
            f"domain field ({domain}) disagree"
        )
    status = raw.get("status", "active")
    known = FATAL_STATUSES | PARKED_STATUSES | WARN_STATUSES | INFRA_STATUSES
    if status == RETIRED_STATUS:
        raise ManifestError(
            f"{name}: status `{RETIRED_STATUS}` is not part of the schema. Whether a "
            "branch is in the release is a `Justai-Branch` trailer in that release's "
            "history, not a line here; declare what the branch is (`ready` when it "
            "is finished and waiting for its squash)"
        )
    if status not in known:
        raise ManifestError(f"{name}: status must be one of {sorted(known)}")
    order = raw.get("order", 1000)
    if not isinstance(order, int) or isinstance(order, bool):
        raise ManifestError(f"{name}: order must be an integer")
    depends_on = raw.get("depends_on") or []
    if not isinstance(depends_on, list) or any(
        not isinstance(d, str) for d in depends_on
    ):
        raise ManifestError(f"{name}: depends_on must be a list of branch names")
    if name in depends_on:
        raise ManifestError(f"{name}: a branch cannot depend on itself")
    tests_raw = raw.get("tests") or []
    if not isinstance(tests_raw, list):
        raise ManifestError(f"{name}: tests must be a list")
    epitaph = raw.get("epitaph") or ""
    if status == "parked" and not epitaph:
        raise ManifestError(f"{name}: a parked branch needs an epitaph")
    commit = _commit_from_raw(raw.get("commit"), name, status)
    body = str(raw.get("body") or "").strip()
    release_impact = raw.get("release_impact", "feature")
    if release_impact not in RELEASE_IMPACTS:
        raise ManifestError(
            f"{name}: release_impact must be feature or fix; omitting it means feature, "
            "so a new release branch is required after the current release is tagged"
        )
    return Branch(
        name=name,
        domain=domain,
        status=status,
        order=order,
        depends_on=tuple(depends_on),
        tests=tuple(_test_from_raw(t, name) for t in tests_raw),
        notes=str(raw.get("notes") or ""),
        epitaph=str(epitaph),
        commit=commit,
        body=body,
        release_impact=str(release_impact),
    )


def _commit_from_raw(raw: object, name: str, status: str) -> str:
    """Validate the release subject of one branch.

    A branch that is folded into the release becomes exactly one commit, so its
    subject is part of the manifest rather than something the tool composes from
    `notes`: two branches folded by the same tool are still two different
    changes, and `squash <name>: <note>` said neither what the change was nor
    what area it touched. Required for `active`/`ready` -- the statuses the fold
    looks at -- and refused there without it, so an entry cannot reach the
    release with a message nobody wrote.
    """
    if raw is None or raw == "":
        if status in FATAL_STATUSES:
            raise ManifestError(
                f"{name}: status {status} needs a `commit:` subject, the one its "
                "squash commit will carry"
            )
        return ""
    if not isinstance(raw, str):
        raise ManifestError(f"{name}: commit must be a string")
    subject = raw.strip()
    if "\n" in subject:
        raise ManifestError(f"{name}: commit is a subject; a multi-line text is body")
    if not COMMIT_SUBJECT.match(subject):
        raise ManifestError(
            f"{name}: commit must read `[Type][Scope] Description (JUSTAI)` with the "
            f"tags stacked without spaces: {subject!r}"
        )
    if PR_NUMBER.search(subject):
        raise ManifestError(
            f"{name}: commit carries an upstream PR number: the release is not that "
            f"PR, so no `(#NNNN)` is invented here: {subject!r}"
        )
    if len(subject) > COMMIT_SUBJECT_LIMIT:
        raise ManifestError(
            f"{name}: commit is {len(subject)} characters, over the "
            f"{COMMIT_SUBJECT_LIMIT} a `git log --oneline` shows: {subject!r}"
        )
    return subject


def load(path: str | Path) -> Manifest:
    """Read and validate a manifest file.

    Args:
        path: YAML file to read.

    Returns:
        The parsed manifest, with every cross-reference checked.

    Raises:
        ManifestError: the file is malformed or an entry contradicts another.

    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ManifestError("the manifest must be a mapping at the top level")
    if raw.get("version") != 1:
        raise ManifestError(f"unsupported manifest version: {raw.get('version')!r}")
    release = raw.get("release")
    if not isinstance(release, str) or not release.startswith("release/"):
        raise ManifestError("release must be a branch named release/<tag>+justaiN")
    entries = raw.get("branches") or []
    if not isinstance(entries, list):
        raise ManifestError("branches must be a list")
    branches = tuple(_branch_from_raw(e, i) for i, e in enumerate(entries))
    by_name = {b.name: b for b in branches}
    if len(by_name) != len(branches):
        raise ManifestError("two entries share the same branch name")
    if release in by_name:
        raise ManifestError(f"{release} is the release; it is not a feature")
    for branch in branches:
        for parent in branch.depends_on:
            if parent not in by_name:
                raise ManifestError(
                    f"{branch.name}: depends_on {parent} is not declared"
                )
    _check_acyclic(branches)
    return Manifest(
        release=release,
        upstream_tag=str(raw.get("upstream_tag") or ""),
        plugin_repo=str(raw.get("plugin_repo") or ""),
        integration_image=str(raw.get("integration_image") or ""),
        overlay=_overlay_from_raw(raw.get("overlay")),
        branches=branches,
        by_name=by_name,
    )


def _overlay_from_raw(raw: object) -> tuple[str, ...]:
    """Validate the paths the release never carries.

    The CI overlay lives on `justai/ci` and nowhere else, so a fold must not let
    a branch that was cut from the old release re-introduce it. The list is
    written here rather than read from the CI branch: a tool that inferred it
    from its own checkout would silently stop stripping the day it was run from
    another ref.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list) or any(not isinstance(p, str) for p in raw):
        raise ManifestError("overlay must be a list of repository-relative paths")
    for path in raw:
        if path.startswith("/") or ".." in Path(path).parts or not path.strip():
            raise ManifestError(f"overlay path must stay inside the repo: {path!r}")
    return tuple(raw)


def _check_acyclic(branches: Iterable[Branch]) -> None:
    by_name = {b.name: b for b in branches}
    for start in by_name:
        seen, cursor = set(), start
        while cursor in by_name:
            if cursor in seen:
                raise ManifestError(f"depends_on forms a cycle through {cursor}")
            seen.add(cursor)
            parents = by_name[cursor].depends_on
            if not parents:
                break
            cursor = parents[0]
            if cursor in seen:
                raise ManifestError(f"depends_on forms a cycle through {cursor}")


def primary_parent(branch: Branch) -> str | None:
    """Return the parent a `.git/machete` layout can draw under, if any."""
    return branch.depends_on[0] if branch.depends_on else None


def annotation(branch: Branch) -> str:
    """Build the `.git/machete` annotation of one branch.

    git-machete reads `push=no` / `rebase=no` / `slide-out=no` as qualifiers and
    treats the rest as free text, so the domain and the status are written as
    plain words, and a finished (`ready`) or abandoned (`parked`) branch gets
    `rebase=no` rather than being rebased under a moving parent.
    """
    words = [branch.domain, branch.status]
    if branch.tests:
        words.append(f"tests={len(branch.tests)}")
    if len(branch.depends_on) > 1:
        words.append("merge=" + ",".join(branch.depends_on[1:]))
    if branch.is_frozen:
        words.append("rebase=no")
    return " ".join(words)


def layout(manifest: Manifest) -> str:
    """Render the manifest as a `.git/machete` branch layout.

    Indentation encodes parent/child from `depends_on`. A branch with several
    parents is drawn once, under its first one; git-machete layouts are forests,
    so the other parents only survive in the annotation (`merge=...`).

    Args:
        manifest: the parsed manifest.

    Returns:
        The full text of the layout file, ready to be written verbatim.

    """
    children: dict[str | None, list[Branch]] = {}
    for branch in manifest.branches:
        children.setdefault(primary_parent(branch), []).append(branch)
    for siblings in children.values():
        siblings.sort(key=_sort_key)
    lines: list[str] = []
    seen: set[str] = set()
    _emit(manifest.release, 0, children, manifest.by_name, lines, seen)
    for orphan in children.get(None, []):
        _emit(orphan.name, 1, children, manifest.by_name, lines, seen)
    return "\n".join(lines) + "\n"


def _emit(
    name: str,
    depth: int,
    children: Mapping[str | None, list[Branch]],
    by_name: Mapping[str, Branch],
    lines: list[str],
    seen: set[str],
) -> None:
    if name in seen:
        return
    seen.add(name)
    branch = by_name.get(name)
    ann = annotation(branch) if branch else ""
    lines.append(("    " * depth + name + ("  " + ann if ann else "")).rstrip())
    for child in children.get(name, []):
        _emit(child.name, depth + 1, children, by_name, lines, seen)


def iter_ref_test_pairs(manifest: Manifest) -> Iterator[tuple[str, str]]:
    """Yield (parent, child) pairs that must merge together."""
    for branch in manifest.branches:
        for parent in branch.depends_on:
            yield parent, branch.name


__all__ = [
    "DOMAINS",
    "Branch",
    "Manifest",
    "ManifestError",
    "Test",
    "annotation",
    "iter_ref_test_pairs",
    "layout",
    "load",
    "primary_parent",
]
