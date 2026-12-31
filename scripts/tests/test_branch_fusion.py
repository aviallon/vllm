"""Scratch-repository proofs for the branch-fusion gate and the fold.

They pin the two defects that made the gate report false conflicts on the
v0.36.0 fold: stack edges requested by branch name (absent locally) instead of
their resolved refs, and a fold that had no derived merge base for a branch
stacked on declared parents.
"""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import branch_manifest
import check_branch_fusion as gate
import integrate_release as integrate

ROOT = Path(__file__).resolve().parents[2]
IDENT = ("Test", "test@example.invalid")


def git(repo: Path, *args: str, check: bool = True) -> str:
    done = subprocess.run(
        (
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "tag.gpgsign=false",
            *args,
        ),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if check and done.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {done.stderr}")
    return done.stdout.strip()


def write_files(repo: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def commit(repo: Path, files: dict[str, str], message: str) -> str:
    write_files(repo, files)
    git(repo, "add", "--", *files)
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-b", "main")
    return path


def branch_from(repo: Path, base: str, branch: str, files: dict[str, str], msg: str) -> str:
    git(repo, "checkout", "-B", branch, base)
    return commit(repo, files, msg)


def manifest_of(
    path: Path,
    *entries: dict,
    release: str = "release/v0.36.0+justai1",
    tag: str = "v0.36.0",
) -> Path:
    import yaml

    path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "release": release,
                "upstream_tag": tag,
                "branches": list(entries),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def entry(name: str, order: int, depends_on: list[str] | None = None) -> dict:
    return {
        "name": name,
        "domain": "ci",
        "status": "ready",
        "commit": f"[CI] {name} (JUSTAI)",
        "order": order,
        "depends_on": depends_on or [],
    }


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = init_repo(tmp_path / "repo")
    write_files(root, {"base.txt": "base\n"})
    git(root, "add", "--", "base.txt")
    git(root, "commit", "-m", "base")
    git(root, "tag", "v0.36.0")
    monkeypatch.chdir(root)
    return root


def test_stack_edges_use_resolved_refs_not_local_branch_names(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    parent = branch_from(
        repo, tag, "tmp-parent", {"parent.py": "PARENT = 1\n"}, "parent"
    )
    child = branch_from(repo, tag, "tmp-child", {"child.py": "CHILD = 1\n"}, "child")
    # Only the remote refs exist: the names themselves do not resolve locally,
    # which is exactly the v0.36.0 CI checkout.  Asking merge-tree by name
    # produced an empty-file false conflict there.
    git(repo, "update-ref", "refs/remotes/origin/feat/ci/parent", parent)
    git(repo, "update-ref", "refs/remotes/origin/feat/ci/child", child)
    git(repo, "checkout", "--detach", tag)
    git(repo, "branch", "-D", "tmp-parent", "tmp-child")
    manifest = manifest_of(
        tmp_path / "branches.yaml",
        entry("feat/ci/parent", 10),
        entry("feat/ci/child", 20, ["feat/ci/parent"]),
    )
    report = tmp_path / "gate.json"
    monkeypatch.chdir(repo)
    rc = gate.main(
        [
            "--manifest",
            str(manifest),
            "--tag",
            "v0.36.0",
            "--no-fetch",
            "--json",
            str(report),
        ]
    )
    data = json.loads(report.read_text())
    assert rc == 0, data["failures"]
    assert data["failures"] == []
    child_report = next(b for b in data["branches"] if b["name"] == "feat/ci/child")
    assert child_report["failures"] == []
    assert all(not step["conflicted"] for step in child_report["stack"])


def test_merge_batch_accepts_explicit_base_per_line(repo: Path) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    parent = branch_from(
        repo, tag, "tmp-parent", {"shared.txt": "parent\n"}, "parent"
    )
    child = branch_from(
        repo, tag, "tmp-child", {"shared.txt": "parent\nchild\n"}, "child"
    )
    derived = gate.derive_base(tag, child, [("parent", parent)])
    natural = gate.merge_one(parent, child)
    assert natural.conflicted  # both rewrote shared.txt from the tag
    batched = gate.merge_batch(
        [(tag, parent), (parent, child, derived.commit), (tag, child)]
    )
    assert len(batched) == 3
    assert not batched[1].conflicted
    assert batched[1].tree


def test_derived_base_multi_parent_keeps_parent_only_paths_and_cleans_merge(
    repo: Path,
) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    write_files(repo, {"shared_a.txt": "tag a\n", "shared_b.txt": "tag b\n"})
    git(repo, "add", "--", "shared_a.txt", "shared_b.txt")
    git(repo, "commit", "-m", "add shared files")
    tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", tag)

    p1 = branch_from(
        repo,
        tag,
        "tmp-p1",
        {"shared_a.txt": "p1 a\n", "p1_only.txt": "only p1\n"},
        "p1",
    )
    p2 = branch_from(
        repo,
        tag,
        "tmp-p2",
        {"shared_b.txt": "p2 b\n", "p2_only.txt": "only p2\n"},
        "p2",
    )
    child = branch_from(
        repo,
        tag,
        "tmp-child",
        {
            "shared_a.txt": "p1 a\nchild a\n",
            "shared_b.txt": "p2 b\n",
            "child_only.txt": "only child\n",
        },
        "child",
    )

    # A tree holding both parents, as the fold has after folding them in order.
    combined = branch_from(
        repo,
        tag,
        "tmp-combined",
        {
            "shared_a.txt": "p1 a\n",
            "shared_b.txt": "p2 b\n",
            "p1_only.txt": "only p1\n",
            "p2_only.txt": "only p2\n",
        },
        "combined parents",
    )

    derived = gate.derive_base(
        tag, child, [("p1", p1), ("p2", p2)], label="child"
    )
    assert derived.paths == ("shared_a.txt", "shared_b.txt")
    assert derived.parents == ("p1", "p2")
    assert dict(derived.provenance) == {
        "shared_a.txt": "p1",
        "shared_b.txt": "p2",
    }
    assert git(repo, "show", f"{derived.tree}:shared_a.txt") == "p1 a"
    assert git(repo, "show", f"{derived.tree}:shared_b.txt") == "p2 b"
    # Parent-only paths stay at the tag in the base, never at a parent tip.
    for path in ("p1_only.txt", "p2_only.txt"):
        assert (
            subprocess.run(
                ("git", "-C", str(repo), "cat-file", "-e", f"{derived.tree}:{path}"),
                capture_output=True,
                check=False,
            ).returncode
            != 0
        )

    # Without the derived base, both sides rewrote shared_a.txt from the tag.
    assert gate.merge_one(combined, child).conflicted
    merged = gate.merge_one(combined, child, derived.commit)
    assert not merged.conflicted
    listing = git(repo, "ls-tree", "-r", "--name-only", merged.tree).splitlines()
    assert "p1_only.txt" in listing
    assert "p2_only.txt" in listing
    assert "child_only.txt" in listing
    assert git(repo, "show", f"{merged.tree}:shared_a.txt") == "p1 a\nchild a"
    assert git(repo, "show", f"{merged.tree}:shared_b.txt") == "p2 b"


def test_derived_base_multiple_parents_same_path_is_deterministic(repo: Path) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    p1 = branch_from(repo, tag, "tmp-p1", {"same.txt": "p1\n"}, "p1")
    p2 = branch_from(repo, tag, "tmp-p2", {"same.txt": "p2\n"}, "p2")
    matching = branch_from(repo, tag, "tmp-matching", {"same.txt": "p2\n"}, "same p2")
    distinct = branch_from(repo, tag, "tmp-distinct", {"same.txt": "child\n"}, "own")

    # A parent whose entry matches the child wins over the first parent.
    picked = gate.derive_base(
        tag, matching, [("p1", p1), ("p2", p2)], label="matching"
    )
    assert dict(picked.provenance) == {"same.txt": "p2"}
    assert git(repo, "show", f"{picked.tree}:same.txt") == "p2"

    # When no parent matches and the content distance ties, the first declared
    # parent is the deterministic winner, and reversing the order changes it.
    first = gate.derive_base(
        tag, distinct, [("p1", p1), ("p2", p2)], label="distinct"
    )
    second = gate.derive_base(
        tag, distinct, [("p2", p2), ("p1", p1)], label="distinct"
    )
    assert dict(first.provenance) == {"same.txt": "p1"}
    assert dict(second.provenance) == {"same.txt": "p2"}
    assert first.tree == gate.derive_base(
        tag, distinct, [("p1", p1), ("p2", p2)], label="distinct"
    ).tree


def test_derived_base_follows_the_content_chain_not_the_first_parent(
    repo: Path,
) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    write_files(repo, {"shared.txt": "tag\n"})
    git(repo, "add", "--", "shared.txt")
    git(repo, "commit", "-m", "shared")
    tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", tag)

    p1 = branch_from(
        repo,
        tag,
        "tmp-p1",
        {"shared.txt": "p1\n", "p1_only.txt": "only p1\n"},
        "p1",
    )
    p2 = branch_from(
        repo,
        p1,
        "tmp-p2",
        {"shared.txt": "p1\np2\n", "p2_only.txt": "only p2\n"},
        "p2",
    )
    child = branch_from(
        repo,
        tag,
        "tmp-child",
        {"shared.txt": "p1\np2\nchild\n", "child_only.txt": "only child\n"},
        "child",
    )
    left = p2

    derived = gate.derive_base(
        tag, child, [("p1", p1), ("p2", p2)], label="child"
    )
    assert dict(derived.provenance) == {"shared.txt": "p2"}
    assert git(repo, "show", f"{derived.tree}:shared.txt") == "p1\np2"
    assert derived.tree != git(repo, "rev-parse", f"{p2}^{{tree}}")
    for path in ("p1_only.txt", "p2_only.txt"):
        assert (
            subprocess.run(
                ("git", "-C", str(repo), "cat-file", "-e", f"{derived.tree}:{path}"),
                capture_output=True,
                check=False,
            ).returncode
            != 0
        )
    # The old first-parent rule would have used p1 and conflicted here.
    assert gate.merge_one(left, child, p1).conflicted
    merged = gate.merge_one(left, child, derived.commit)
    assert not merged.conflicted
    assert git(repo, "show", f"{merged.tree}:shared.txt") == "p1\np2\nchild"
    listing = git(repo, "ls-tree", "-r", "--name-only", merged.tree).splitlines()
    assert "p2_only.txt" in listing
    assert "child_only.txt" in listing


def test_derived_base_incomparable_parents_pick_the_closest_content(
    repo: Path,
) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    write_files(repo, {"shared.txt": "one\ntwo\nthree\n"})
    git(repo, "add", "--", "shared.txt")
    git(repo, "commit", "-m", "shared")
    tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", tag)

    p1 = branch_from(
        repo,
        tag,
        "tmp-p1",
        {
            "shared.txt": "one\ntwo-p1\nthree\n",
            "p1_only.txt": "only p1\n",
        },
        "p1",
    )
    p2 = branch_from(
        repo,
        tag,
        "tmp-p2",
        {
            "shared.txt": "one\ntwo-p2\nthree\n",
            "p2_only.txt": "only p2\n",
        },
        "p2",
    )
    child = branch_from(
        repo,
        p2,
        "tmp-child",
        {"shared.txt": "one\ntwo-child\nthree\n"},
        "child",
    )
    left = p2

    # p1 is declared first but p2 is the closer content.
    derived = gate.derive_base(
        tag, child, [("p1", p1), ("p2", p2)], label="child"
    )
    assert dict(derived.provenance)["shared.txt"] == "p2"
    assert git(repo, "show", f"{derived.tree}:shared.txt") == "one\ntwo-p2\nthree"
    # The old first-parent rule would have used p1 and conflicted here.
    assert gate.merge_one(left, child, p1).conflicted
    merged = gate.merge_one(left, child, derived.commit)
    assert not merged.conflicted
    assert git(repo, "show", f"{merged.tree}:shared.txt") == "one\ntwo-child\nthree"


def test_derived_base_prefers_the_parent_matching_the_fold_left(
    repo: Path,
) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    write_files(repo, {"shared.txt": "tag\n"})
    git(repo, "add", "--", "shared.txt")
    git(repo, "commit", "-m", "shared")
    tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", tag)

    p1 = branch_from(
        repo,
        tag,
        "tmp-p1",
        {"shared.txt": "p1\n", "p1_only.txt": "only p1\n"},
        "p1",
    )
    p2 = branch_from(
        repo,
        tag,
        "tmp-p2",
        {"shared.txt": "p2\n", "p2_only.txt": "only p2\n"},
        "p2",
    )
    child = branch_from(
        repo,
        tag,
        "tmp-child",
        {
            "shared.txt": "p1\np2\nchild\n",
            "child_only.txt": "only child\n",
        },
        "child",
    )
    left = branch_from(
        repo,
        tag,
        "tmp-left",
        {"shared.txt": "p2\n", "p1_only.txt": "only p1\n"},
        "fold left",
    )

    without_left = gate.derive_base(
        tag, child, [("p1", p1), ("p2", p2)], label="child"
    )
    assert dict(without_left.provenance)["shared.txt"] == "p1"
    with_left = gate.derive_base(
        tag, child, [("p1", p1), ("p2", p2)], label="child", left=left
    )
    assert dict(with_left.provenance)["shared.txt"] == "p2"
    assert with_left.paths == ("shared.txt",)
    assert git(repo, "show", f"{with_left.tree}:shared.txt") == "p2"
    for path in ("p1_only.txt", "p2_only.txt"):
        assert (
            subprocess.run(
                ("git", "-C", str(repo), "cat-file", "-e", f"{with_left.tree}:{path}"),
                capture_output=True,
                check=False,
            ).returncode
            != 0
        )
    merged = gate.merge_one(left, child, with_left.commit)
    assert not merged.conflicted
    assert git(repo, "show", f"{merged.tree}:shared.txt") == "p1\np2\nchild"
    assert with_left.tree == gate.derive_base(
        tag, child, [("p1", p1), ("p2", p2)], label="child", left=left
    ).tree


def test_derived_base_binary_conflict_is_deterministic(repo: Path) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    (repo / "data.bin").write_bytes(b"\x00\x01\x02")
    git(repo, "add", "--", "data.bin")
    git(repo, "commit", "-m", "binary")
    tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", tag)

    p1 = branch_from(
        repo, tag, "tmp-p1", {"data.bin": "\x00\x01\x03"}, "p1"
    )
    child = branch_from(
        repo, tag, "tmp-child", {"data.bin": "\x00\x01\x04"}, "child"
    )

    distances = gate.content_distances(child, p1, ("data.bin",))
    assert set(distances) == {"data.bin"}
    first = gate.derive_base(tag, child, [("p1", p1)], label="child")
    second = gate.derive_base(tag, child, [("p1", p1)], label="child")
    assert first.tree == second.tree
    assert dict(first.provenance) == {"data.bin": "p1"}


def test_derived_base_is_the_tag_without_a_parent_changing_a_child_path(
    repo: Path,
) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    parent = branch_from(
        repo, tag, "tmp-parent", {"parent_only.txt": "parent\n"}, "parent"
    )
    child = branch_from(repo, tag, "tmp-child", {"child_only.txt": "child\n"}, "child")
    no_parent = gate.derive_base(tag, child)
    disjoint = gate.derive_base(tag, child, [("parent", parent)])
    tag_tree = git(repo, "rev-parse", f"{tag}^{{tree}}")
    assert no_parent.commit == tag
    assert no_parent.tree == tag_tree
    assert no_parent.paths == ()
    assert disjoint.commit == tag
    assert disjoint.tree == tag_tree
    assert disjoint.paths == ()
    assert disjoint.parents == ()


def test_build_candidate_uses_derived_base_and_stops_at_first_conflict(
    repo: Path, tmp_path: Path,
) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    write_files(repo, {"shared.txt": "tag\n"})
    git(repo, "add", "--", "shared.txt")
    git(repo, "commit", "-m", "shared")
    tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", tag)

    parent = branch_from(
        repo,
        tag,
        "feat/ci/parent",
        {"shared.txt": "parent\n", "parent_only.txt": "p\n"},
        "parent",
    )
    child = branch_from(
        repo,
        tag,
        "feat/ci/child",
        {"shared.txt": "parent\nchild\n", "child_only.txt": "c\n"},
        "child",
    )
    blocker = branch_from(
        repo, tag, "feat/ci/blocker", {"shared.txt": "blocker\n"}, "blocker"
    )
    later = branch_from(
        repo, tag, "feat/ci/later", {"later_only.txt": "l\n"}, "later"
    )
    manifest_path = manifest_of(
        tmp_path / "branches.yaml",
        entry("feat/ci/parent", 10),
        entry("feat/ci/child", 20, ["feat/ci/parent"]),
        entry("feat/ci/blocker", 30),
        entry("feat/ci/later", 40),
    )
    manifest = branch_manifest.load(manifest_path)
    refs = {
        "feat/ci/parent": parent,
        "feat/ci/child": child,
        "feat/ci/blocker": blocker,
        "feat/ci/later": later,
    }

    # Parent + child fold cleanly through the derived base, preserving the
    # parent-only path.  Then `blocker` conflicts and `later` is not attempted.
    steps, tip = integrate.build_candidate(
        list(manifest.checked()),
        tag,
        IDENT,
        False,
        (),
        manifest.release,
        manifest=manifest,
        branch_refs=refs,
        tag=tag,
    )
    assert [step.name for step in steps] == [
        "feat/ci/parent",
        "feat/ci/child",
        "feat/ci/blocker",
    ]
    assert not steps[0].conflicted and steps[0].folded()
    assert not steps[1].conflicted and steps[1].folded()
    assert steps[2].conflicted
    listing = git(repo, "ls-tree", "-r", "--name-only", tip).splitlines()
    assert "parent_only.txt" in listing
    assert "child_only.txt" in listing
    assert git(repo, "show", f"{tip}:shared.txt") == "parent\nchild"

    # The same fold without the derived base conflicts on the child step,
    # which proves the test above discriminates on the resolver.
    bad = gate.merge_one(parent, child)
    assert bad.conflicted


def test_base_for_and_simulate_use_the_derived_base(repo: Path, tmp_path: Path) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    write_files(repo, {"shared.txt": "tag\n"})
    git(repo, "add", "--", "shared.txt")
    git(repo, "commit", "-m", "shared")
    tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", tag)
    parent = branch_from(
        repo,
        tag,
        "tmp-parent",
        {"shared.txt": "parent\n", "parent_only.txt": "p\n"},
        "parent",
    )
    child = branch_from(
        repo,
        tag,
        "tmp-child",
        {"shared.txt": "parent\nchild\n", "child_only.txt": "c\n"},
        "child",
    )
    manifest = branch_manifest.load(
        manifest_of(
            tmp_path / "branches.yaml",
            entry("feat/ci/parent", 10),
            entry("feat/ci/child", 20, ["feat/ci/parent"]),
        )
    )
    refs = {"feat/ci/parent": parent, "feat/ci/child": child}
    resolver = gate.DerivedBaseResolver(tag, manifest, refs)
    derived = resolver.for_branch("feat/ci/child")
    assert derived is not None and derived.commit != tag
    assert (
        gate.base_for(
            "feat/ci/child",
            manifest.release,
            tag,
            tag=tag,
            resolver=resolver,
        )
        == derived.commit
    )
    assert (
        gate.base_for(
            "feat/ci/child",
            manifest.release,
            tag,
            tag=tag,
            manifest=manifest,
            branch_refs=refs,
        )
        == derived.commit
    )
    steps = gate.simulate(
        [("feat/ci/parent", parent), ("feat/ci/child", child)],
        tag,
        (),
        manifest.release,
        manifest=manifest,
        branch_refs=refs,
    )
    assert len(steps) == 2
    assert all(not step.conflicted and not step.error for step in steps)
    listing = git(repo, "ls-tree", "-r", "--name-only", steps[-1].tree).splitlines()
    assert "parent_only.txt" in listing
    assert "child_only.txt" in listing
    assert git(repo, "show", f"{steps[-1].tree}:shared.txt") == "parent\nchild"


def test_simulation_is_linear_and_does_not_false_conflict_on_two_merge_bases(
    repo: Path, tmp_path: Path
) -> None:
    tag = git(repo, "rev-parse", "v0.36.0")
    write_files(repo, {"shared.txt": "tag\n"})
    git(repo, "add", "--", "shared.txt")
    git(repo, "commit", "-m", "tag shared")
    tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", tag)
    # An unrelated lineage that a replayed branch still carries in its parents.
    git(repo, "checkout", "--orphan", "old")
    git(repo, "rm", "-rf", ".")
    old = commit(repo, {"old.txt": "old\n", "shared.txt": "old\n"}, "old root")
    # Earlier branch: contains the unrelated root as a second parent, while its
    # tree is the tag plus its own file (as a replayed merge commit is).
    git(repo, "checkout", "-B", "early", tag)
    write_files(repo, {"early.txt": "early\n"})
    git(repo, "add", "--", "early.txt")
    tree = git(repo, "write-tree")
    early = git(repo, "commit-tree", tree, "-p", tag, "-p", old, "-m", "early")
    # Later branch: a merge commit of a descendant of the old lineage with the
    # tag, changing shared.txt. With the base at the tag it is a clean change.
    git(repo, "checkout", "old")
    descendant = commit(repo, {"desc.txt": "desc\n"}, "descendant")
    git(repo, "checkout", "-B", "late", tag)
    write_files(repo, {"shared.txt": "late\n"})
    git(repo, "add", "--", "shared.txt")
    tree = git(repo, "write-tree")
    late = git(repo, "commit-tree", tree, "-p", tag, "-p", descendant, "-m", "late")
    steps = gate.simulate([("feat/ci/early", early), ("feat/ci/late", late)], tag)
    assert len(steps) == 2
    assert all(not step.conflicted for step in steps), steps
    assert git(repo, "show", f"{steps[-1].tree}:shared.txt") == "late"
    # A real content conflict is still reported.
    git(repo, "checkout", "-B", "rival", tag)
    write_files(repo, {"shared.txt": "rival\n"})
    git(repo, "add", "--", "shared.txt")
    rival = commit(repo, {"shared.txt": "rival\n"}, "rival")
    git(repo, "checkout", "-B", "winner", tag)
    winner = commit(repo, {"shared.txt": "winner\n"}, "winner")
    bad = gate.simulate([("feat/ci/winner", winner), ("feat/ci/rival", rival)], tag)
    assert bad[-1].conflicted


def test_the_manifest_declares_the_v0360_stack_dependencies() -> None:
    manifest = branch_manifest.load(ROOT / "branches.yaml")
    expected = {
        "feat/moe/w4a8-hip-gfx90a": ("feat/perf/dense-path-n",),
        "feat/perf/mhc-elementwise-fusion": ("feat/perf/hc-ar-fused-seam",),
        "feat/build/justai-image-census": ("feat/build/justai-image",),
        "feat/build/justai-image-digest": ("feat/build/justai-image-census",),
        "feat/quant/act-rot128": (
            "feat/moe/w4a8-hip-gfx90a",
            "feat/build/justai-image",
        ),
        "feat/quant/w4a8-lora-guard": (
            "feat/moe/w4a8-hip-gfx90a",
            "feat/quant/act-rot128",
        ),
        "feat/moe/w4a8-lora": (
            "feat/moe/w4a8-hip-gfx90a",
            "feat/quant/act-rot128",
            "feat/quant/w4a8-lora-guard",
        ),
        "feat/docs/agents-release-one-commit": ("feat/docs/agents-justai",),
        "feat/tests/moe-w4a8-integration-v5": ("feat/moe/w4a8-hip-gfx90a",),
        "feat/build/parser-reopened-block": ("feat/build/parser-tolerance",),
        "feat/moe/w4a8-lora-serve": (
            "feat/moe/w4a8-lora",
            "feat/quant/act-rot128",
        ),
        "feat/moe/w4a8-lora-delta-perf": (
            "feat/moe/w4a8-lora-serve",
            "feat/quant/act-rot128",
        ),
        "feat/build/parser-wild-calls": ("feat/build/parser-reopened-block",),
        "feat/moe/w4a8-prefill-tile": (
            "feat/moe/w4a8-lora-dense-perf",
            "feat/quant/act-rot128",
        ),
        "feat/moe/prefill-warmup-oom": ("feat/perf/mhc-elementwise-fusion",),
        "feat/perf/qsa-splitk-prefill": ("feat/perf/qsa-prefill-tile",),
        "feat/build/mooncake-hip-gfx90a": ("feat/build/justai-image-digest",),
        "feat/perf/prefill-moe-fp16-stack": (
            "feat/moe/w4a8-prefill-tile",
            "feat/build/mooncake-hip-gfx90a",
            "feat/build/prompt-progress",
        ),
        "feat/perf/octave-k3v4-lora": (
            "feat/build/justai-image-census",
            "feat/perf/prefill-moe-fp16-stack",
        ),
        "feat/ci/release-image-provenance": (
            "feat/build/mooncake-hip-gfx90a",
            "feat/quant/act-rot128",
            "feat/perf/octave-k3v4-lora",
        ),
    }
    for name, parents in expected.items():
        assert manifest.by_name[name].depends_on == parents, name
    assert manifest.by_name["feat/quant/w4a8-oracle"].depends_on == (
        "feat/moe/w4a8-hip-gfx90a",
    )
    layout = branch_manifest.layout(manifest)
    assert "merge=feat/quant/act-rot128,feat/quant/w4a8-lora-guard" in layout


def _fake_python(root: Path, relative: str, log: Path) -> Path:
    script = root / relative / "bin" / "python"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        "#!/bin/sh\n"
        f"printf '%s|%s|%s\\n' \"$0\" \"$PWD\" \"$*\" >> '{log}'\n"
        "exit 0\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def test_integration_python_makes_a_relative_venv_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    script = _fake_python(tmp_path, ".gate-venv", tmp_path / "log")
    args = Namespace(python="", venv=".gate-venv")
    python, how = integrate.integration_python(args)
    assert Path(python).is_absolute()
    assert Path(python) == script
    assert how.startswith("reused venv")


def test_smoke_entries_runs_a_relative_venv_from_the_candidate_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "invocations.log"
    script = _fake_python(tmp_path, ".gate-venv", log)
    worktree = tmp_path / "candidate"
    worktree.mkdir()
    args = Namespace(
        python="", venv=".gate-venv", no_container=True, container=""
    )
    runner, _how = integrate.integration_runner(
        args, Namespace(integration_image="")
    )
    monkeypatch.setattr(integrate, "default_checks", lambda *_a: [])
    entries = integrate.smoke_entries(
        runner, worktree, "base", None, 1, 1.0, True
    )
    imported = next(e for e in entries if e["check"] == "import vllm")
    assert imported["outcome"] == "PASS", entries
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines
    assert all(line.startswith(str(script) + "|") for line in lines), lines
    assert any(
        line.startswith(str(script) + "|" + str(worktree) + "|")
        and "import vllm" in line
        for line in lines
    ), lines


def test_run_tests_uses_the_worktree_cwd_with_a_relative_venv_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "pytest.log"
    _fake_python(tmp_path, ".gate-venv", log)
    worktree = tmp_path / "candidate"
    (worktree / "tests").mkdir(parents=True)
    (worktree / "tests" / "test_here.py").write_text(
        "def test_here():\n    assert True\n", encoding="utf-8"
    )
    args = Namespace(
        python="", venv=".gate-venv", no_container=True, container=""
    )
    runner, _how = integrate.integration_runner(
        args, Namespace(integration_image="")
    )
    entry = gate.run_tests(
        branch_manifest.Test(repo="fork", path="tests/test_here.py"),
        "feat/ci/one",
        worktree,
        None,
        10,
        runner=runner,
    )
    assert entry["outcome"] == "PASS", entry
    assert f"|{worktree}|" in log.read_text(encoding="utf-8")


def _gate_repo_with_branch_test(
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    files: dict[str, str],
) -> Path:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tag = git(repo, "rev-parse", "v0.36.0")
    branch = branch_from(repo, tag, name, files, "branch test")
    git(repo, "update-ref", f"refs/remotes/origin/{name}", branch)
    git(repo, "checkout", "--detach", tag)
    git(repo, "branch", "-D", name)
    entry_data = entry(name, 10)
    entry_data["tests"] = [
        "tests/test_branch_tree.py",
        "docker/justai/tests/test_nested.py",
    ]
    return manifest_of(tmp_path / "branches.yaml", entry_data)


def _assert_gate_clean(repo: Path, tmp_path: Path) -> None:
    listed = [
        line
        for line in git(repo, "worktree", "list", "--porcelain").splitlines()
        if line.startswith("worktree ")
    ]
    assert len(listed) == 1, listed
    cache = tmp_path / "cache" / "vllm-integration"
    leftovers = list(cache.iterdir()) if cache.exists() else []
    assert leftovers == [], leftovers
    assert git(repo, "status", "--porcelain") == ""
    assert not (repo / "tests" / "test_branch_tree.py").exists()


def test_gate_runs_declared_tests_in_the_branch_tree_not_the_overlay(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _gate_repo_with_branch_test(
        repo,
        tmp_path,
        monkeypatch,
        "feat/ci/branch-tree",
        {
            "branch_only.txt": "branch\n",
            "docker/justai/marker.txt": "docker\n",
            "tests/test_branch_tree.py": (
                "from pathlib import Path\n"
                "def test_branch_tree_is_checked_out():\n"
                "    assert Path('branch_only.txt').read_text() == 'branch\\n'\n"
            ),
            "docker/justai/tests/test_nested.py": (
                "from pathlib import Path\n"
                "def test_nested_path_is_from_the_branch_root():\n"
                "    assert Path('docker/justai/marker.txt').read_text() == 'docker\\n'\n"
            ),
        },
    )
    report = tmp_path / "gate.json"
    rc = gate.main(
        [
            "--manifest", str(manifest),
            "--tag", "v0.36.0",
            "--no-fetch",
            "--no-simulation",
            "--strict",
            "--tests",
            "--skip-gpu",
            "--no-container",
            "--json", str(report),
        ]
    )
    data = json.loads(report.read_text(encoding="utf-8"))
    assert rc == 0, data["failures"]
    assert data["failures"] == []
    outcomes = [
        test["outcome"]
        for branch in data["branches"]
        for test in branch["tests"]
    ]
    assert outcomes == ["PASS", "PASS"], data["branches"]
    _assert_gate_clean(repo, tmp_path)


def test_gate_cleans_up_the_branch_checkout_after_a_failing_selection(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _gate_repo_with_branch_test(
        repo,
        tmp_path,
        monkeypatch,
        "feat/ci/failing-tree",
        {
            "branch_only.txt": "branch\n",
            "docker/justai/marker.txt": "docker\n",
            "tests/test_branch_tree.py": (
                "def test_this_selection_fails():\n"
                "    assert False\n"
            ),
            "docker/justai/tests/test_nested.py": (
                "from pathlib import Path\n"
                "def test_nested_path_is_from_the_branch_root():\n"
                "    assert Path('docker/justai/marker.txt').read_text() == 'docker\\n'\n"
            ),
        },
    )
    report = tmp_path / "gate-fail.json"
    rc = gate.main(
        [
            "--manifest", str(manifest),
            "--tag", "v0.36.0",
            "--no-fetch",
            "--no-simulation",
            "--strict",
            "--tests",
            "--skip-gpu",
            "--no-container",
            "--json", str(report),
        ]
    )
    data = json.loads(report.read_text(encoding="utf-8"))
    assert rc == 1
    tests = [
        test
        for branch in data["branches"]
        for test in branch["tests"]
    ]
    assert any(test["outcome"] == "FAIL" and test["path"] == "tests/test_branch_tree.py" for test in tests), tests
    _assert_gate_clean(repo, tmp_path)


def _run_selection(
    tree: Path,
    path: str = "tests/test_selected.py",
    *,
    runner: gate.Runner | None = None,
) -> dict[str, object]:
    return gate.run_tests(
        branch_manifest.Test(repo="fork", path=path),
        "feat/ci/selection",
        tree,
        None,
        30,
        runner=runner or gate.Runner(python=sys.executable),
    )


def test_missing_module_classifier_names_tblib_and_torch(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    tree.mkdir()
    for module in ("tblib", "torch"):
        output = f"E   ModuleNotFoundError: No module named '{module}'\n"
        assert gate.missing_environment_module(tree, output) == module
    # A symbol ImportError is a defect, never a missing module.
    symbol = "E   ImportError: cannot import name 'missing' from 'pkg'\n"
    assert gate.missing_environment_module(tree, symbol) == ""


def test_candidate_import_check_shares_the_environment_gap_rule(
    tmp_path: Path,
) -> None:
    tree = tmp_path / "tree"
    tree.mkdir()
    missing = "ModuleNotFoundError: No module named 'torch'\n"
    assert integrate.classify_import(tree, missing)[0] == "SKIP"
    assert integrate.classify_import(tree, missing, container=True)[0] == "FAIL"
    symbol = "ImportError: cannot import name 'x' from 'y'\n"
    assert integrate.classify_import(tree, symbol)[0] == "FAIL"


@pytest.mark.parametrize(
    ("files", "path"),
    [
        (
            {
                "tests/conftest.py": "import ci_fix_6_absent_dependency\n",
                "tests/test_plain.py": (
                    "def test_plain():\n    assert True\n"
                ),
            },
            "tests/test_plain.py",
        ),
        (
            {
                "tests/test_gap.py": (
                    "import ci_fix_6_absent_dependency\n\n"
                    "def test_gap():\n    assert True\n"
                ),
            },
            "tests/test_gap.py",
        ),
    ],
    ids=["conftest", "test-file"],
)
def test_missing_external_module_is_an_environment_gap_skip(
    tmp_path: Path, files: dict[str, str], path: str
) -> None:
    tree = tmp_path / "tree"
    write_files(tree, files)
    entry = _run_selection(tree, path)
    assert entry["outcome"] == "SKIP", entry
    assert entry["why"] == (
        "environment gap: missing module ci_fix_6_absent_dependency"
    ), entry


@pytest.mark.parametrize(
    ("local_file", "module"),
    [
        ("local_package/__init__.py", "local_package.gone"),
        ("local_module.py", "local_module.gone"),
    ],
    ids=["package", "module-file"],
)
def test_missing_module_shipped_by_the_tree_stays_fail(
    tmp_path: Path, local_file: str, module: str
) -> None:
    tree = tmp_path / "tree"
    write_files(
        tree,
        {
            local_file: "",
            "tests/test_selected.py": (
                f"import {module}\n\n"
                "def test_never_collected():\n    assert True\n"
            ),
        },
    )
    entry = _run_selection(tree)
    assert entry["outcome"] == "FAIL", entry
    assert entry["why"] == "pytest exit 2", entry


def test_missing_external_module_with_a_container_image_stays_fail(
    tmp_path: Path,
) -> None:
    tree = tmp_path / "tree"
    write_files(
        tree,
        {
            "tests/test_selected.py": (
                "import ci_fix_6_absent_dependency\n\n"
                "def test_gap():\n    assert True\n"
            ),
        },
    )
    engine = tmp_path / "fake-engine"
    engine.write_text(
        "#!/bin/sh\n"
        "while [ \"$#\" -gt 0 ] && [ \"$1\" != \"fake-image\" ]; do shift; done\n"
        "shift\n"
        "if [ \"$1\" = \"python\" ]; then shift; fi\n"
        f"exec '{sys.executable}' \"$@\"\n",
        encoding="utf-8",
    )
    engine.chmod(0o755)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    runner = gate.Runner(engine=str(engine), image="fake-image", scratch=scratch)
    try:
        entry = _run_selection(tree, runner=runner)
    finally:
        runner.close()
    assert entry["outcome"] == "FAIL", entry
    assert entry["why"] == "pytest exit 2", entry


@pytest.mark.parametrize(
    ("content", "why"),
    [
        (
            "def test_fails():\n    assert False\n",
            "pytest exit 1",
        ),
        (
            "from collections import ci_fix_6_not_a_symbol\n",
            "pytest exit 2",
        ),
        (
            "def test_broken(:\n    pass\n",
            "pytest exit 2",
        ),
    ],
    ids=["assertion", "symbol-import", "syntax"],
)
def test_real_candidate_defects_are_never_environment_gaps(
    tmp_path: Path, content: str, why: str
) -> None:
    tree = tmp_path / "tree"
    write_files(tree, {"tests/test_selected.py": content})
    entry = _run_selection(tree)
    assert entry["outcome"] == "FAIL", entry
    assert entry["why"] == why, entry


@pytest.mark.parametrize(
    ("content", "outcome"),
    [
        (
            "import pytest\n\npytest.skip('collective', allow_module_level=True)\n",
            "SKIP",
        ),
        (
            (
                "import pytest\n\n"
                "def test_skips():\n    pytest.skip('normal')\n"
            ),
            "PASS",
        ),
    ],
    ids=["module-skip", "test-skip"],
)
def test_pytest_skip_stays_skip_or_pass(
    tmp_path: Path, content: str, outcome: str
) -> None:
    tree = tmp_path / "tree"
    write_files(tree, {"tests/test_selected.py": content})
    entry = _run_selection(tree)
    assert entry["outcome"] == outcome, entry


def test_gate_environment_gaps_are_skipped_and_counted_in_the_summary(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _gate_repo_with_branch_test(
        repo,
        tmp_path,
        monkeypatch,
        "feat/ci/env-gaps",
        {
            "branch_only.txt": "branch\n",
            "docker/justai/marker.txt": "docker\n",
            "tests/test_branch_tree.py": (
                "import ci_fix_6_absent_dependency\n\n"
                "def test_never_collected():\n    assert True\n"
            ),
            "docker/justai/tests/test_nested.py": (
                "import ci_fix_6_absent_dependency\n\n"
                "def test_never_collected_either():\n    assert True\n"
            ),
        },
    )
    report = tmp_path / "gate.json"
    summary = tmp_path / "summary.md"
    rc = gate.main(
        [
            "--manifest", str(manifest),
            "--tag", "v0.36.0",
            "--no-fetch",
            "--no-simulation",
            "--strict",
            "--tests",
            "--skip-gpu",
            "--no-container",
            "--json", str(report),
            "--summary-markdown", str(summary),
        ]
    )
    data = json.loads(report.read_text(encoding="utf-8"))
    assert rc == 0, data["failures"]
    assert data["failures"] == []
    tests = [t for b in data["branches"] for t in b["tests"]]
    assert [t["outcome"] for t in tests] == ["SKIP", "SKIP"], tests
    assert all(
        str(t["why"]).startswith("environment gap: missing module ")
        for t in tests
    ), tests
    assert "pytest: 0/2 passing selections, 2 skipped" in summary.read_text(
        encoding="utf-8"
    )
    _assert_gate_clean(repo, tmp_path)


def test_gate_real_failure_stays_fatal_next_to_environment_gap(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _gate_repo_with_branch_test(
        repo,
        tmp_path,
        monkeypatch,
        "feat/ci/gap-and-failure",
        {
            "branch_only.txt": "branch\n",
            "docker/justai/marker.txt": "docker\n",
            "tests/test_branch_tree.py": (
                "import ci_fix_6_absent_dependency\n\n"
                "def test_never_collected():\n    assert True\n"
            ),
            "docker/justai/tests/test_nested.py": (
                "def test_this_selection_fails():\n    assert False\n"
            ),
        },
    )
    report = tmp_path / "gate-fail.json"
    rc = gate.main(
        [
            "--manifest", str(manifest),
            "--tag", "v0.36.0",
            "--no-fetch",
            "--no-simulation",
            "--strict",
            "--tests",
            "--skip-gpu",
            "--no-container",
            "--json", str(report),
        ]
    )
    data = json.loads(report.read_text(encoding="utf-8"))
    assert rc == 1, data
    tests = [t for b in data["branches"] for t in b["tests"]]
    assert [t["outcome"] for t in tests] == ["SKIP", "FAIL"], tests
    assert any("pytest exit 1" in reason for reason in data["failures"]), data
    _assert_gate_clean(repo, tmp_path)


def test_gate_real_conflict_stays_fatal(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    old_tag = git(repo, "rev-parse", "v0.36.0")
    name = "feat/ci/conflict"
    branch = branch_from(
        repo, old_tag, name, {"base.txt": "branch\n"}, "branch conflict"
    )
    git(repo, "checkout", "--detach", old_tag)
    write_files(repo, {"base.txt": "main\n"})
    git(repo, "add", "--", "base.txt")
    git(repo, "commit", "-m", "main moved")
    new_tag = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-f", "v0.36.0", new_tag)
    git(repo, "update-ref", f"refs/remotes/origin/{name}", branch)
    git(repo, "checkout", "--detach", new_tag)
    git(repo, "branch", "-D", name)
    manifest = manifest_of(tmp_path / "branches.yaml", entry(name, 10))
    report = tmp_path / "gate.json"
    rc = gate.main(
        [
            "--manifest", str(manifest),
            "--tag", "v0.36.0",
            "--no-fetch",
            "--no-simulation",
            "--strict",
            "--json", str(report),
        ]
    )
    data = json.loads(report.read_text(encoding="utf-8"))
    assert rc == 1, data
    assert any("conflicts with the tag" in r for r in data["failures"]), data


def test_candidate_environment_gap_is_skipped_and_still_green(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tag = git(repo, "rev-parse", "v0.36.0")
    release = "release/v0.36.0+justai1"
    git(repo, "branch", release, tag)
    name = "feat/ci/candidate-gap"
    branch = branch_from(
        repo,
        tag,
        name,
        {
            "tests/test_gap.py": (
                "import ci_fix_6_absent_dependency\n\n"
                "def test_gap():\n    assert True\n"
            ),
            "tests/test_ok.py": "def test_ok():\n    assert True\n",
        },
        "branch test",
    )
    git(repo, "update-ref", f"refs/remotes/origin/{name}", branch)
    git(repo, "checkout", "--detach", tag)
    git(repo, "branch", "-D", name)
    entry_data = entry(name, 10)
    entry_data["tests"] = ["tests/test_gap.py", "tests/test_ok.py"]
    manifest = manifest_of(tmp_path / "branches.yaml", entry_data)
    summary = tmp_path / "candidate-summary.md"
    report = tmp_path / "candidate.json"
    rc = integrate.main(
        [
            "--manifest", str(manifest),
            "--base", "v0.36.0",
            "--release", release,
            "--no-fetch",
            "--dry-run",
            "--no-compile",
            "--no-smoke",
            "--no-container",
            "--python", sys.executable,
            "--worktree-root", str(tmp_path / "worktrees"),
            "--summary-markdown", str(summary),
            "--json", str(report),
        ]
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert rc == 0, payload["failures"]
    assert payload["green"] is True, payload
    tests = [t for step in payload["steps"] for t in step["tests"]]
    by_path = {t["path"]: t for t in tests}
    assert by_path["tests/test_gap.py"]["outcome"] == "SKIP", by_path
    assert str(by_path["tests/test_gap.py"]["why"]).startswith(
        "environment gap: missing module "
    )
    assert by_path["tests/test_ok.py"]["outcome"] == "PASS", by_path
    text = summary.read_text(encoding="utf-8")
    assert "pytest: 1/2 passing, 1 skipped" in text, text
    assert "1/2 declared selections passing, 1 skipped" in text, text
    assert "**GREEN**" in text, text
    assert payload["cleanup"]["clean"] is True, payload["cleanup"]
