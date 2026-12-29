"""Scratch-repository proofs for the release identity guard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import branch_manifest
import check_local_state
import release_guard

SUBJECT = "[CI] Add the guarded feature (JUSTAI)"


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ("git", "-C", str(repo), "-c", "tag.gpgsign=false", *args),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        env=dict(os.environ, GIT_EDITOR="true", GIT_SEQUENCE_EDITOR="true"),
    )
    return done.stdout.strip()


def commit(repo: Path, path: str, content: str, subject: str) -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    git(repo, "add", "--", path)
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        subject,
    )
    return git(repo, "rev-parse", "HEAD")


def release_message(commit: str) -> str:
    return (
        f"Justai-Candidate-Digest: sha256:{'a' * 64}\n"
        f"Justai-Candidate-Config-Digest: sha256:{'b' * 64}\n"
        f"Justai-Candidate-Commit: {commit}\n"
        f"Justai-Gate-numeric: {'1' * 64}\n"
        f"Justai-Gate-census: {'2' * 64}\n"
        f"Justai-Gate-degeneracy: {'3' * 64}\n"
        f"Justai-Gate-aiperf: {'4' * 64}\n"
    )


def manifest(repo: Path, entries: list[dict]) -> Path:
    path = repo / "branches.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "release": "release/v0.35.0+justai1",
                "upstream_tag": "v0.35.0",
                "branches": entries,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def entry(name: str, impact: str | None = None) -> dict:
    value = {
        "name": name,
        "domain": "ci",
        "status": "ready",
        "commit": SUBJECT,
        "order": 10,
        "depends_on": [],
    }
    if impact is not None:
        value["release_impact"] = impact
    return value


@pytest.fixture
def released(tmp_path: Path) -> tuple[Path, Path, str]:
    repo = tmp_path / "repo"
    remote = tmp_path / "remote.git"
    ci_repo = tmp_path / "ci-repo"
    repo.mkdir()
    ci_repo.mkdir()
    subprocess.run(
        ("git", "init", "--bare", str(remote)), check=True, capture_output=True
    )
    git(repo, "init")
    git(repo, "remote", "add", "origin", str(remote))
    commit(repo, "vllm/envs.py", "BASE = True\n", "upstream python")
    base = commit(repo, "docs/README.md", "all inputs are hashed\n", "upstream docs")
    git(repo, "tag", "v0.35.0", base)
    folded = commit(
        repo,
        "csrc/kernel.hip",
        "// guarded\n",
        f"{SUBJECT}\n\nJustai-Branch: feat/ci/guarded",
    )
    git(repo, "branch", "feat/ci/guarded", folded)
    git(repo, "push", "origin", "HEAD:refs/heads/release/v0.35.0+justai1")
    git(repo, "push", "origin", "feat/ci/guarded", "v0.35.0")
    git(repo, "tag", "-a", "v0.35.0+justai1.0", "-m", release_message(folded))
    git(repo, "push", "origin", "v0.35.0+justai1.0")
    git(ci_repo, "init")
    (ci_repo / "README.md").write_text("CI overlay\n", encoding="utf-8")
    git(ci_repo, "add", "README.md")
    git(
        ci_repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "ci overlay",
    )
    git(repo, "fetch", str(ci_repo), "HEAD:refs/remotes/origin/justai/ci")
    git(repo, "push", "origin", "refs/remotes/origin/justai/ci:refs/heads/justai/ci")
    path = manifest(repo, [entry("feat/ci/guarded")])
    return repo, path, folded


def test_provenance_covers_the_whole_tree_and_the_annotated_tag(
    released: tuple[Path, Path, str], tmp_path: Path
):
    repo, manifest_path, folded = released
    release, branches = release_guard.validate(
        manifest_path, repo, require_tag=True, online=True
    )
    assert release.tag == "v0.35.0+justai1.0"
    assert release.commit == folded
    assert branches == ["feat/ci/guarded"]
    out = tmp_path / "out"
    rc = release_guard.main(
        [
            "provenance",
            "--manifest",
            str(manifest_path),
            "--repo",
            str(repo),
            "--online",
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    source = (out / "source-manifest.sha256").read_text()
    installed = (out / "manifest.sha256").read_text()
    assert "csrc/kernel.hip" in source
    assert "vllm/envs.py" in source
    assert "docs/README.md" in source  # non-Python inputs are not invisible
    assert "branches.yaml" not in source  # the CI overlay is outside the release
    assert "csrc/kernel.hip" not in installed
    predicate = json.loads((out / "release-predicate.json").read_text())
    assert predicate["imageClass"] == "release"
    assert predicate["sourceFileCount"] == 3
    assert len(predicate["sourceManifestSha256"]) == 64


def test_candidate_needs_the_release_tip_but_no_tag(
    released: tuple[Path, Path, str], tmp_path: Path
):
    repo, manifest_path, folded = released
    out = tmp_path / "candidate"
    rc = release_guard.main(
        [
            "candidate",
            "--manifest",
            str(manifest_path),
            "--repo",
            str(repo),
            "--head",
            folded,
            "--online",
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    predicate = json.loads((out / "candidate-predicate.json").read_text())
    assert predicate["imageClass"] == "candidate"
    assert predicate["releaseCommit"] == folded
    assert "releaseTag" not in predicate
    with pytest.raises(release_guard.GuardError, match="exact official release tip"):
        release_guard.validate(manifest_path, repo, head_commit="0" * 40)


def test_a_pending_feature_after_a_tag_requires_a_new_release(
    released: tuple[Path, Path, str],
):
    repo, manifest_path, _ = released
    commit(repo, "vllm/new.py", "NEW = True\n", "pending feature")
    git(repo, "branch", "feat/ci/pending")
    git(repo, "push", "origin", "feat/ci/pending")
    parsed = branch_manifest.load(manifest_path)
    # A new entry is a feature by default, including when nobody classified it.
    assert parsed.branches[0].release_impact == "feature"
    manifest(repo, [entry("feat/ci/guarded"), entry("feat/ci/pending")])
    parsed = branch_manifest.load(manifest_path)
    assert release_guard.feature_release_required(parsed, repo) == ["feat/ci/pending"]
    assert release_guard.next_release_name(parsed.release) == "release/v0.35.0+justai2"
    with pytest.raises(release_guard.GuardError, match="new feature"):
        release_guard.validate(manifest_path, repo, require_tag=True)


def test_an_explicit_fix_can_stay_on_the_current_release(
    released: tuple[Path, Path, str],
):
    repo, manifest_path, _ = released
    commit(repo, "vllm/fix.py", "FIX = True\n", "pending fix")
    git(repo, "branch", "feat/ci/fix")
    git(repo, "push", "origin", "feat/ci/fix")
    manifest(repo, [entry("feat/ci/guarded"), entry("feat/ci/fix", "fix")])
    parsed = branch_manifest.load(manifest_path)
    assert release_guard.feature_release_required(parsed, repo) == []
    release_guard.validate(manifest_path, repo, require_tag=True)


def test_an_undeclared_fold_is_refused(released: tuple[Path, Path, str]):
    repo, manifest_path, _ = released
    commit(
        repo,
        "vllm/undeclared.py",
        "X = True\n",
        f"{SUBJECT}\n\nJustai-Branch: feat/ci/undeclared",
    )
    git(repo, "push", "origin", "HEAD:refs/heads/release/v0.35.0+justai1")
    git(
        repo,
        "tag",
        "-a",
        "v0.35.0+justai1.1",
        "-m",
        release_message(git(repo, "rev-parse", "HEAD")),
    )
    git(repo, "push", "origin", "v0.35.0+justai1.1")
    with pytest.raises(release_guard.GuardError, match="undeclared branch"):
        release_guard.validate(manifest_path, repo, require_tag=True)


def test_a_release_tag_without_candidate_evidence_is_refused(
    released: tuple[Path, Path, str],
):
    repo, manifest_path, _ = released
    git(repo, "tag", "-d", "v0.35.0+justai1.0")
    git(repo, "tag", "-a", "v0.35.0+justai1.0", "-m", "release without evidence")
    with pytest.raises(release_guard.GuardError, match="Justai-Candidate-Digest"):
        release_guard.validate(manifest_path, repo, require_tag=True)


def test_a_lightweight_release_tag_is_refused(released: tuple[Path, Path, str]):
    repo, manifest_path, _ = released
    git(repo, "tag", "-d", "v0.35.0+justai1.0")
    git(repo, "tag", "v0.35.0+justai1.0")
    with pytest.raises(release_guard.GuardError, match="lightweight"):
        release_guard.validate(manifest_path, repo, require_tag=True)


def test_invalid_release_impact_is_refused():
    with pytest.raises(branch_manifest.ManifestError, match="release_impact"):
        branch_manifest._branch_from_raw(entry("feat/ci/x", "minor"), 0)


def test_local_undeclared_feature_is_refused(released: tuple[Path, Path, str]):
    repo, manifest_path, _ = released
    git(repo, "branch", "feat/ci/not-in-the-manifest")
    errors = check_local_state.check(repo, manifest_path)
    assert any("feat/ci/not-in-the-manifest" in error for error in errors)


def test_local_tag_outside_its_release_is_refused(released: tuple[Path, Path, str]):
    repo, manifest_path, _ = released
    git(repo, "tag", "-a", "v0.36.0+justai1.0", "-m", "wrong baseline")
    errors = check_local_state.check(repo, manifest_path)
    assert any("v0.36.0+justai1.0" in error for error in errors)
