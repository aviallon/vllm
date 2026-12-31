"""End-to-end attribution tests; DRY_RUN only, never an image build."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

JUSTAI = Path(__file__).resolve().parents[1]
CHECKOUT_ROOT = Path(__file__).resolve().parents[3]
LEGACY_CI_SCRIPTS = CHECKOUT_ROOT.parent / "release-process-guard-ci" / "scripts"
CI_REFS = (
    "refs/remotes/origin/justai/ci",
    "justai/ci",
)
REQUIRED_CI_SCRIPTS = (
    "release_guard.py",
    "branch_manifest.py",
    "check_branch_fusion.py",
)
SUBJECT = "[CI] Add the release guard (JUSTAI)"
RELEASE_WORKFLOW = (
    "aviallon/vllm/.github/workflows/release-image.yml@refs/heads/justai/ci"
)


def has_ci_scripts(directory: Path) -> bool:
    return all((directory / name).is_file() for name in REQUIRED_CI_SCRIPTS)


def archive_ci_scripts(ci_repo: Path, workspace: Path) -> bool:
    refs = list(CI_REFS)
    head = subprocess.run(
        ("git", "-C", str(CHECKOUT_ROOT), "symbolic-ref", "--short", "-q", "HEAD"),
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    if head.returncode == 0 and head.stdout.strip() == "justai/ci":
        refs.append("HEAD")
    for ref in refs:
        archived = subprocess.run(
            ("git", "-C", str(CHECKOUT_ROOT), "archive", ref, "scripts"),
            capture_output=True,
            check=False,
            timeout=45,
        )
        if archived.returncode != 0 or not archived.stdout:
            continue
        archive_path = workspace / "ci-scripts.tar"
        archive_path.write_bytes(archived.stdout)
        shutil.unpack_archive(archive_path, ci_repo, format="tar")
        if has_ci_scripts(ci_repo / "scripts"):
            return True
        shutil.rmtree(ci_repo / "scripts", ignore_errors=True)
    return False


def populate_ci_scripts(ci_repo: Path, workspace: Path) -> None:
    for candidate in (CHECKOUT_ROOT / "scripts", LEGACY_CI_SCRIPTS):
        if candidate.is_dir() and has_ci_scripts(candidate):
            shutil.copytree(candidate, ci_repo / "scripts")
            return
    if archive_ci_scripts(ci_repo, workspace):
        return
    raise AssertionError(
        "CI overlay scripts not found in "
        f"{CHECKOUT_ROOT / 'scripts'}, {LEGACY_CI_SCRIPTS}, "
        f"or refs {', '.join(CI_REFS)} of {CHECKOUT_ROOT}"
    )


def git(repo: Path, *args: str) -> str:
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
        check=True,
        timeout=45,
        env=dict(
            os.environ,
            GIT_CONFIG_GLOBAL="/dev/null",
            GIT_CONFIG_SYSTEM="/dev/null",
            GIT_EDITOR="true",
            GIT_SEQUENCE_EDITOR="true",
        ),
    )
    return done.stdout.strip()


def commit(repo: Path, files: dict[str, str], subject: str) -> str:
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    git(repo, "add", "--", *files)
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


@pytest.fixture
def workspace():
    root = Path.home() / ".cache"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="release-attribution-test-", dir=root
    ) as path:
        yield Path(path)


@pytest.fixture
def released(workspace: Path) -> dict[str, Path | str]:
    repo = workspace / "repo"
    remote = workspace / "remote.git"
    ci_repo = workspace / "ci-repo"
    repo.mkdir()
    ci_repo.mkdir()
    subprocess.run(
        ("git", "init", "--bare", str(remote)), check=True, capture_output=True
    )
    git(repo, "init")
    git(repo, "remote", "add", "origin", str(remote))
    base_files = {
        "setup.py": "from setuptools import setup\nsetup()\n",
        "vllm/envs.py": "BASE = True\n",
        "docs/README.md": "all source inputs are hashed\n",
    }
    for name in (
        "Dockerfile",
        "verify_image.py",
        "check_cmake_nesting.py",
        "check_sources_nesting.py",
    ):
        base_files[f"docker/justai/{name}"] = (JUSTAI / name).read_text(
            encoding="utf-8"
        )
    base_files["docker/justai/build.sh"] = (JUSTAI / "build.sh").read_text(
        encoding="utf-8"
    )
    base_files["docker/justai/nixl/__init__.py"] = "# test stub\n"
    base_files["docker/justai/patches/empty.patch"] = "diff --git a/x b/x\n"
    base = commit(repo, base_files, "upstream")
    git(repo, "tag", "v0.35.0", base)
    folded = commit(
        repo,
        {"csrc/kernel.hip": "// a file the old 22-file manifest ignored\n"},
        f"{SUBJECT}\n\nJustai-Branch: feat/ci/guarded",
    )
    git(repo, "branch", "feat/ci/guarded", folded)
    git(repo, "push", "origin", "HEAD:refs/heads/release/v0.35.0+justai1")
    git(repo, "push", "origin", "feat/ci/guarded", "v0.35.0")
    git(repo, "tag", "-a", "v0.35.0+justai1.0", "-m", release_message(folded))
    git(repo, "push", "origin", "v0.35.0+justai1.0")

    git(ci_repo, "init")
    populate_ci_scripts(ci_repo, workspace)
    manifest = {
        "version": 1,
        "release": "release/v0.35.0+justai1",
        "upstream_tag": "v0.35.0",
        "branches": [
            {
                "name": "feat/ci/guarded",
                "domain": "ci",
                "status": "ready",
                "commit": SUBJECT,
                "order": 10,
                "depends_on": [],
            }
        ],
    }
    (ci_repo / "branches.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    git(ci_repo, "add", "branches.yaml", "scripts")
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

    fake = workspace / "podman-fake"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        'case "${1:-}" in\n'
        "  image) exit 1 ;;\n"
        f"  info) printf '%s\\n' '{workspace}' ;;\n"
        "  *) exit 0 ;;\n"
        "esac\n"
    )
    fake.chmod(0o755)
    cosign = workspace / "cosign"
    cosign.write_text("#!/usr/bin/env bash\nexit 0\n")
    cosign.chmod(0o755)
    df = workspace / "df"
    df.write_text("#!/usr/bin/env bash\nprintf '999G\\n'\n")
    df.chmod(0o755)
    python_bin = workspace / "python-bin"
    python_bin.mkdir()
    for name in ("python", "python3"):
        shim = python_bin / name
        shim.write_text(
            f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)
    return {
        "repo": repo,
        "remote": remote,
        "ci_repo": ci_repo,
        "fake": fake,
        "workspace": workspace,
        "python_bin": python_bin,
        "folded": folded,
    }


def run_build(
    state: dict[str, Path | str], *args: str, extra_env: dict[str, str] | None = None
):
    repo = Path(state["repo"])
    workspace = Path(state["workspace"])
    python_bin = Path(state["python_bin"])
    env = dict(
        os.environ,
        PATH=f"{python_bin}:{workspace}:{os.environ['PATH']}",
        PODMAN=str(state["fake"]),
        DRY_RUN="1",
        XDG_CACHE_HOME=str(workspace / "cache"),
        EVIDENCE_ROOT=str(workspace / "evidence"),
        RELEASE_BRANCH="feat/ci/not-a-release",
        RELEASE_SHA="0" * 40,
        BASE_VERSION="99.99.99",
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ("bash", str(repo / "docker/justai/build.sh"), *args),
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_release_dry_run_ignores_legacy_environment_overrides(
    released: dict[str, Path | str],
):
    done = run_build(released)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "release attribution OK" in done.stdout
    assert "v0.35.0+justai1.0" in done.stdout
    repo = Path(released["repo"])
    cache = Path(released["workspace"]) / "cache" / "tmp"
    predicate_path = (
        cache
        / f"provenance-release-{Path(released['folded']).name[:10]}"
        / "release-predicate.json"
    )
    predicate = json.loads(predicate_path.read_text())
    assert predicate["imageClass"] == "release"
    assert predicate["sourceFileCount"] >= 10
    source = (predicate_path.parent / "source-manifest.sha256").read_text()
    assert "csrc/kernel.hip" in source
    assert (
        len((predicate_path.parent / "manifest.sha256").read_text().splitlines()) >= 1
    )
    assert repo.joinpath("setup.py").is_file()


def test_candidate_accepts_release_tip_without_a_tag(
    released: dict[str, Path | str],
):
    repo = Path(released["repo"])
    git(repo, "tag", "-d", "v0.35.0+justai1.0")
    done = run_build(released, "candidate")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "candidate attribution OK" in done.stdout
    predicate_path = (
        Path(released["workspace"])
        / "cache"
        / "tmp"
        / f"provenance-candidate-{Path(released['folded']).name[:10]}"
        / "candidate-predicate.json"
    )
    predicate = json.loads(predicate_path.read_text())
    assert predicate["imageClass"] == "candidate"
    assert "releaseTag" not in predicate


def test_candidate_rejects_a_feature_branch(
    released: dict[str, Path | str],
):
    repo = Path(released["repo"])
    git(repo, "tag", "-d", "v0.35.0+justai1.0")
    git(repo, "switch", "-c", "feat/ci/candidate")
    commit(repo, {"vllm/candidate.py": "X = True\n"}, "candidate feature")
    done = run_build(released, "candidate")
    assert done.returncode != 0
    assert "exact official release tip" in done.stderr


def test_feature_branch_and_release_branch_env_cannot_build_a_release(
    released: dict[str, Path | str],
):
    repo = Path(released["repo"])
    git(repo, "tag", "-d", "v0.35.0+justai1.0")
    git(repo, "switch", "-c", "feat/ci/experiment")
    done = run_build(released, extra_env={"RELEASE_BRANCH": "feat/ci/experiment"})
    assert done.returncode != 0
    assert "exactly one annotated" in done.stderr
    assert "release attribution OK" not in done.stdout


def test_a_commit_without_a_release_tag_is_refused(released: dict[str, Path | str]):
    repo = Path(released["repo"])
    commit(repo, {"vllm/untagged.py": "X = True\n"}, "untagged")
    git(repo, "push", "origin", "HEAD:refs/heads/release/v0.35.0+justai1")
    done = run_build(released)
    assert done.returncode != 0
    assert "exactly one annotated" in done.stderr


def test_a_lightweight_tag_is_refused(released: dict[str, Path | str]):
    repo = Path(released["repo"])
    git(repo, "tag", "-d", "v0.35.0+justai1.0")
    git(repo, "tag", "v0.35.0+justai1.0")
    done = run_build(released)
    assert done.returncode != 0
    assert "lightweight" in done.stderr


def test_an_incomplete_branch_manifest_is_refused(released: dict[str, Path | str]):
    repo = Path(released["repo"])
    ci_repo = Path(released["ci_repo"])
    data = yaml.safe_load((ci_repo / "branches.yaml").read_text())
    data["branches"] = []
    (ci_repo / "branches.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    git(ci_repo, "add", "branches.yaml")
    git(
        ci_repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "remove declaration",
    )
    git(repo, "fetch", str(ci_repo), "HEAD:refs/remotes/origin/justai/ci")
    git(repo, "push", "origin", "refs/remotes/origin/justai/ci:refs/heads/justai/ci")
    done = run_build(released)
    assert done.returncode != 0
    assert "undeclared branch" in done.stderr


def test_remote_release_divergence_is_refused(released: dict[str, Path | str]):
    repo = Path(released["repo"])
    ci_repo = Path(released["ci_repo"])
    git(repo, "switch", "--detach", "HEAD")
    new_sha = commit(
        repo,
        {"vllm/newer.py": "X = True\n"},
        f"{SUBJECT}\n\nJustai-Branch: feat/ci/newer",
    )
    remote_sha = commit(
        repo,
        {"vllm/remote.py": "X = True\n"},
        f"{SUBJECT}\n\nJustai-Branch: feat/ci/remote",
    )
    for branch in ("feat/ci/newer", "feat/ci/remote"):
        git(repo, "branch", branch, new_sha if branch.endswith("newer") else remote_sha)
        git(repo, "push", "origin", branch)
    data = yaml.safe_load((ci_repo / "branches.yaml").read_text())
    data["branches"].extend(
        [
            {
                "name": "feat/ci/newer",
                "domain": "ci",
                "status": "ready",
                "commit": SUBJECT,
                "order": 20,
                "depends_on": [],
            },
            {
                "name": "feat/ci/remote",
                "domain": "ci",
                "status": "ready",
                "commit": SUBJECT,
                "order": 30,
                "depends_on": [],
            },
        ]
    )
    (ci_repo / "branches.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    git(ci_repo, "add", "branches.yaml")
    git(
        ci_repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "declare newer folds",
    )
    git(repo, "fetch", str(ci_repo), "HEAD:refs/remotes/origin/justai/ci")
    git(repo, "push", "origin", "refs/remotes/origin/justai/ci:refs/heads/justai/ci")
    git(repo, "tag", "-a", "v0.35.0+justai1.1", new_sha, "-m", release_message(new_sha))
    git(repo, "push", "origin", "v0.35.0+justai1.1")
    git(repo, "push", "origin", f"{remote_sha}:refs/heads/release/v0.35.0+justai1")
    git(repo, "reset", "--hard", new_sha)
    done = run_build(released)
    assert done.returncode != 0
    assert "not an annotated release tag" in done.stderr


def test_research_is_explicit_traced_and_separate(released: dict[str, Path | str]):
    repo = Path(released["repo"])
    git(repo, "switch", "-c", "feat/ci/research")
    commit(repo, {"vllm/experiment.py": "X = True\n"}, "research")
    done = run_build(released, "research", "capture-test")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "research attribution OK" in done.stdout
    assert "brio/vllm-gfx90a-research" in done.stdout
    assert "VLLM_VERSION  0.35.0+" in done.stdout
    assert ".research.capture.test " in done.stdout
    assert "0.35.0+justai" not in done.stdout
    sha = git(repo, "rev-parse", "HEAD")[:10]
    predicate_path = (
        Path(released["workspace"])
        / "cache"
        / "tmp"
        / f"provenance-research-{sha}"
        / "research-predicate.json"
    )
    predicate = json.loads(predicate_path.read_text())
    assert predicate["imageClass"] == "research"
    assert predicate["researchId"] == "capture-test"
    assert predicate["sourceBranch"] == "feat/ci/research"


def test_research_requires_a_trace_id(released: dict[str, Path | str]):
    done = run_build(released, "research")
    assert done.returncode == 2
    assert "trace id" in done.stderr


def test_push_cannot_be_smuggled_through_a_local_environment(
    released: dict[str, Path | str],
):
    done = run_build(released, extra_env={"PUSH": "1", "GITHUB_ACTIONS": "false"})
    assert done.returncode != 0
    assert "push is restricted" in done.stderr


def test_release_push_requires_all_four_evidence_digests(
    released: dict[str, Path | str],
):
    done = run_build(
        released,
        extra_env={
            "PUSH": "1",
            "GITHUB_ACTIONS": "true",
            "GITHUB_WORKFLOW_REF": RELEASE_WORKFLOW,
        },
    )
    assert done.returncode != 0
    assert "GATE_NUMERIC_SHA256" in done.stderr


def test_release_push_requires_the_measured_candidate(
    released: dict[str, Path | str],
):
    done = run_build(
        released,
        extra_env={
            "PUSH": "1",
            "GITHUB_ACTIONS": "true",
            "GITHUB_WORKFLOW_REF": RELEASE_WORKFLOW,
            "GATE_NUMERIC_SHA256": "1" * 64,
            "GATE_CENSUS_SHA256": "2" * 64,
            "GATE_DEGENERACY_SHA256": "3" * 64,
            "GATE_AIPERF_SHA256": "4" * 64,
        },
    )
    assert done.returncode != 0
    assert "CANDIDATE_DIGEST" in done.stderr


def test_release_inputs_must_match_the_annotated_tag(
    released: dict[str, Path | str],
):
    done = run_build(
        released,
        extra_env={
            "PUSH": "1",
            "GITHUB_ACTIONS": "true",
            "GITHUB_WORKFLOW_REF": RELEASE_WORKFLOW,
            "GATE_NUMERIC_SHA256": "1" * 64,
            "GATE_CENSUS_SHA256": "2" * 64,
            "GATE_DEGENERACY_SHA256": "3" * 64,
            "GATE_AIPERF_SHA256": "4" * 64,
            "CANDIDATE_DIGEST": "sha256:" + "b" * 64,
            "CANDIDATE_COMMIT": str(released["folded"]),
        },
    )
    assert done.returncode != 0
    assert "differs from the annotated tag" in done.stderr
