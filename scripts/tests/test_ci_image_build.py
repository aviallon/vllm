"""The workflow driver refuses missing evidence before touching the checkout."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "ci_image_build.sh"


def run(tmp_path: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        RUNNER_TEMP=str(tmp_path),
        REGISTRY_PASSWORD="not-a-secret",
        **extra,
    )
    return subprocess.run(
        ("bash", str(SCRIPT), "release"),
        capture_output=True,
        check=False,
        text=True,
        env=env,
        timeout=30,
    )


def test_a_valid_tag_without_evidence_is_refused_before_git(tmp_path: Path):
    done = run(tmp_path, RELEASE_INPUT="v0.35.0+justai1.30")
    assert done.returncode == 2
    assert "GATE_NUMERIC_SHA256" in done.stderr
    assert "must be the 64-hex evidence digest" in done.stderr


def test_a_malformed_tag_is_refused_before_evidence_or_git(tmp_path: Path):
    done = run(tmp_path, RELEASE_INPUT="feat/ci/not-a-release")
    assert done.returncode == 2
    assert "must be vX.Y.Z+justaiN.Y" in done.stderr


def test_release_promotes_the_candidate_without_rebuilding():
    driver = SCRIPT.read_text(encoding="utf-8")
    promote = (SCRIPT.parent / "promote_release.sh").read_text(encoding="utf-8")
    assert 'bash "$RUNNER_TEMP/promote_release.sh"' in driver
    assert "podman build" not in promote
    assert "docker/justai/build.sh" not in promote
