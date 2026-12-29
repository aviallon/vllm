"""Tests for the manifest rewrite a new upstream tag needs.

The manifest carries a long comment header that says what each field is for; a
tool that round-tripped the YAML would delete it, so the rewrite is asserted
byte for byte outside the two fields.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ci_release_branch as release

HEADER = """\
# branches.yaml -- manifest of the fork's branches.
#
#   release       (str)  the integration branch.
#   upstream_tag  (str)  the upstream tag `release` was created from.
"""
BODY = """\
version: 1
release: release/v0.35.0+justai1
upstream_tag: v0.35.0
plugin_repo: https://example.invalid/plugin

overlay:
  - branches.yaml

branches:
  - name: feat/moe/qwen4-moe
    domain: moe
    status: ready
    order: 20
"""


def test_the_two_fields_move_and_nothing_else_does():
    text = HEADER + BODY
    moved = release.update_manifest_text(text, "v0.36.0", "release/v0.36.0+justai1")
    assert "release: release/v0.36.0+justai1\n" in moved
    assert "upstream_tag: v0.36.0\n" in moved
    assert moved != text
    # The comment header, the overlay and the entries are untouched.
    assert moved.replace("release/v0.36.0+justai1", "release/v0.35.0+justai1").replace(
        "upstream_tag: v0.36.0", "upstream_tag: v0.35.0"
    ) == text


def test_a_second_top_level_release_is_refused():
    twice = HEADER + BODY + "release: release/another+justai1\n"
    with pytest.raises(release.ReleaseError):
        release.update_manifest_text(twice, "v0.36.0", "release/v0.36.0+justai1")


def test_an_indented_key_is_not_the_release():
    nested = HEADER + BODY + "    release: release/not-the-ones\n"
    moved = release.update_manifest_text(nested, "v0.36.0", "release/v0.36.0+justai1")
    assert "    release: release/not-the-ones\n" in moved


def test_a_manifest_without_an_upstream_tag_is_refused():
    with pytest.raises(release.ReleaseError):
        release.update_manifest_text("version: 1\nrelease: release/x\n", "v1.0.0", "r")


def test_the_manifest_name_wins_when_it_already_points_at_the_tag():
    from branch_manifest import Branch, Manifest

    manifest = Manifest(
        release="release/v0.36.0+justai2",
        upstream_tag="v0.36.0",
        plugin_repo="",
        branches=(Branch(name="feat/moe/a", domain="moe", status="active", order=1),),
        by_name={},
    )
    assert release.release_name("v0.36.0", manifest) == "release/v0.36.0+justai2"
    assert release.release_name("v0.37.0", manifest) == "release/v0.37.0+justai1"


def test_a_pending_feature_selects_the_next_release_baseline(monkeypatch):
    from branch_manifest import Branch, Manifest

    branch = Branch(name="feat/moe/a", domain="moe", status="ready", order=1)
    manifest = Manifest(
        release="release/v0.36.0+justai2",
        upstream_tag="v0.36.0",
        plugin_repo="",
        branches=(branch,),
        by_name={branch.name: branch},
    )
    monkeypatch.setattr(release.release_guard, "feature_release_required", lambda *_: [branch.name])
    monkeypatch.setattr(release, "remote_head", lambda *_: "")
    selected, exists, reasons = release.decide(manifest, "v0.36.0", "origin")
    assert selected == "release/v0.36.0+justai3"
    assert not exists
    assert any("new feature" in reason for reason in reasons)


def test_without_a_pending_feature_the_current_baseline_stays(monkeypatch):
    from branch_manifest import Branch, Manifest

    branch = Branch(name="feat/moe/a", domain="moe", status="ready", order=1)
    manifest = Manifest(
        release="release/v0.36.0+justai2",
        upstream_tag="v0.36.0",
        plugin_repo="",
        branches=(branch,),
        by_name={branch.name: branch},
    )
    monkeypatch.setattr(release.release_guard, "feature_release_required", lambda *_: [])
    monkeypatch.setattr(release, "remote_head", lambda *_: "abc")
    selected, exists, _reasons = release.decide(manifest, "v0.36.0", "origin")
    assert selected == manifest.release
    assert exists
