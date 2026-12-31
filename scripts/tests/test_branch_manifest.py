"""Tests for the two things the manifest must never decide by itself.

Whether a branch is *in* a release is a `Justai-Branch` trailer in that release's
history. The manifest says what a branch is for and nothing else, so these tests
pin the two halves of that rule: `status: merged` is refused by name, and the
fold takes every declared branch the release does not mark.
"""

from __future__ import annotations

import sys
from pathlib import Path
from textwrap import dedent

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import branch_manifest
import integrate_release as integrate

HEADER = """\
version: 1
release: release/v0.35.0+justai1
upstream_tag: v0.35.0
plugin_repo: https://example.invalid/plugin
"""


def manifest_of(*entries: str) -> branch_manifest.Manifest:
    body = dedent("".join(entries))
    path = Path(__file__).with_suffix(".tmp.yaml")
    path.write_text(HEADER + "branches:\n" + body, encoding="utf-8")
    try:
        return branch_manifest.load(path)
    finally:
        path.unlink()


def entry(name: str, status: str, order: int = 10, extra: str = "") -> str:
    return (
        f"  - name: {name}\n"
        f"    domain: ci\n"
        f"    status: {status}\n"
        f'    commit: "[CI] {name} (JUSTAI)"\n'
        f"    order: {order}\n" + extra
    )


def test_status_merged_is_refused_by_name():
    # It was a hand-written second copy of a fact the release states itself, and
    # it was wrong exactly on the release branch a new tag produces.
    with pytest.raises(branch_manifest.ManifestError) as caught:
        manifest_of(entry("feat/ci/a", "merged"))
    assert "merged" in str(caught.value)
    assert "Justai-Branch" in str(caught.value)


def test_the_five_statuses_are_the_whole_schema():
    parsed = manifest_of(
        entry("feat/ci/a", "active", 10),
        entry("feat/ci/b", "ready", 20),
        entry("feat/ci/c", "blocked", 30),
        entry("feat/ci/d", "infrastructure", 40),
    )
    assert [(b.name, b.status) for b in parsed.branches] == [
        ("feat/ci/a", "active"),
        ("feat/ci/b", "ready"),
        ("feat/ci/c", "blocked"),
        ("feat/ci/d", "infrastructure"),
    ]
    assert [b.name for b in parsed.checked()] == ["feat/ci/a", "feat/ci/b"]
    with pytest.raises(branch_manifest.ManifestError):
        manifest_of(entry("feat/ci/d", "in-the-release"))


def test_a_parked_branch_is_out_of_the_fold_and_needs_an_epitaph():
    parked = manifest_of(
        entry("feat/ci/a", "active", 10),
        entry("parking/ci/old", "parked", 20, "    epitaph: superseded\n"),
    )
    assert [b.name for b in parked.checked()] == ["feat/ci/a"]
    assert [b.name for b in parked.parked()] == ["parking/ci/old"]
    with pytest.raises(branch_manifest.ManifestError):
        manifest_of(entry("parking/ci/old", "parked"))


def test_a_ready_branch_is_a_candidate_until_the_release_marks_it():
    parsed = manifest_of(
        entry("feat/ci/a", "ready", 10), entry("feat/ci/b", "ready", 20)
    )

    # A release branch cut from a new tag carries no trailer at all: both fold.
    entries, _warnings, in_release = integrate.fold_set(parsed, None, frozenset())
    assert [b.name for b in entries] == ["feat/ci/a", "feat/ci/b"]
    assert in_release == []

    # The same manifest, on a release whose history holds one of them.
    entries, _warnings, in_release = integrate.fold_set(
        parsed, None, frozenset({"feat/ci/a"})
    )
    assert [b.name for b in entries] == ["feat/ci/b"]
    assert [b.name for b in in_release] == ["feat/ci/a"]


def test_legacy_names_and_extended_domains_load():
    parsed = manifest_of(
        "  - name: feat/gfx90a-plugin-doc\n"
        "    domain: docs\n"
        "    status: infrastructure\n"
        "  - name: feat/kv/octave-old\n"
        "    domain: kv\n"
        "    status: parked\n"
        "    epitaph: superseded\n"
    )
    assert [(b.name, b.domain) for b in parsed.branches] == [
        ("feat/gfx90a-plugin-doc", "docs"),
        ("feat/kv/octave-old", "kv"),
    ]


def test_a_domain_that_disagrees_with_the_name_is_still_refused():
    with pytest.raises(branch_manifest.ManifestError, match="disagree"):
        manifest_of(
            "  - name: feat/moe/x\n"
            "    domain: ci\n"
            "    status: parked\n"
            "    epitaph: superseded\n"
        )


def test_a_finished_branch_is_not_rebased_in_the_machete_layout():
    parsed = manifest_of(
        entry("feat/ci/a", "ready", 10), entry("feat/ci/b", "active", 20)
    )
    lines = branch_manifest.layout(parsed).splitlines()
    assert "    feat/ci/a  ci ready rebase=no" in lines
    assert "    feat/ci/b  ci active" in lines
