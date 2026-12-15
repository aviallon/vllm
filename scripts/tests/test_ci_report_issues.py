"""Tests for the two scripts that turn a red run into an issue.

Run from the branch root: `python3 -m pytest scripts/tests -q`. They need no
network, no token and no `gh`: the failures are the reports the gate and the fold
really write (pinned below, trimmed), and `gh` is a stub that records its calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ci_failure_block as blocks
import ci_report_issues as issues

#: The gate's report, as `check_branch_fusion.py --json` writes it: one clean
#: branch, one that conflicts on three files, one whose selection failed.
GATE = {
    "tag": "v0.36.0",
    "tag_commit": "0123456789abcdef",
    "release": "release/v0.36.0+justai1",
    "branches": [
        {
            "name": "feat/perf/dense-path-n",
            "domain": "perf",
            "status": "active",
            "order": 30,
            "ref": "refs/remotes/origin/feat/perf/dense-path-n",
            "versus_tag": {"label": "vs v0.36.0", "conflicted": False, "files": []},
            "stack": [],
            "tests": [
                {
                    "branch": "feat/perf/dense-path-n",
                    "repo": "fork",
                    "path": "tests/x.py",
                    "k": None,
                    "outcome": "PASS",
                    "why": "",
                }
            ],
            "failures": [],
        },
        {
            "name": "feat/moe/w4a8-hip-gfx90a",
            "domain": "moe",
            "status": "active",
            "order": 40,
            "ref": "refs/remotes/origin/feat/moe/w4a8-hip-gfx90a",
            "versus_tag": {
                "label": "vs v0.36.0",
                "conflicted": True,
                "files": ["csrc/rocm/moe_w4a8.hip", "vllm/model_executor/x.py"],
            },
            "stack": [],
            "tests": [],
            "failures": ["conflicts with the tag"],
        },
        {
            "name": "feat/build/rust-frontend",
            "domain": "build",
            "status": "ready",
            "order": 100,
            "ref": "refs/remotes/origin/feat/build/rust-frontend",
            "versus_tag": {"label": "vs v0.36.0", "conflicted": False, "files": []},
            "stack": [],
            "tests": [
                {
                    "branch": "feat/build/rust-frontend",
                    "repo": "fork",
                    "path": "tests/v1/engine/test_output_fields.py",
                    "k": "field_order",
                    "outcome": "FAIL",
                    "why": "pytest exit 1",
                    "tail": "E   assert [1, 2] == [1, 3]\n1 failed, 2 passed",
                }
            ],
            "failures": ["pytest exit 1"],
        },
    ],
    "failures": [
        "feat/moe/w4a8-hip-gfx90a: conflicts with the tag",
        "feat/build/rust-frontend: pytest exit 1",
    ],
}

#: The fold's report, as `integrate_release.py --json` writes it.
FOLD = {
    "mode": "apply",
    "green": False,
    "base": "v0.36.0",
    "release": "release/v0.36.0+justai1",
    "release_sha": "aaaaaa1111",
    "fold_base": "aaaaaa1111",
    "candidate": "bbbbbb2222",
    "steps": [
        {
            "name": "feat/perf/dense-path-n",
            "ref": "refs/remotes/origin/feat/perf/dense-path-n",
            "order": 30,
            "status": "active",
            "sha": "cccccc3333",
            "conflicted": False,
            "files": [],
            "error": "",
            "tests": [],
            "failure": [],
        },
        {
            "name": "feat/moe/w4a8-hip-gfx90a",
            "ref": "refs/remotes/origin/feat/moe/w4a8-hip-gfx90a",
            "order": 40,
            "status": "active",
            "sha": "",
            "conflicted": True,
            "files": ["csrc/rocm/moe_w4a8.hip"],
            "error": "",
            "tests": [],
            "failure": ["conflicts with the fold: csrc/rocm/moe_w4a8.hip"],
        },
    ],
    "failures": [
        "feat/moe/w4a8-hip-gfx90a: conflicts with the fold: csrc/rocm/moe_w4a8.hip"
    ],
    "smoke": [{"check": "import vllm", "outcome": "SKIP", "why": "no torch"}],
    "refused": "",
}


def keys(reports: list[dict]) -> list[str]:
    return [failure.key for failure in blocks.collect(reports)]


def test_collect_reads_the_gates_new_per_branch_verdict():
    failures = blocks.collect([GATE])
    assert keys([GATE]) == ["feat/moe/w4a8-hip-gfx90a", "feat/build/rust-frontend"]
    conflicted = failures[0]
    assert conflicted.files == [
        "csrc/rocm/moe_w4a8.hip",
        "vllm/model_executor/x.py",
    ]
    failed = failures[1]
    assert failed.tests and "assert [1, 2]" in failed.extract


def test_collect_reads_a_report_that_carries_no_verdict():
    # A report written before the gate wrote `failures:` per branch is still a
    # report: the verdict is recomputed from the merge answers, which is exactly
    # what the gate does to decide its exit status.
    old = json.loads(json.dumps(GATE))
    for entry in old["branches"]:
        del entry["failures"]
    old.pop("failures")
    assert keys([old]) == ["feat/moe/w4a8-hip-gfx90a", "feat/build/rust-frontend"]


def test_one_branch_failing_in_both_reports_is_one_failure():
    # The gate and the fold look at the same branch from two angles; two issues
    # for one broken branch is the noise this merge exists to prevent.
    failures = blocks.collect([GATE, FOLD])
    assert keys([GATE, FOLD]) == ["feat/moe/w4a8-hip-gfx90a", "feat/build/rust-frontend"]
    assert failures[0].stage == "gate, candidate"


def test_a_refused_advance_is_a_failure_of_its_own():
    fold = json.loads(json.dumps(FOLD))
    fold["steps"] = []
    fold["failures"] = []
    fold["refused"] = "aaaaaa1111 is not an ancestor of bbbbbb2222"
    assert keys([fold]) == ["pipeline"]
    assert "refused" in blocks.collect([fold])[0].reasons[0]


def test_a_failing_smoke_check_is_a_failure_of_its_own():
    fold = json.loads(json.dumps(FOLD))
    fold["steps"] = []
    fold["failures"] = []
    fold["smoke"] = [{"check": "undefined names", "outcome": "FAIL", "why": "exit 1"}]
    assert keys([fold]) == ["pipeline"]


def test_an_unreadable_shape_is_an_error_not_an_empty_report():
    with pytest.raises(blocks.BlockError):
        blocks.collect([{"tag": "v0.36.0"}])


def test_a_step_that_died_before_writing_a_report_is_a_failure():
    # The most dangerous red run is the one with nothing to read: exit 2 writes
    # no report at all, and a reporter that treats "no file" as "no failure"
    # turns a dead pipeline into a green one.
    failures = blocks.collect([], ["gate=the gate exited 2 before writing a report"])
    assert [f.key for f in failures] == ["pipeline"]
    assert "exited 2" in failures[0].reasons[0]


def test_sanitize_keeps_only_bullets_and_cuts_the_rest():
    answer = (
        "Here is the summary you asked for:\n"
        "- the branch conflicts with the tag on two files\n"
        "* rebase it onto v0.36.0 and keep the kernel hunk\n"
        "```\n"
        "- this line is inside a fence\n"
        "```\n"
        "- see https://example.com/for/the/answer\n"
        "<img src=x onerror=alert(1)>\n"
    )
    lines = blocks.sanitize(answer)
    assert lines == [
        "- the branch conflicts with the tag on two files",
        "- rebase it onto v0.36.0 and keep the kernel hunk",
    ]


def test_sanitize_caps_the_lines_and_their_length():
    answer = "\n".join(f"- bullet {i} " + "x" * 900 for i in range(12))
    lines = blocks.sanitize(answer)
    assert len(lines) == blocks.MAX_LINES
    assert all(len(line) <= blocks.MAX_LINE_CHARS + 3 for line in lines)


def test_sanitize_returns_nothing_for_prose():
    assert blocks.sanitize("The branch conflicts with the tag. Rebase it.") is None


def test_block_falls_back_when_the_agent_is_unreachable(monkeypatch):
    def explode(*_args, **_kwargs):
        raise blocks.BlockError("pi: not installed")

    monkeypatch.setattr(blocks, "run_agent", explode)
    failure = blocks.collect([GATE])[0]
    lines, source, why = blocks.block(failure)
    assert source == "fallback" and "not installed" in why
    assert 1 <= len(lines) <= blocks.MAX_LINES
    # The fallback is built from the facts, so it names what the issue is about.
    assert "csrc/rocm/moe_w4a8.hip" in "\n".join(lines)


def test_block_prefers_the_model_when_it_answers(monkeypatch):
    monkeypatch.setattr(
        blocks, "run_agent", lambda *a, **k: "- the kernel hunk moved upstream\n"
    )
    lines, source, _ = blocks.block(blocks.collect([GATE])[0])
    assert source == "model" and lines == ["- the kernel hunk moved upstream"]


def test_signature_follows_the_facts_not_the_prose():
    failure = blocks.collect([GATE])[0]
    same = blocks.collect([GATE])[0]
    assert failure.signature() == same.signature()
    same.files = sorted({*failure.files, "csrc/rocm/quickreduce/base.h"})
    assert failure.signature() != same.signature()


def test_the_title_is_the_deduplication_key():
    failure = blocks.collect([GATE])[0]
    assert issues.title(failure) == "justai-ci: feat/moe/w4a8-hip-gfx90a fails on v0.36.0"
    run_level = blocks.Failure(stage="advance", tag="v0.36.0", reasons=["x"])
    assert issues.title(run_level) == "justai-ci: pipeline fails on v0.36.0"


def test_the_body_is_the_block_facts_and_a_signature():
    failure = blocks.collect([GATE])[0]
    text = issues.body(failure, ["- one", "- two"], "https://example.com/run/1")
    head, _, facts = text.partition("\n---\n")
    assert head.strip() == "- one\n- two"
    assert "`gate` on `v0.36.0`, release `release/v0.36.0+justai1`" in facts
    assert "`csrc/rocm/moe_w4a8.hip`" in facts
    assert "https://example.com/run/1" in facts
    assert issues.signature_of(text) == failure.signature()


# ---------------------------------------------------------------------------
# the tracker side, against a stub `gh`
# ---------------------------------------------------------------------------


class FakeGh:
    """A `gh` that answers from a script and records every call."""

    def __init__(self, tracked: list[dict], labels: list[str] | None = None) -> None:
        self.tracked = tracked
        self.labels = labels or ["bug"]
        self.calls: list[list[str]] = []
        self.next_number = 900

    def __call__(self, *args: str, repo: str, binary: str = "gh", stdin=None) -> str:
        self.calls.append(list(args))
        if args[:2] == ("issue", "list"):
            return json.dumps(self.tracked)
        if args[:2] == ("label", "list"):
            return json.dumps([{"name": name} for name in self.labels])
        if args[:2] == ("label", "create"):
            self.labels.append(args[2])
            return ""
        if args[:2] == ("issue", "create"):
            title = args[args.index("--title") + 1]
            self.tracked.append(
                {"number": self.next_number, "title": title, "state": "OPEN", "body": ""}
            )
            self.next_number += 1
            return "https://example.com/issues/900\n"
        if args[:2] == ("issue", "comment"):
            return ""
        if args[:2] == ("issue", "reopen"):
            return ""
        raise AssertionError(f"unexpected gh call: {args}")


def install(monkeypatch, fake: FakeGh) -> FakeGh:
    monkeypatch.setattr(issues, "gh", fake)
    return fake


def test_a_red_run_opens_exactly_one_issue_per_failing_branch(monkeypatch):
    fake = install(monkeypatch, FakeGh([]))
    failures = blocks.collect([GATE, FOLD])
    actions = issues.plan(failures, {}, issues.existing("aviallon/vllm", "gh"))
    assert [a.kind for a in actions] == ["create", "create"]
    done = [issues.apply_one(action, "aviallon/vllm", "gh") for action in actions]
    created = [call for call in fake.calls if call[:2] == ["issue", "create"]]
    assert len(created) == 2
    assert done[0].startswith("created")


def test_the_second_pass_is_silent_about_the_same_failure(monkeypatch):
    # Deduplication: the schedule runs every six hours, and an issue that
    # comments on itself at every pass is a notification nobody reads.
    install(monkeypatch, FakeGh([]))
    failure = blocks.collect([GATE])[0]
    opened = issues.body(failure, ["- one"])
    tracked = [
        {"number": 42, "title": issues.title(failure), "state": "OPEN", "body": opened}
    ]
    fake = install(monkeypatch, FakeGh(tracked))
    actions = issues.plan(
        blocks.collect([GATE]), {}, issues.existing("aviallon/vllm", "gh")
    )
    assert [a.kind for a in actions] == ["skip", "create"]
    assert [call[:2] for call in fake.calls] == [["issue", "list"]]


def test_a_failure_that_changed_comments_once_on_the_open_issue(monkeypatch):
    install(monkeypatch, FakeGh([]))
    failure = blocks.collect([GATE])[0]
    tracked = [
        {
            "number": 42,
            "title": issues.title(failure),
            "state": "OPEN",
            "body": issues.body(failure, ["- one"]),
        }
    ]
    fake = install(monkeypatch, FakeGh(tracked))
    changed = json.loads(json.dumps(GATE))
    changed["branches"][1]["versus_tag"]["files"].append("csrc/new.h")
    actions = issues.plan(
        blocks.collect([changed]), {}, issues.existing("aviallon/vllm", "gh")
    )
    issues.apply_one(actions[0], "aviallon/vllm", "gh")
    assert [call[:2] for call in fake.calls].count(["issue", "comment"]) == 1
    assert not [call for call in fake.calls if call[:2] == ("issue", "create")]


def test_a_closed_issue_is_commented_and_reopened(monkeypatch):
    install(monkeypatch, FakeGh([]))
    failure = blocks.collect([GATE])[0]
    tracked = [
        {"number": 7, "title": issues.title(failure), "state": "CLOSED", "body": ""}
    ]
    fake = install(monkeypatch, FakeGh(tracked))
    actions = issues.plan(
        blocks.collect([GATE]), {}, issues.existing("aviallon/vllm", "gh")
    )
    done = issues.apply_one(actions[0], "aviallon/vllm", "gh")
    assert "reopened" in done
    assert [call[:2] for call in fake.calls].count(["issue", "reopen"]) == 1


def test_a_green_run_writes_nothing_at_all(monkeypatch):
    # The mutation arm of the pipeline: remove the failing branches and there is
    # no issue to open, and no call to the model either.
    fake = install(monkeypatch, FakeGh([]))
    green = json.loads(json.dumps(GATE))
    green["branches"] = [green["branches"][0]]
    green["failures"] = []
    failures = blocks.collect([green])
    assert failures == []
    assert issues.plan(failures, {}, {}) == []
    assert fake.calls == []


def test_a_disabled_tracker_is_a_refusal_not_a_silent_pass(
    monkeypatch, capsys, tmp_path
):
    def refuse(*_args, **_kwargs):
        raise issues.Unusable("aviallon/vllm: the issue tracker is disabled")

    monkeypatch.setattr(issues, "existing", refuse)
    report = tmp_path / "gate.json"
    report.write_text(json.dumps(GATE), encoding="utf-8")
    code = issues.main(["--report", str(report), "--repo", "aviallon/vllm", "--apply"])
    assert code == 3
    assert "disabled" in capsys.readouterr().err


def test_the_label_is_created_once_and_then_reused(monkeypatch):
    fake = install(monkeypatch, FakeGh([]))
    assert issues.ensure_label("aviallon/vllm", "gh") == "created"
    assert issues.ensure_label("aviallon/vllm", "gh") == "present"
    assert [call[:2] for call in fake.calls].count(["label", "create"]) == 1
