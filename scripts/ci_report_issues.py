#!/usr/bin/env python3
"""Open one GitHub issue per branch that fails, and never a second one for it.

The pipeline's reports are JSON (`scripts/check_branch_fusion.py --json`,
`scripts/integrate_release.py --json`), and this tool turns the failures in them
into issues: one per branch, titled `justai-ci: <branch> fails on <tag>`, labelled
`justai-ci`. The body is the short block `scripts/ci_failure_block.py` wrote
(from the model, or from the machine facts when the model was not available)
plus at most three factual lines — the stage, the conflicted paths or the failing
selection, and the run.

**Nothing is written without `--apply`**, like every other tool in this branch:
without it the run prints exactly what it would create, comment on or reopen.

Deduplication is by exact title, read from the repository rather than from a
search index (a search lags by minutes, and a schedule that re-runs would open a
second issue for the same failure):

* an **open** issue with that title and the same failure signature is left
  alone — a scheduled pass must not comment on what it already said;
* an open issue with the same title and a **different** signature gets one
  comment carrying the new block: the failure moved, and saying so once is the
  difference between an issue and a tombstone;
* a **closed** issue whose failure comes back is commented and reopened.

The write it does not do is the one it cannot: a repository with issues disabled
is reported as such, exit 3, and the job turns red. A red run with nowhere to
report is a fact about the pipeline, not a detail to swallow.

Exit status: 0 done (or nothing to do), 2 the facts cannot be read, 3 the issue
tracker refuses the write.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import ci_failure_block as blocks

#: The label every issue carries. Created on first use, with this colour.
LABEL = "justai-ci"
LABEL_COLOR = "B60205"
LABEL_DESCRIPTION = "Failure of a branch on an upstream release (branch-fusion CI)"

#: How many issues are read to find the one with a title. A fork has thousands
#: of upstream issues; the ones this tool writes are the newest, and an exact
#: title match is checked in Python because the search index is not immediate.
ISSUE_SCAN = 400


class IssueError(RuntimeError):
    """The facts cannot be read."""


class Unusable(RuntimeError):
    """The issue tracker refuses the write (disabled, or no permission)."""


@dataclass
class Found:
    """One issue the repository already carries."""

    number: int
    title: str
    state: str
    body: str


def title(failure: blocks.Failure, label: str = LABEL) -> str:
    """Return the issue title of a failure: short, exact, and stable.

    The title is the deduplication key, so it carries no timestamp and no sha:
    the same branch failing on the same tag is the same issue.
    """
    where = failure.tag or "the release"
    return f"{label}: {failure.key} fails on {where}"


def signature_of(body: str, label: str = LABEL) -> str:
    """Return the failure signature an existing issue body carries, if any."""
    marker = f"<!-- {label}: "
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith(marker) and stripped.endswith(" -->"):
            return stripped[len(marker) : -len(" -->")].strip()
    return ""


def factual_lines(failure: blocks.Failure, run_url: str = "") -> list[str]:
    """Return up to three machine lines to sit under the block.

    The block says what is wrong in prose; these say it in a form a script can
    read: the stage and the release, the paths or the selection, and the run.
    """
    lines: list[str] = []
    where = f"`{failure.stage or 'run'}`"
    if failure.tag:
        where += f" on `{failure.tag}`"
    if failure.release:
        where += f", release `{failure.release}`"
    lines.append(f"{where}.")
    if failure.files:
        shown = ", ".join(f"`{p}`" for p in failure.files[:blocks.MAX_FILES])
        lines.append(f"conflicted: {shown}.")
    elif failure.tests:
        first = failure.tests[0]
        selection = f"`{first.get('repo')}:{first.get('path')}`"
        if first.get("k"):
            selection += f" `-k {first.get('k')}`"
        lines.append(f"failing: {selection} ({first.get('why')}).")
    if run_url:
        lines.append(f"run: {run_url}")
    elif failure.tests:
        lines.append("rerun: `python3 scripts/integrate_release.py --base <tag> --tests`")
    else:
        lines.append("rerun: `python3 scripts/check_branch_fusion.py --tag <tag> --tests`")
    return lines[:3]


def body(
    failure: blocks.Failure,
    lines: Iterable[str],
    run_url: str = "",
    label: str = LABEL,
) -> str:
    """Return the issue body: the block, a rule, the machine lines, a marker."""
    text = "\n".join(str(line) for line in lines)
    facts = "\n".join(factual_lines(failure, run_url))
    return f"{text}\n\n---\n{facts}\n\n<!-- {label}: {failure.signature()} -->\n"


def gh(
    *args: str,
    repo: str,
    binary: str = "gh",
    stdin: str | None = None,
) -> str:
    """Run `gh` against one repository and return stdout.

    `--repo` on every call: `gh` resolves a directory to the repository it thinks
    this checkout belongs to, which in a fork is not always the fork.
    """
    done = subprocess.run(
        [binary, *args, "--repo", repo],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        message = (done.stderr or done.stdout or "").strip()
        if "disabled issues" in message or "has disabled" in message:
            raise Unusable(
                f"{repo}: the issue tracker is disabled (`has_issues: false`); "
                "enabling it is a repository setting, so this run reports the "
                f"failure instead of writing it: {message}"
            )
        raise Unusable(f"gh {' '.join(args)} failed: {message}")
    return done.stdout


def existing(repo: str, binary: str = "gh") -> dict[str, Found]:
    """Return the open and closed issues of `repo`, indexed by exact title."""
    out = gh(
        "issue",
        "list",
        "--state",
        "all",
        "--limit",
        str(ISSUE_SCAN),
        "--json",
        "number,title,state,body",
        repo=repo,
        binary=binary,
    )
    found: dict[str, Found] = {}
    for entry in json.loads(out or "[]"):
        found[str(entry.get("title") or "")] = Found(
            number=int(entry.get("number") or 0),
            title=str(entry.get("title") or ""),
            state=str(entry.get("state") or "").lower(),
            body=str(entry.get("body") or ""),
        )
    return found


def ensure_label(repo: str, binary: str = "gh", label: str = LABEL) -> str:
    """Create the label when the repository does not carry it; return what it did."""
    listed = gh(
        "label", "list", "--limit", "200", "--json", "name", repo=repo, binary=binary
    )
    if any(str(entry.get("name") or "") == label for entry in json.loads(listed or "[]")):
        return "present"
    gh(
        "label",
        "create",
        label,
        "--color",
        LABEL_COLOR,
        "--description",
        LABEL_DESCRIPTION,
        repo=repo,
        binary=binary,
    )
    return "created"


@dataclass
class Action:
    """What one failure needs done to the tracker."""

    kind: str  # create | comment | skip
    failure: blocks.Failure
    title: str
    text: str
    found: Found | None = None
    why: str = ""


def plan(
    failures: Iterable[blocks.Failure],
    rendered: Mapping[str, Mapping[str, object]],
    known: Mapping[str, Found],
    run_url: str = "",
    label: str = LABEL,
) -> list[Action]:
    """Decide, for every failure, what the tracker needs.

    Args:
        failures: what failed.
        rendered: the blocks, by failure key.
        known: the issues already in the repository, by title.
        run_url: the run to link, if any.

    """
    actions: list[Action] = []
    for failure in failures:
        entry = rendered.get(failure.key) or {
            "lines": blocks.fallback(failure),
            "source": "fallback",
        }
        head = title(failure, label)
        text = body(failure, entry["lines"], run_url, label)
        found = known.get(head)
        if found is None:
            actions.append(Action("create", failure, head, text))
        elif found.state == "open" and signature_of(found.body, label) == failure.signature():
            actions.append(
                Action("skip", failure, head, text, found, "open, same failure")
            )
        elif found.state == "open":
            actions.append(
                Action("comment", failure, head, text, found, "open, failure changed")
            )
        else:
            actions.append(
                Action("comment", failure, head, text, found, "closed, failure is back")
            )
    return actions


def apply_one(
    action: Action, repo: str, binary: str = "gh", label: str = LABEL
) -> str:
    """Write one action to the tracker and return what was done."""
    if action.kind == "skip":
        return f"skip #{action.found.number if action.found else 0} ({action.why})"
    if action.kind == "create":
        out = gh(
            "issue",
            "create",
            "--title",
            action.title,
            "--body",
            action.text,
            "--label",
            label,
            repo=repo,
            binary=binary,
        )
        return f"created {out.strip().splitlines()[-1] if out.strip() else ''}".strip()
    assert action.found is not None
    gh(
        "issue",
        "comment",
        str(action.found.number),
        "--body",
        action.text,
        repo=repo,
        binary=binary,
    )
    reopened = ""
    if action.found.state != "open":
        gh(
            "issue",
            "reopen",
            str(action.found.number),
            repo=repo,
            binary=binary,
        )
        reopened = " and reopened"
    return f"commented #{action.found.number} ({action.why}){reopened}"


def load_blocks(path: Path | None) -> dict[str, Mapping[str, object]]:
    """Read the blocks `ci_failure_block.py` wrote, indexed by failure key."""
    if path is None:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IssueError(f"{path}: {exc}") from exc
    return {
        str(entry.get("key") or ""): entry
        for entry in data.get("blocks") or []
        if isinstance(entry, dict)
    }


def load_facts(
    path: Path | None, reports: Iterable[Path], absent: Iterable[str], tag: str
) -> list[blocks.Failure]:
    """Return the failures, from the facts file when one was handed over.

    The workflow does the fact extraction once (before the model runs) and hands
    the result over, so the step that writes to GitHub never re-reads a report
    and never has to agree with the gate about a schema.
    """
    if path is None:
        parsed = [blocks.load_report(report) for report in reports]
        failures = blocks.collect(parsed, absent)
        for failure in failures:
            if not failure.tag:
                failure.tag = tag
        return failures
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IssueError(f"{path}: {exc}") from exc
    out: list[blocks.Failure] = []
    for entry in data.get("facts") or []:
        if not isinstance(entry, Mapping):
            continue
        out.append(
            blocks.Failure(
                branch=str(entry.get("branch") or ""),
                stage=str(entry.get("stage") or ""),
                tag=str(entry.get("tag") or tag),
                release=str(entry.get("release") or ""),
                reasons=[str(r) for r in entry.get("reasons") or []],
                files=[str(p) for p in entry.get("conflicted_files") or []],
                tests=[
                    dict(t)
                    for t in entry.get("failing_tests") or []
                    if isinstance(t, Mapping)
                ],
                error=str(entry.get("error") or ""),
                extract=str(entry.get("output_tail") or ""),
            )
        )
    return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--report", action="append", default=[], type=Path, help="a gate or fold report"
    )
    parser.add_argument(
        "--facts", type=Path, default=None, help="the facts ci_failure_block.py wrote"
    )
    parser.add_argument(
        "--blocks", type=Path, default=None, help="the blocks ci_failure_block.py wrote"
    )
    parser.add_argument(
        "--absent", action="append", default=[], metavar="STAGE=REASON"
    )
    parser.add_argument("--tag", default="", help="upstream tag of this run")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--run-url", default="")
    parser.add_argument("--label", default=LABEL, help="the label to create and use")
    parser.add_argument("--gh", default="gh", help="the gh binary")
    parser.add_argument("--apply", action="store_true", help="write to the tracker")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="the default: print what would be written and write nothing",
    )
    parser.add_argument("--summary-markdown", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.apply and args.dry_run:
        parser.error("--apply and --dry-run are exclusive")
    return args


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    try:
        failures = load_facts(args.facts, args.report, args.absent, args.tag)
        rendered = load_blocks(args.blocks)
    except (IssueError, blocks.BlockError) as exc:
        print(f"ci_report_issues: {exc}", file=sys.stderr)
        return 2
    if not failures:
        text = "## justai-ci issues\n\nNothing failed: no issue to open.\n"
        print(text, end="")
        if args.summary_markdown:
            args.summary_markdown.write_text(text, encoding="utf-8")
        return 0
    if not args.repo:
        print("ci_report_issues: --repo (or GITHUB_REPOSITORY) is required", file=sys.stderr)
        return 2
    try:
        known = existing(args.repo, args.gh) if args.apply else {}
        actions = plan(failures, rendered, known, args.run_url, args.label)
        done: list[str] = []
        if args.apply:
            done.append(
                f"label `{args.label}`: {ensure_label(args.repo, args.gh, args.label)}"
            )
            done.extend(
                apply_one(action, args.repo, args.gh, args.label) for action in actions
            )
    except Unusable as exc:
        print(f"ci_report_issues: {exc}", file=sys.stderr)
        if args.summary_markdown:
            args.summary_markdown.write_text(
                "## justai-ci issues\n\n**The tracker refused the write.**\n\n"
                f"{exc}\n",
                encoding="utf-8",
            )
        return 3
    lines = ["## justai-ci issues", ""]
    for action in actions:
        state = "" if args.apply else " (dry run: nothing written)"
        lines.append(f"- `{action.title}`: {action.kind}{state}")
        if action.why:
            lines.append(f"    - {action.why}")
        if action.found:
            lines.append(f"    - #{action.found.number}")
    if args.apply:
        lines += ["", *[f"- {entry}" for entry in done]]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.summary_markdown:
        args.summary_markdown.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "repo": args.repo,
                    "applied": bool(args.apply),
                    "actions": [
                        {
                            "kind": action.kind,
                            "title": action.title,
                            "key": action.failure.key,
                            "signature": action.failure.signature(),
                            "issue": action.found.number if action.found else None,
                            "why": action.why,
                        }
                        for action in actions
                    ],
                    "done": done if args.apply else [],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
