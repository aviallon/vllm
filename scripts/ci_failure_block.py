#!/usr/bin/env python3
"""Turn the gate's JSON reports into one short block per failing branch.

The gate (`check_branch_fusion.py`) and the fold (`integrate_release.py`) both
write a JSON report, and both put the facts in it: which branch, which stage,
which files conflicted, which selection failed and why. This tool reads those
reports, extracts **only** the facts, and asks a model for the one thing a
report cannot give: three to five lines that say where it breaks and what to do
about it.

What the model writes is text for an issue body, so it is treated as untrusted:

* it never sees the checkout, only the bounded fact block below, and it runs
  with no tools (`pi --tools ''`, no session);
* its answer is validated and truncated on the way out — bullets only, no code
  fence, no markup, no link, at most :data:`MAX_LINE_CHARS` per line and
  :data:`MAX_LINES` lines; anything else is dropped, not repaired into place;
* when the model is unreachable, times out or writes prose, the block is built
  from the machine facts instead and the report says which of the two it is: a
  red run always produces an issue, an issue is never dropped because a model
  was down.

Run standalone to see the prompt and the block:

    python3 scripts/ci_failure_block.py --report gate.json --print

Exit status 0 whatever the model did: the facts are the report, and a report
that cannot be read becomes a failure of the run rather than a step that dies
before it has written an issue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

#: How long the model has to answer. A block of five bullets does not need more,
#: and a workflow step that hangs is worse than a fallback block.
AGENT_TIMEOUT = 180

#: The block is a summary for an issue, not a report: six bullets is already a
#: paragraph, and a line longer than this is a log line pasted by hand.
MAX_LINES = 6
MAX_LINE_CHARS = 600

#: What one fact block may carry, so the prompt stays a prompt.
MAX_REASONS = 5
MAX_FILES = 8
MAX_TESTS = 3
MAX_EXTRACT_LINES = 12
MAX_EXTRACT_CHARS = 1200

#: The inference provider. One model, OpenAI-compatible, Bearer auth.
DEFAULT_MODEL = "justai/qwen/qwen4-35b-a3b"
DEFAULT_BASE_URL = "https://inference.justai.fr/v1"
#: Both are the provider's own limits, not a budget we chose: the model takes a
#: million tokens of context and answers with at most 131 072.
CONTEXT_WINDOW = 1_000_000
MAX_TOKENS = 131_072

BULLET = re.compile(r"^\s*[-*•]\s+")
FENCE = re.compile(r"^\s*(?:```|~~~)")
#: What a model writes when it answers a question nobody asked: markup that has
#: no business in an issue body, and links, which a prompt injection would use.
FORBIDDEN = re.compile(r"<[a-zA-Z/!]|https?://|\]\(|```")


class BlockError(RuntimeError):
    """A report cannot be read, or a block cannot be built."""


@dataclass
class Failure:
    """One failing branch, or one failure of the pipeline itself.

    A branch failure is what an issue is about. A failure with an empty
    ``branch`` is the pipeline's own: a refused advance, a failing smoke check,
    an unlisted pushed branch under ``--strict``. It gets an issue too, because
    a red run with no branch to blame is still a red run.
    """

    branch: str = ""
    stage: str = ""
    tag: str = ""
    release: str = ""
    reasons: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    tests: list[dict[str, object]] = field(default_factory=list)
    error: str = ""
    extract: str = ""

    @property
    def key(self) -> str:
        """Return the identity failures are merged and reported on."""
        return self.branch or "pipeline"

    @property
    def is_branch(self) -> bool:
        return bool(self.branch)

    def reason_lines(self) -> list[str]:
        """Return the reasons, deduplicated, in the order they were seen."""
        seen: list[str] = []
        for reason in self.reasons:
            reason = " ".join(str(reason).split())
            if reason and reason not in seen:
                seen.append(reason)
        return seen

    def signature(self) -> str:
        """Return a stable digest of what is broken, for issue deduplication.

        The same failure on the next scheduled pass must not comment again; a
        failure that changed (another file, another test) must say so once. The
        digest covers the facts and nothing else, so re-rendering a block with a
        different model does not look like a new breakage.
        """
        facts = json.dumps(
            {
                "key": self.key,
                "stage": self.stage,
                "tag": self.tag,
                "reasons": self.reason_lines(),
                "files": sorted(self.files),
                "tests": [
                    [str(t.get("repo", "")), str(t.get("path", "")), str(t.get("k"))]
                    for t in self.tests
                ],
                "error": self.error,
            },
            sort_keys=True,
        )
        return hashlib.sha1(facts.encode()).hexdigest()[:16]

    def merge(self, other: Failure) -> Failure:
        """Fold another report of the same branch into this one.

        The gate and the fold look at the same branch from two angles, and an
        issue per (branch, stage) would be two issues for one broken branch.
        """
        return Failure(
            branch=self.branch or other.branch,
            stage=", ".join(dict.fromkeys(s for s in (self.stage, other.stage) if s)),
            tag=self.tag or other.tag,
            release=self.release or other.release,
            reasons=[*self.reasons, *[r for r in other.reasons if r not in self.reasons]],
            files=sorted({*self.files, *other.files}),
            tests=self.tests or other.tests,
            error=self.error or other.error,
            extract=self.extract or other.extract,
        )


# ---------------------------------------------------------------------------
# reading the two report shapes
# ---------------------------------------------------------------------------


def load_report(path: Path) -> dict:
    """Read one report, naming the file when it is not JSON."""
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BlockError(f"{path}: {exc}") from exc
    if not isinstance(report, dict):
        raise BlockError(f"{path}: a report is a JSON object")
    return report


def _gate_reasons(entry: Mapping[str, object]) -> list[str]:
    """Return why the gate failed one branch, from the report's own verdict.

    A report written before the gate carried `failures:` per branch is still
    read: the verdict is then recomputed from the merge answers, which is what
    the gate does to decide its exit status.
    """
    failures = entry.get("failures")
    if isinstance(failures, list):
        return [str(r) for r in failures]
    reasons: list[str] = []
    versus = entry.get("versus_tag")
    if not isinstance(versus, Mapping):
        return ["declared but not pushed (no origin/ or local branch)"]
    if versus.get("conflicted"):
        reasons.append("conflicts with the tag")
    if versus.get("error"):
        reasons.append(str(versus["error"]))
    for step in entry.get("stack") or []:
        if isinstance(step, Mapping) and (step.get("conflicted") or step.get("error")):
            reasons.append(str(step.get("label") or step.get("error") or "conflict"))
    for test in entry.get("tests") or []:
        if isinstance(test, Mapping) and test.get("outcome") == "FAIL":
            reasons.append(str(test.get("why") or "a declared selection failed"))
    return reasons


def _merge_files(entry: Mapping[str, object]) -> list[str]:
    """Return every conflicted path the gate reported for one branch."""
    files: set[str] = set()
    blocks: list[object] = [entry.get("versus_tag"), *(entry.get("stack") or [])]
    for block in blocks:
        if isinstance(block, Mapping) and block.get("conflicted"):
            files.update(str(p) for p in block.get("files") or [])
    return sorted(files)


def _failed_tests(entry: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        dict(test)
        for test in entry.get("tests") or []
        if isinstance(test, Mapping) and test.get("outcome") == "FAIL"
    ]


def _extract(tests: Iterable[Mapping[str, object]]) -> str:
    """Return the last lines of the first failing selection's own output."""
    for test in tests:
        tail = str(test.get("tail") or "")
        if tail:
            lines = tail.splitlines()[-MAX_EXTRACT_LINES:]
            return "\n".join(lines)[-MAX_EXTRACT_CHARS:]
    return ""


def _steps_failure(report: Mapping[str, object], step: Mapping[str, object]) -> Failure:
    """Build the failure of one fold step (the `integrate_release.py` report)."""
    failures = step.get("failure")
    if isinstance(failures, list):
        reasons = [str(r) for r in failures]
    else:
        reasons = []
        if step.get("error"):
            reasons.append(str(step["error"]))
        elif step.get("conflicted"):
            reasons.append("conflicts with the fold")
        for test in step.get("tests") or []:
            if isinstance(test, Mapping) and test.get("outcome") == "FAIL":
                reasons.append(
                    f"{test.get('outcome')}: {test.get('repo')}:{test.get('path')} "
                    f"({test.get('why')})"
                )
    tests = _failed_tests(step)
    return Failure(
        branch=str(step.get("name") or ""),
        stage="candidate",
        tag=str(report.get("base") or ""),
        release=str(report.get("release") or ""),
        reasons=reasons,
        files=sorted(str(p) for p in step.get("files") or []) if step.get("conflicted") else [],
        tests=tests,
        error=str(step.get("error") or ""),
        extract=_extract(tests) or str(step.get("error") or ""),
    )


def _run_failure(report: Mapping[str, object], stage: str, reason: str) -> Failure:
    return Failure(
        stage=stage,
        tag=str(report.get("base") or report.get("tag") or ""),
        release=str(report.get("release") or ""),
        reasons=[reason],
    )


def from_report(report: Mapping[str, object]) -> list[Failure]:
    """Return every failure one report declares, branches first.

    Two report shapes, told apart by their own keys: the gate's (`branches:`)
    and the fold's (`steps:`). A report of an unknown shape is an error, not an
    empty result -- silence about a shape nobody read would hide a whole gate.
    """
    if "branches" in report:
        return _from_gate(report)
    if "steps" in report:
        return _from_fold(report)
    raise BlockError(
        "a report is either the gate's (`branches:`) or the fold's (`steps:`); "
        f"this one has neither: {sorted(report)}"
    )


def _from_gate(report: Mapping[str, object]) -> list[Failure]:
    tag = str(report.get("tag") or "")
    release = str(report.get("release") or "")
    out: list[Failure] = []
    known: set[str] = set()
    for entry in report.get("branches") or []:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("name") or "")
        known.add(name)
        reasons = _gate_reasons(entry)
        if not reasons:
            continue
        tests = _failed_tests(entry)
        out.append(
            Failure(
                branch=name,
                stage="gate",
                tag=tag,
                release=release,
                reasons=reasons,
                files=_merge_files(entry),
                tests=tests,
                extract=_extract(tests),
            )
        )
    for message in report.get("failures") or []:
        text = str(message)
        head = text.split(":", 1)[0]
        if head in known and text.startswith(head):
            continue  # already this branch's, from its own entry
        out.append(_run_failure(report, "gate", text))
    return out


def _from_fold(report: Mapping[str, object]) -> list[Failure]:
    out: list[Failure] = []
    for step in report.get("steps") or []:
        if not isinstance(step, Mapping):
            continue
        failure = _steps_failure(report, step)
        if failure.reasons:
            out.append(failure)
    if report.get("refused"):
        out.append(
            _run_failure(report, "advance", f"the advance was refused: {report['refused']}")
        )
    for smoke in report.get("smoke") or []:
        if isinstance(smoke, Mapping) and smoke.get("outcome") == "FAIL":
            out.append(
                _run_failure(
                    report,
                    "candidate",
                    f"candidate check {smoke.get('check')}: FAIL ({smoke.get('why')})",
                )
            )
    known = {str(s.get("name") or "") for s in report.get("steps") or [] if isinstance(s, Mapping)}
    for message in report.get("failures") or []:
        text = str(message)
        head = text.split(":", 1)[0]
        if head in known:
            continue
        out.append(_run_failure(report, "candidate", text))
    return out


def collect(reports: Iterable[Mapping[str, object]], absent: Iterable[str] = ()) -> list[Failure]:
    """Return the failures of every report, one entry per branch.

    Args:
        reports: one parsed JSON report per stage.
        absent: `stage=reason` for a report that never got written, which is a
            failure of its own: a step that died before writing says nothing
            about the branches it was going to check.

    """
    merged: dict[str, Failure] = {}
    for report in reports:
        for failure in from_report(report):
            previous = merged.get(failure.key)
            merged[failure.key] = failure if previous is None else previous.merge(failure)
    for entry in absent:
        stage, _, reason = str(entry).partition("=")
        failure = Failure(stage=stage or "run", reasons=[reason or "the step failed"])
        previous = merged.get(failure.key)
        merged[failure.key] = failure if previous is None else previous.merge(failure)
    return list(merged.values())


# ---------------------------------------------------------------------------
# the facts, the prompt, the answer
# ---------------------------------------------------------------------------


def facts(failure: Failure) -> dict[str, object]:
    """Return the bounded context one block is written from.

    Everything in here is copied out of a report, never read from the checkout:
    the model gets the failure, not a repository.
    """
    return {
        "branch": failure.branch,
        "stage": failure.stage,
        "tag": failure.tag,
        "release": failure.release,
        "reasons": failure.reason_lines()[:MAX_REASONS],
        "conflicted_files": failure.files[:MAX_FILES],
        "failing_tests": [
            {
                "repo": t.get("repo"),
                "path": t.get("path"),
                "k": t.get("k"),
                "why": t.get("why"),
            }
            for t in failure.tests[:MAX_TESTS]
        ],
        "error": failure.error[:400],
        "output_tail": failure.extract,
    }


INSTRUCTIONS = """\
Summarise one CI failure for a maintainer. Output ONLY 3 to 5 lines, each \
starting with "- ", each ONE short sentence (at most 200 characters): where it \
breaks, why, and what to do. No preamble, no heading, no blank line, no code \
fence, no markdown, no link, no politeness, no restating these instructions. \
Name the branch, the tag and the paths that matter; do not explain what a merge \
or a test is. English.
"""


def prompt(failure: Failure) -> str:
    """Build the model's whole input: the instruction and the bounded facts."""
    return INSTRUCTIONS + "\nFacts:\n" + json.dumps(facts(failure), indent=2) + "\n"


def models_json(base_url: str, model: str) -> str:
    """Return the `models.json` that points pi at the inference provider.

    The key is the literal `$JUSTAI_INFERENCE_TOKEN`, which pi interpolates from
    the environment: the secret is never written to a file, and the file this
    writes lives in a temporary directory that dies with the process.
    """
    return json.dumps(
        {
            "$schema": "https://pi.dev/schemas/models.schema.json",
            "providers": {
                "justai": {
                    "name": "JustAI inference",
                    "baseUrl": base_url,
                    "api": "openai-completions",
                    "apiKey": "$JUSTAI_INFERENCE_TOKEN",
                    "authHeader": True,
                    "models": [
                        {
                            "id": model.split("/", 1)[-1],
                            "name": model.split("/")[-1],
                            "reasoning": False,
                            "cost": {
                                "input": 0,
                                "output": 0,
                                "cacheRead": 0,
                                "cacheWrite": 0,
                            },
                            "contextWindow": CONTEXT_WINDOW,
                            "maxTokens": MAX_TOKENS,
                        }
                    ],
                }
            },
        }
    )


def run_agent(
    prompt_text: str,
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    binary: str = "pi",
    timeout: int = AGENT_TIMEOUT,
) -> str:
    """Ask the model for a block; return its answer, or raise BlockError.

    `--tools ''` is the whole safety of this call: the model has no tool, so it
    cannot read the checkout it is summarising. `--no-session` keeps a
    throwaway run out of any session history.
    """
    with tempfile.TemporaryDirectory(prefix="justai-ci-agent-") as home:
        Path(home, "models.json").write_text(models_json(base_url, model), encoding="utf-8")
        env = {**os.environ, "PI_CODING_AGENT_DIR": home}
        try:
            done = subprocess.run(
                [
                    binary,
                    "--print",
                    "--no-session",
                    "--model",
                    model,
                    "--tools",
                    "",
                    prompt_text,
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env=env,
            )
        except FileNotFoundError as exc:
            raise BlockError(f"{binary}: not installed") from exc
        except subprocess.TimeoutExpired as exc:
            raise BlockError(f"{binary}: no answer in {timeout}s") from exc
    if done.returncode != 0:
        detail = " ".join((done.stderr or done.stdout or "").split())[:200]
        raise BlockError(f"{binary} exit {done.returncode}: {detail}")
    if not done.stdout.strip():
        raise BlockError(f"{binary} answered nothing")
    return done.stdout


def fence(line: str) -> bool:
    """Tell whether a line opens or closes a code fence."""
    return bool(FENCE.match(line))


def sanitize(answer: str) -> list[str] | None:
    """Return the bullets a model's answer carries, or None when it has none.

    Bullets are kept, everything else is dropped: a preamble, a heading and a
    closing line are not facts. A line carrying markup or a link is dropped
    whole -- an issue body is prose about a failure, and a model that answers
    with HTML or a URL was not answering this question. A line longer than
    :data:`MAX_LINE_CHARS` is cut on a word boundary, and anything past
    :data:`MAX_LINES` bullets is dropped: a block that needs more is a report.
    """
    lines: list[str] = []
    fenced = False
    for raw in answer.splitlines():
        if fence(raw):
            fenced = not fenced
            continue
        if fenced or not BULLET.match(raw) or FORBIDDEN.search(raw):
            continue
        text = " ".join(BULLET.sub("", raw).split())
        if not text:
            continue
        if len(text) > MAX_LINE_CHARS:
            text = text[:MAX_LINE_CHARS].rsplit(" ", 1)[0] + " …"
        lines.append(f"- {text}")
        if len(lines) == MAX_LINES:
            break
    return lines or None


def fallback(failure: Failure) -> list[str]:
    """Build the block from the machine facts alone.

    This is what an issue carries when the model is unreachable, so it says the
    same three things the model would: what is broken, on what, and what to do
    about it -- with the paths or the selection that makes it actionable.
    """
    where = failure.tag or "the release"
    stage = f" ({failure.stage})" if failure.stage else ""
    lines = [f"- {failure.key} fails on {where}{stage}: {failure.reason_lines()[0]}"]
    if failure.files:
        shown = ", ".join(failure.files[:MAX_FILES])
        if len(failure.files) > MAX_FILES:
            shown += f" and {len(failure.files) - MAX_FILES} more"
        lines.append(f"- conflicted paths: {shown}")
    if failure.tests:
        first = failure.tests[0]
        selection = f"{first.get('repo')}:{first.get('path')}"
        if first.get("k"):
            selection += f" -k {first.get('k')}"
        lines.append(f"- failing selection: {selection} ({first.get('why')})")
    if failure.error and failure.error not in failure.reason_lines():
        lines.append(f"- error: {' '.join(failure.error.split())[:200]}")
    action = (
        f"- rebase {failure.branch} onto {failure.tag} and resolve the conflict"
        if failure.files and failure.branch
        else "- make the failing selection pass again on the candidate"
        if failure.tests
        else "- read the job log: the step failed before it could name a branch"
    )
    return lines[: MAX_LINES - 1] + [action]


def block(
    failure: Failure,
    *,
    use_agent: bool = True,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    binary: str = "pi",
    timeout: int = AGENT_TIMEOUT,
) -> tuple[list[str], str, str]:
    """Return (lines, source, why-nothing-came-from-the-model).

    `source` is `model` or `fallback`; `why` is empty when the model answered.
    """
    if use_agent:
        try:
            answer = run_agent(
                prompt(failure),
                model=model,
                base_url=base_url,
                binary=binary,
                timeout=timeout,
            )
        except BlockError as exc:
            return fallback(failure), "fallback", str(exc)
        lines = sanitize(answer)
        if lines is None:
            return fallback(failure), "fallback", "the answer carried no bullet"
        return lines, "model", ""
    return fallback(failure), "fallback", "the agent was not asked"


def blocks(
    failures: Iterable[Failure],
    *,
    use_agent: bool = True,
    **kwargs: object,
) -> list[dict[str, object]]:
    """Return one block per failure, in the order they were collected."""
    out: list[dict[str, object]] = []
    for failure in failures:
        lines, source, why = block(failure, use_agent=use_agent, **kwargs)
        out.append(
            {
                "key": failure.key,
                "branch": failure.branch,
                "lines": lines,
                "source": source,
                "why": why,
                "signature": failure.signature(),
            }
        )
    return out


def markdown(failures: list[Failure], rendered: list[Mapping[str, object]]) -> str:
    """Render what the issues will carry, for the step summary."""
    if not failures:
        return "## justai-ci blocks\n\nNothing failed: no issue to write.\n"
    lines = ["## justai-ci blocks", ""]
    for failure, entry in zip(failures, rendered):
        lines.append(f"### `{failure.key}` ({entry['source']})")
        lines.append("")
        lines.extend(str(line) for line in entry["lines"])
        lines.append("")
        if entry.get("why"):
            lines.append(f"machine block: {entry['why']}")
            lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--report",
        action="append",
        default=[],
        type=Path,
        help="a gate or fold JSON report; repeatable",
    )
    parser.add_argument(
        "--absent",
        action="append",
        default=[],
        metavar="STAGE=REASON",
        help="a step that failed before writing its report",
    )
    parser.add_argument("--tag", default="", help="upstream tag, when no report says it")
    parser.add_argument("--release", default="")
    parser.add_argument("--facts-out", type=Path, default=None)
    parser.add_argument("--blocks-out", type=Path, default=None)
    parser.add_argument("--summary-markdown", type=Path, default=None)
    parser.add_argument("--no-agent", action="store_true", help="machine blocks only")
    parser.add_argument("--model", default=os.environ.get("JUSTAI_CI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--pi", default="pi", help="the pi binary")
    parser.add_argument("--timeout", type=int, default=AGENT_TIMEOUT)
    parser.add_argument("--print", dest="show", action="store_true", help="print the blocks")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    # A report that cannot be read is a failure of the run, not of this tool: it
    # becomes a block of its own, because a red run that opens no issue is the
    # notification failure this whole pipeline exists to prevent.
    absent = list(args.absent)
    reports: list[dict] = []
    for path in args.report:
        try:
            report = load_report(path)
            from_report(report)  # a shape nobody reads must not vanish silently
        except BlockError as exc:
            absent.append(f"report={path.name}: {exc}")
            continue
        reports.append(report)
    failures = collect(reports, absent)
    for failure in failures:
        if not failure.tag and args.tag:
            failure.tag = args.tag
        if not failure.release and args.release:
            failure.release = args.release
    rendered = blocks(
        failures,
        use_agent=not args.no_agent,
        model=args.model,
        base_url=args.base_url,
        binary=args.pi,
        timeout=args.timeout,
    )
    if args.facts_out:
        args.facts_out.write_text(
            json.dumps({"facts": [facts(f) for f in failures]}, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.blocks_out:
        args.blocks_out.write_text(
            json.dumps({"blocks": rendered}, indent=2) + "\n", encoding="utf-8"
        )
    text = markdown(failures, rendered)
    if args.summary_markdown:
        args.summary_markdown.write_text(text, encoding="utf-8")
    if args.show or not (args.facts_out or args.blocks_out):
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
