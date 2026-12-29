#!/usr/bin/env python3
"""Give a new upstream release its own branch, and point the manifest at it.

`branches.yaml` names one integration branch (`release:`) and the upstream tag it
was cut from (`upstream_tag:`). A new upstream release means a new release
branch — `release/<tag>+justai1`, cut from the tag — and never a rebase of the
old one (docs/BRANCHING.md says why: the old branch's history is what was
deployed, and folding the still-active branches onto a newer tag would rebuild a
history that can never fast-forward).

This tool answers one question, "does the newest upstream release have its
branch yet?", and does the two writes that answer needs:

1. create `release/<tag>+justai1` at the tag commit and push it;
2. rewrite `release:` and `upstream_tag:` in `branches.yaml`, commit it as
   `[CI] Move the release to <tag> (JUSTAI)` and push that.

It reads the latest **final** tag from the upstream URL (`vX.Y.Z`; an `rc`,
`dev` or `.post` tag is not a release and is skipped), never from the local
clone, so a fork whose tags lag still sees the release. Nothing is written
without `--apply`, and a refused push is reported, never forced.

How many entries the fold would take is reported. The fold skips a branch only
when the release's own history carries its `Justai-Branch` trailer, and the
branch this tool has just created is the tag, so it marks nothing and every
`active`/`ready` entry is folded onto it. That is what makes this step give the
next release the previous one's features instead of an empty branch. This tool
never decides what a release carries; it says what the next fold would.

Exit status: 0 the release state is known (needed or not), 2 unusable manifest,
repository or option, including a refused push.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import branch_manifest
import check_branch_fusion as gate
import release_guard

#: The suffix a release branch carries when it is cut from a new tag.
RELEASE_SUFFIX = "+justai1"

#: The two top-level fields the manifest is moved with. Matched at column zero,
#: so an indented `release:` (a nested key) is left alone, and two top-level ones
#: are refused as ambiguous rather than guessed between.
RELEASE_FIELD = re.compile(r"^release:[ \t]*(\S+)[ \t]*$", re.MULTILINE)
TAG_FIELD = re.compile(r"^upstream_tag:[ \t]*(\S+)[ \t]*$", re.MULTILINE)


class ReleaseError(RuntimeError):
    """The release state cannot be read or written."""


def latest_final_tag(upstream: str) -> str:
    """Return the newest final release tag of `upstream`, from its own refs.

    `git ls-remote --tags` is one request and no object, which is why it is
    preferred over the GitHub releases API: no token, no rate limit, and it
    lists what the repository actually carries.
    """
    tags = gate.sort_tags(gate.remote_final_tags(upstream))
    if not tags:
        raise ReleaseError(f"no final release tag on {upstream}")
    return tags[-1]


def release_name(tag: str, manifest: branch_manifest.Manifest) -> str:
    """Return the release branch a tag belongs to.

    The manifest's own name wins when it already points at this tag: an operator
    who had to cut `+justai2` wrote it down, and a tool that recomputed `+justai1`
    would create a second release branch beside it.
    """
    if manifest.upstream_tag == tag and manifest.release:
        return manifest.release
    return f"release/{tag}{RELEASE_SUFFIX}"


def remote_head(remote: str, branch: str) -> str:
    """Return the commit a branch is at on `remote`, or "" when it is absent."""
    done = gate.git("ls-remote", "--heads", remote, f"refs/heads/{branch}", check=False)
    if done.returncode != 0:
        raise ReleaseError(f"git ls-remote {remote} failed: {done.stderr.strip()}")
    out = done.stdout.strip()
    if not out:
        return ""
    return out.split("\t", 1)[0]


def update_manifest_text(text: str, tag: str, release: str) -> str:
    """Rewrite the two fields, leaving every other byte of the file alone.

    A hand-written manifest carries a long comment header that says what each
    field means; a tool that round-tripped the YAML through a parser would
    delete those comments and reflow the notes, so the two lines are the only
    thing this touches.
    """
    if len(RELEASE_FIELD.findall(text)) != 1:
        raise ReleaseError("branches.yaml must carry exactly one top-level `release:`")
    if len(TAG_FIELD.findall(text)) != 1:
        raise ReleaseError(
            "branches.yaml must carry exactly one top-level `upstream_tag:`"
        )
    text = RELEASE_FIELD.sub(f"release: {release}", text, count=1)
    return TAG_FIELD.sub(f"upstream_tag: {tag}", text, count=1)


def commit_and_push(
    path: Path, subject: str, body: str, remote: str, push_ref: str, apply: bool
) -> tuple[str, str]:
    """Commit one file and push it to `push_ref`; return (sha, refusal).

    Only `path` is staged: this runs in a checkout that also carries a virtualenv
    and other build state, and `git add -A` in a shared tree is how somebody
    else's work gets committed.
    """
    gate.git("add", "--", str(path))
    staged = gate.git("diff", "--cached", "--name-only", check=False).stdout.strip()
    if not staged:
        return "", ""
    if not apply:
        return "", ""
    message = subject + (f"\n\n{body}" if body else "")
    done = gate.git(
        "-c", "commit.gpgsign=false", "commit", "-m", message, "--", str(path), check=False
    )
    if done.returncode != 0:
        raise ReleaseError(f"git commit failed: {done.stderr.strip()}")
    sha = gate.git_out("rev-parse", "--verify", "HEAD")
    pushed = gate.git("push", remote, f"HEAD:refs/heads/{push_ref}", check=False)
    if pushed.returncode != 0:
        return sha, pushed.stderr.strip() or f"git push exit {pushed.returncode}"
    return sha, ""


def decide(
    manifest: branch_manifest.Manifest, tag: str, remote: str
) -> tuple[str, bool, list[str]]:
    """Return (release branch, whether it exists, why the manifest must move).

    A pending feature on an already tagged baseline selects the next justaiN
    automatically. An explicit `release_impact: fix` stays on the current one;
    omitting the field means feature, so an agent cannot make a major change
    look minor by forgetting to classify it.
    """
    release = release_name(tag, manifest)
    reasons: list[str] = []
    if manifest.upstream_tag == tag:
        pending = release_guard.feature_release_required(manifest, Path.cwd())
        if pending:
            release = release_guard.next_release_name(release)
            reasons.append(
                f"new feature(s) on a tagged release: {', '.join(pending)}; "
                f"fold them into {release}, not {manifest.release}"
            )
    exists = bool(remote_head(remote, release))
    if not exists:
        reasons.append(f"`{release}` does not exist on {remote}")
    if manifest.upstream_tag != tag:
        reasons.append(
            f"branches.yaml points at `{manifest.upstream_tag}`, upstream is at `{tag}`"
        )
    if manifest.release != release and exists:
        reasons.append(
            f"branches.yaml names `{manifest.release}` and `{release}` is the branch "
            "for this tag: which one the release is, is a human decision"
        )
    return release, exists, reasons


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="branches.yaml", type=Path)
    parser.add_argument(
        "--upstream",
        default="https://github.com/vllm-project/vllm.git",
        help="where the final release tags are read from",
    )
    parser.add_argument("--tag", default="", help="upstream tag; default: the latest")
    parser.add_argument("--remote", default="origin", help="where branches are pushed")
    parser.add_argument(
        "--push-ref",
        default="",
        help="branch the manifest commit goes to (default: the checked-out branch)",
    )
    parser.add_argument("--apply", action="store_true", help="create and push, commit")
    parser.add_argument("--no-fetch", action="store_true", help="never go online")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--summary-markdown", type=Path, default=None)
    return parser.parse_args(argv)


def markdown(state: dict[str, object]) -> str:
    """Render the state as markdown, for a log or for $GITHUB_STEP_SUMMARY."""
    lines = [f"## upstream release: `{state['tag']}`", ""]
    lines.append(f"- release branch: `{state['release']}`"
                 f" ({'exists' if state['release_exists'] else 'missing'})")
    lines.append(f"- manifest: `{state['manifest_release']}` from `{state['manifest_tag']}`")
    lines.append(f"- action: {'needed' if state['needed'] else 'nothing to do'}")
    for reason in state["reasons"]:
        lines.append(f"    - {reason}")
    applied = state["applied"]
    if applied.get("branch_created"):
        lines.append(f"- created `{applied['branch_created']}`")
    if applied.get("manifest_commit"):
        lines.append(f"- manifest commit `{applied['manifest_commit'][:10]}`")
    if state.get("refused"):
        lines.append(f"- **refused**: {state['refused']}")
    lines.append(f"- branches the fold takes: {state['fold_branches']}")
    for warning in state["warnings"]:
        lines.append(f"- warning: {warning}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    state: dict[str, object] = {
        "generated_unix": int(time.time()),
        "upstream": args.upstream,
        "tag": args.tag,
        "tag_commit": "",
        "release": "",
        "release_exists": False,
        "manifest_release": "",
        "manifest_tag": "",
        "needed": False,
        "reasons": [],
        "applied": {"branch_created": "", "manifest_commit": ""},
        "fold_branches": 0,
        "warnings": [],
        "refused": "",
    }
    code = 0
    try:
        manifest = branch_manifest.load(args.manifest)
        state["manifest_release"] = manifest.release
        state["manifest_tag"] = manifest.upstream_tag
        state["fold_branches"] = len(manifest.checked())
        tag = args.tag or latest_final_tag(args.upstream)
        state["tag"] = tag
        tag_commit = gate.ensure_tag(tag, args.upstream, fetch=not args.no_fetch)
        state["tag_commit"] = tag_commit
        release, exists, reasons = decide(manifest, tag, args.remote)
        state["release"] = release
        state["release_exists"] = exists
        state["reasons"] = reasons
        state["needed"] = bool(reasons)
        if not manifest.checked():
            state["warnings"].append(
                "no entry is `active` or `ready`: a new release branch folds "
                "nothing at all"
            )
        if state["needed"] and args.apply:
            applied = state["applied"]
            assert isinstance(applied, dict)
            if not exists:
                pushed = gate.git(
                    "push",
                    args.remote,
                    f"{tag_commit}:refs/heads/{release}",
                    check=False,
                )
                if pushed.returncode != 0:
                    raise ReleaseError(
                        f"the push of `{release}` was refused: {pushed.stderr.strip()}"
                    )
                applied["branch_created"] = release
            push_ref = args.push_ref or gate.git_out(
                "rev-parse", "--abbrev-ref", "HEAD"
            )
            if not push_ref or push_ref == "HEAD":
                raise ReleaseError(
                    "--push-ref is required in a detached checkout: say which branch "
                    "carries the manifest"
                )
            text = args.manifest.read_text(encoding="utf-8")
            moved = update_manifest_text(text, tag, release)
            if moved != text:
                args.manifest.write_text(moved, encoding="utf-8")
                sha, refused = commit_and_push(
                    args.manifest,
                    f"[CI] Move the release to {tag} (JUSTAI)",
                    "The tag has its own release branch; the fold starts from it, "
                    "and the old release is left to the history it was deployed from.",
                    args.remote,
                    push_ref,
                    apply=True,
                )
                applied["manifest_commit"] = sha
                if refused:
                    raise ReleaseError(f"the manifest commit was refused: {refused}")
    except (ReleaseError, branch_manifest.ManifestError, gate.GateError) as exc:
        state["refused"] = str(exc)
        code = 2
        print(f"ci_release_branch: {exc}", file=sys.stderr)
    text = markdown(state)
    print(text, end="")
    if args.summary_markdown:
        args.summary_markdown.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
