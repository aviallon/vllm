#!/usr/bin/env python3
"""Build a release candidate by folding `branches.yaml`, prove it, advance.

`scripts/check_branch_fusion.py` answers "does this branch still merge, and do
the declared selections still pass?" against the checkout it runs in. This tool
answers the next question: **what exactly would the next release be, and does
that thing work?**

It folds every branch the manifest declares `active` or `ready` and the release
being built does not already hold, in `order`, onto the release tip: one linear
squash commit per branch, decided by `git merge-tree` and materialised by
`git commit-tree`, so no working tree is touched and the release branch is never
moved to build a candidate. The squash chain's tip is the candidate. `parked` is
left out (the branch is abandoned) and so is `blocked` (it is reported, not
folded).

Three rules shape that history, and they are the manifest's, not the tool's:

* **one feature, one commit, one subject the manifest wrote** (`commit:`, and
  `body:` for what the diff cannot say). The subject follows upstream's tag
  convention and ends with the fork's `(JUSTAI)` marker, so `git log` of a
  release reads like upstream's with fourteen of our subjects in it.
* **a merge that changes no path creates no commit.** A branch folded twice, or
  whose change already landed under another branch, is reported `already
  applied` and contributes no second subject for one feature.
* **the release carries no CI overlay.** The overlay lives on the branch that
  holds the manifest; a feature branch cut from an older release carries an
  older copy of it, and that copy is kept out instead of being folded back.

Each fold commit carries a `Justai-Branch: <name>` trailer, and the fold skips
every branch whose name already appears in the release's history: the release
says what is in it, so `branches.yaml`'s `status:` does not have to be kept up
to date, and running the same fold twice folds nothing the second time. That
trailer is the *only* exclusion, and the manifest has no status that pretends to
be one. A release branch cut from a new tag has no history to carry a marker, so
every declared branch is folded there -- which is how a new upstream tag gets all
fourteen features and not an empty chain. Nothing
is written back to the manifest, which stays what it declared itself to be:
the order, the subjects, the selections. The declared pytest selections then
run **on the candidate tree** -- in a throwaway worktree detached at that
commit, with a throwaway interpreter -- because a candidate that is only proven
as a tree is not proven as a checkout. Four checks run on it before them, whatever it
declares: build conditionals, missing modules, undefined names (see
`default_checks`) and a real `cmake` configure plus compilation of the units the
range touches (`compile_check`, in the ROCm integration image). They are the
classes of defect the selections cannot see, and one release was reported green
while carrying five of them.

Nothing is written unless `--apply` is given, and even then the release only
moves on a fast-forward, is never force-pushed, and does not move at all when
the candidate is red.

Exit status: 0 green, 1 red, 2 unusable manifest, repository or option.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import branch_manifest
import check_branch_fusion as gate

#: What a ref name may keep from a branch name (`+` and `.` are legal in git).
REF_SAFE = re.compile(r"[^A-Za-z0-9._+-]+")
#: The tools a throwaway integration environment needs to exist at all.
VENV_PACKAGES = ("pyyaml", "pytest")


def absolute_path(path: str | os.PathLike[str]) -> Path:
    """Return `path` absolute without resolving symlinks.

    A venv's `bin/python` is a symlink to the base interpreter; resolving it
    would leave the venv. Every path passed to a subprocess with its own `cwd`
    goes through this before the change.
    """
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


class IntegrationError(RuntimeError):
    """The tool cannot run (repository, option or environment problem)."""


# ---------------------------------------------------------------------------
# git plumbing
# ---------------------------------------------------------------------------


def common_dir() -> Path:
    """Return the git common directory of this checkout (worktrees share it)."""
    return Path(gate.git_out("rev-parse", "--git-common-dir")).resolve()


def is_ancestor(older: str, newer: str) -> bool:
    """Tell whether `older` is reachable from `newer`."""
    done = gate.git("merge-base", "--is-ancestor", older, newer, check=False)
    return done.returncode == 0


def short(sha: str) -> str:
    """Return the 10-character abbreviation used in every report line."""
    return sha[:10]


def ref_exists(ref: str) -> bool:
    """Tell whether a full ref name resolves."""
    done = gate.git("rev-parse", "--verify", "--quiet", ref, check=False)
    return done.returncode == 0


def rev(ref: str) -> str:
    """Resolve a ref or revision to a commit id."""
    return gate.git_out("rev-parse", "--verify", f"{ref}^{{commit}}")


def tree_of(ref: str) -> str:
    """Return the tree a commit points at."""
    return gate.git_out("rev-parse", "--verify", f"{ref}^{{tree}}")


def worktree_paths() -> set[str]:
    """Return every path git currently registers as a linked worktree."""
    out = gate.git_out("worktree", "list", "--porcelain")
    return {
        line[len("worktree ") :]
        for line in out.splitlines()
        if line.startswith("worktree ")
    }


def commit_message(branch: branch_manifest.Branch) -> str:
    """Return the message of the commit one feature becomes in the release.

    The manifest carries it (`commit:` and `body:`), verbatim: the release's
    history is written the way upstream writes a subject, and a tool that
    composed it from `notes` produced `squash <name>: <a paragraph>` -- a
    message that named neither the kind of change nor the area it touched.

    The one thing the tool adds is the `Justai-Branch` trailer: it is what makes
    the fold idempotent, so it cannot live in a file the fold would have to
    trust to be current.

    Args:
        branch: the entry being folded.

    Returns:
        The full commit message, trailer block included.

    Raises:
        IntegrationError: the entry declares no subject.

    """
    if not branch.commit:
        raise IntegrationError(
            f"{branch.name} declares no `commit:` subject, so the release commit "
            "would have no message; write it in the manifest first"
        )
    return gate.with_branch_trailer(branch.message, branch.name)


# ---------------------------------------------------------------------------
# what to fold
# ---------------------------------------------------------------------------


@dataclass
class Step:
    """One feature's place in the candidate."""

    name: str
    ref: str
    order: int
    status: str
    notes: str
    commit: str = ""
    sha: str = ""
    conflicted: bool = False
    files: tuple[str, ...] = ()
    error: str = ""
    stripped: tuple[str, ...] = ()
    already_applied: bool = False
    tests: list[dict[str, object]] = field(default_factory=list)

    def folded(self) -> bool:
        """Tell whether this branch's content is in the candidate."""
        return not (self.error or self.conflicted) and bool(
            self.sha or self.already_applied
        )

    def failing(self) -> list[str]:
        """Return why this step makes the candidate red."""
        if self.error:
            return [self.error]
        if self.conflicted:
            return ["conflicts with the fold: " + ", ".join(self.files)]
        return [
            f"{t['outcome']}: {t['repo']}:{t['path']} ({t['why']})"
            for t in self.tests
            if t["outcome"] == "FAIL"
        ]


def proposed_branch(
    manifest: branch_manifest.Manifest, name: str
) -> branch_manifest.Branch:
    """Return the entry for a branch offered with `--branch`.

    A branch the manifest already declares is folded with its declared order and
    tests; a branch it does not declare yet is folded last, which is what
    "propose it as a new manifest entry" means: it lands after everything that
    is already queued, and it declares no tests until it is written down.
    """
    declared = manifest.by_name.get(name)
    if declared is not None:
        return declared
    feat, parking = (
        branch_manifest.FEAT_NAME.match(name),
        branch_manifest.PARKING_NAME.match(name),
    )
    if not (feat or parking):
        raise IntegrationError(
            f"--branch {name}: a branch is feat/<domain>/<slug> or parking/<slug>"
        )
    domain = feat.group("domain") if feat else "ci"
    if domain not in branch_manifest.DOMAINS:
        raise IntegrationError(
            f"--branch {name}: domain {domain} is not one of "
            f"{list(branch_manifest.DOMAINS)}"
        )
    orders = [b.order for b in manifest.branches]
    return branch_manifest.Branch(
        name=name,
        domain=domain,
        status="ready",
        order=(max(orders) + 10) if orders else 10,
    )


def fold_set(
    manifest: branch_manifest.Manifest,
    proposed: branch_manifest.Branch | None,
    marked: frozenset[str] = frozenset(),
) -> tuple[list[branch_manifest.Branch], list[str], list[branch_manifest.Branch]]:
    """Return the branches to fold, any warnings, and those already in the release.

    A branch whose name `marked` holds is in the release already, whatever the
    manifest's `status:` says: it is skipped without a merge attempt and without
    a commit, which is what makes a second run fold nothing. The converse is the
    half that matters on a new tag: a branch the history does *not* mark is
    folded -- on a release branch cut from a fresh tag, no trailer exists yet,
    and any other rule of thumb would fold nothing at all.

    Args:
        manifest: the parsed manifest.
        proposed: the entry offered with `--branch`, if any.
        marked: the branch names the release's history carries.

    Returns:
        The branches to fold in integration order, the warnings to print, and
        the branches skipped because the release already holds them.

    """
    warnings: list[str] = []
    declared = list(manifest.checked())
    in_release = [b for b in declared if b.name in marked]
    entries = [b for b in declared if b.name not in marked]
    if proposed is not None:
        if proposed.name in marked:
            if proposed.name not in {b.name for b in in_release}:
                in_release.append(proposed)
        elif proposed.is_parked:
            warnings.append(
                f"--branch {proposed.name} is declared {proposed.status}: "
                "an abandoned branch is not folded, whatever the release holds"
            )
        else:
            entries = [b for b in entries if b.name != proposed.name]
            entries.append(proposed)
    entries.sort(key=lambda b: (b.order, b.name))
    return entries, warnings, in_release


# ---------------------------------------------------------------------------
# the fold: branches -> one linear squash chain
# ---------------------------------------------------------------------------


def build_candidate(
    entries: list[branch_manifest.Branch],
    start: str,
    ident: tuple[str, str],
    sign: bool,
    overlay: tuple[str, ...] = (),
    reference: str = "",
    *,
    manifest: branch_manifest.Manifest | None = None,
    branch_refs: dict[str, str] | None = None,
    tag: str = "",
) -> tuple[list[Step], str]:
    """Fold the branches onto `start`, returning the steps and the candidate tip.

    Each step is `git merge-tree` of the previous step's commit with the branch,
    materialised as a commit that has **one** parent: the release is linear, one
    commit per feature, exactly what `git merge --squash` + `git commit` leaves
    behind, with the message the manifest declares for it. The fold stops at the
    first conflict, because every later step would be a merge into a tree that
    does not exist.

    A step whose merge changes no path creates no commit: the branch's content
    is already in the candidate (it was folded twice, or its change was folded
    earlier under another branch), and a commit with an empty diff is a second
    entry in the log for one feature. The release `v0.35.0+justai1` carried one
    -- `6b8a7e5381` -- for exactly that reason.

    Args:
        entries: the branches to fold, in integration order.
        start: the commit to fold onto.
        ident: (name, email) of the commits' author and committer.
        sign: sign the fold commits.
        overlay: paths no branch contributes (`check_branch_fusion.landable`).
        reference: the lineage each branch's base is read from
            (`check_branch_fusion.base_for`); empty lets git compute them.
        manifest: parsed manifest, to derive each branch's base from its
            declared parents.
        branch_refs: branch name to ref map; built from `manifest` if omitted.
        tag: upstream tag the derived bases are built against; defaults to
            `start`.

    Returns:
        One step per branch attempted, and the candidate tip.

    """
    resolver: gate.DerivedBaseResolver | None = None
    if manifest is not None:
        refs = branch_refs
        if refs is None:
            refs = gate.resolve_branch_refs(
                manifest, [branch.name for branch in entries]
            )
        resolver = gate.DerivedBaseResolver(tag or start, manifest, refs)
    steps: list[Step] = []
    parent = start
    for branch in entries:
        ref = gate.resolve_ref(branch.name)
        step = Step(
            name=branch.name,
            ref=ref or "",
            order=branch.order,
            status=branch.status,
            notes=branch.notes,
            commit=branch.commit,
        )
        steps.append(step)
        if ref is None:
            step.error = "declared but not pushed (no origin/ or local branch)"
            break
        land, kept_out = gate.landable(ref, overlay)
        step.stripped = kept_out
        if resolver is not None:
            base = gate.base_for(
                branch.name,
                reference,
                parent,
                tag=tag or start,
                resolver=resolver,
            )
        elif reference:
            base = gate.base_for(ref, reference, parent)
        else:
            base = None
        result = gate.merge_one(parent, land, base)
        step.files = result.files
        if result.error:
            step.error = result.error
            break
        if result.conflicted:
            step.conflicted = True
            break
        if result.tree == tree_of(parent):
            step.already_applied = True
            continue
        parent = gate.commit_tree(
            result.tree,
            [parent],
            commit_message(branch),
            ident=ident,
            sign=sign,
        )
        step.sha = parent
    return steps, parent


# ---------------------------------------------------------------------------
# the interpreter the candidate is tested with
# ---------------------------------------------------------------------------


def has_pytest(python: str) -> bool:
    """Tell whether an interpreter can run the declarations and the manifest."""
    done = subprocess.run(
        [python, "-c", "import pytest, yaml"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode == 0


def integration_runner(
    args: argparse.Namespace, manifest: branch_manifest.Manifest
) -> tuple[gate.Runner, str]:
    """Return how the candidate is tested, and how that was decided.

    An image named by `--container` or declared by the manifest wins: a venv of
    pytest and pyyaml is enough for a selection that is pure Python and
    visibly not enough for one that imports `torch`, and the dependency list of
    vllm is not something to rebuild on every run. The venv stays the fallback,
    so a candidate can still be tested on a machine with no container engine.
    """
    image = args.container or ("" if args.no_container else manifest.integration_image)
    if not image:
        python, how = integration_python(args)
        return gate.Runner(python=python), how
    how = "--container" if args.container else "the manifest's integration_image"
    return gate.container_runner(image, args.container_engine), how


def integration_python(args: argparse.Namespace) -> tuple[str, str]:
    """Return the interpreter to test the candidate with, and how it was got.

    `--python` uses an interpreter as it is; otherwise a venv is reused when it
    already carries the two tools, and created only when it does not, so a
    second run costs nothing.
    """
    if args.python:
        python = str(absolute_path(args.python))
        if not has_pytest(python):
            raise IntegrationError(f"--python {python} cannot `import pytest, yaml`")
        return python, "--python"
    venv = (
        absolute_path(args.venv) if args.venv else common_dir() / "integration-venv"
    )
    python = str(venv / "bin" / "python")
    if Path(python).exists() and has_pytest(python):
        return python, f"reused venv {venv}"
    if not Path(python).exists():
        done = subprocess.run(
            [sys.executable, "-m", "venv", str(venv)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise IntegrationError(
                f"cannot create a venv at {venv}: {done.stderr.strip()}"
            )
    done = subprocess.run(
        [python, "-m", "pip", "install", "--quiet", *VENV_PACKAGES],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise IntegrationError(
            f"cannot install {VENV_PACKAGES} in {venv}: {done.stderr.strip()[-400:]}"
        )
    return python, f"created venv {venv}"


# ---------------------------------------------------------------------------
# the candidate worktree
# ---------------------------------------------------------------------------


def add_candidate_worktree(root: Path, name: str, sha: str) -> Path:
    """Check the candidate out in a worktree of its own, removing a stale one."""
    root = absolute_path(root)
    path = root / name
    if path.exists() or str(path) in worktree_paths():
        remove_candidate_worktree(path)
    root.mkdir(parents=True, exist_ok=True)
    gate.git("worktree", "add", "--detach", str(path), sha)
    return path


def remove_candidate_worktree(path: Path) -> None:
    """Remove a candidate worktree, including the files tests left in it."""
    path = absolute_path(path)
    gate.git("worktree", "remove", "--force", str(path), check=False)
    shutil.rmtree(path, ignore_errors=True)
    gate.git("worktree", "prune", check=False)


def cleanup_report(path: Path, kept: bool) -> dict[str, object]:
    """Measure what is left of the worktree after the run."""
    present = str(path) in worktree_paths()
    return {
        "worktree": str(path),
        "kept": kept,
        "registered": present,
        "on_disk": path.exists(),
        "clean": kept or not (present or path.exists()),
    }


# ---------------------------------------------------------------------------
# the smoke checks
# ---------------------------------------------------------------------------


def in_tree(worktree: Path, module: str) -> bool:
    """Tell whether a top-level module of that name ships in this checkout."""
    return gate.module_in_tree(worktree, module)


def classify_import(
    worktree: Path, stderr: str, *, container: bool = False
) -> tuple[str, str]:
    """Tell an environment gap from a candidate defect, from the traceback.

    `import vllm` in a venv that only carries pytest and pyyaml cannot fail for
    a reason that is the candidate's fault: vllm imports torch at module level.
    So a `ModuleNotFoundError` naming a module the checkout does **not** ship is
    an environment gap (SKIP, with the module named) -- and a missing module
    that *is* in the tree, a container image's run, an ImportError, a syntax
    error, anything else, is a defect of the candidate (FAIL). The classifier
    itself is shared with the declared selections (`gate.missing_environment_module`).
    """
    module = gate.missing_environment_module(worktree, stderr, container=container)
    if module:
        top = module.split(".")[0]
        return "SKIP", f"the interpreter has no `{top}`, so nothing is judged"
    return "FAIL", "import failed"


def run_check(name: str, argv: list[str], worktree: Path) -> dict[str, object]:
    """Run one check against the candidate, as a smoke entry."""
    worktree = absolute_path(worktree)
    done = subprocess.run(
        argv, cwd=str(worktree), capture_output=True, text=True, check=False
    )
    entry: dict[str, object] = {"check": name, "outcome": "PASS", "why": ""}
    if done.returncode != 0:
        entry["outcome"] = "FAIL"
        entry["why"] = f"exit {done.returncode}"
        entry["tail"] = "\n".join((done.stdout + done.stderr).splitlines()[-15:])
    return entry


def default_checks(worktree: Path, base: str) -> list[dict[str, object]]:
    """Check the defect classes no declared selection can see.

    A build file whose conditionals do not balance, a model module that imports
    a file the tree does not ship, and a name a rarely executed path calls
    without importing it all pass a tree-wide pytest run: the release
    `v0.35.0+justai1` carried five of them, and this tool reported it green.

    These three are the cheap, precise pass: each names the file and line of the
    defect, where `cmake` reports "flow control statements are not properly
    nested" 300 lines away and clang reports `expected '}' at end of input` at
    the end of the file. `compile_check` then runs the real build, so a defect
    this balance cannot see -- a lost brace, a signature that no longer matches
    its registration -- is refused by the compiler rather than by a heuristic.

    They run with this tool's own interpreter and this tree's copies of the
    scripts, never the candidate's, so that a candidate cannot weaken the gate
    that judges it. None of them imports vllm; the import scan reads the range's
    own diff, which the container cannot see (the candidate is a linked worktree
    mounted alone, and its `.git` file points outside the mount).
    """
    worktree = absolute_path(worktree)
    here = Path(__file__).resolve().parent
    python = str(absolute_path(sys.executable))
    argv = [
        ("build conditionals", [here / "check_conditionals.py", worktree]),
        (
            "missing modules",
            [here / "check_missing_modules.py", worktree, base, "HEAD"],
        ),
    ]
    entries = [
        run_check(name, [python, *(str(arg) for arg in args)], worktree)
        for name, args in argv
    ]
    linter = {"check": "undefined names", "outcome": "SKIP", "why": ""}
    if not importlib.util.find_spec("ruff"):
        linter["why"] = "no ruff in this interpreter, so nothing is judged"
        return [*entries, linter]
    return [
        *entries,
        run_check(
            "undefined names",
            [
                python,
                "-m",
                "ruff",
                "check",
                "--no-cache",
                "--select",
                "F821",
                str(worktree / "vllm"),
            ],
            worktree,
        ),
    ]


def changed_paths(worktree: Path, base: str) -> list[str] | None:
    """Return the paths the candidate changes, or None when git cannot say."""
    worktree = absolute_path(worktree)
    done = subprocess.run(
        ["git", "-C", str(worktree), "diff", "--name-only", base, "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        return None
    return [line for line in done.stdout.splitlines() if line.strip()]


def compile_check(
    worktree: Path,
    base: str,
    runner: gate.Runner,
    jobs: int,
    timeout: float,
    disabled: bool,
) -> dict[str, object]:
    """Configure the candidate's build and compile the units it touches.

    This is the check that needs the ROCm integration image: `cmake`, `hipcc`
    and a HIP torch live there, and the run has no network, so the tree's
    triton kernels source is baked into the image too. In an interpreter that
    has none of that -- `--no-container` with a bare venv -- the script exits 3
    and the report says SKIP with the missing tool named: a check that cannot
    run states that instead of passing.

    The tree is mounted read-only, so the script stages a copy: `cmake` writes
    generated sources back into `csrc/`, and the candidate worktree is not where
    that belongs. What is compiled is decided by the range's own diff, which the
    container cannot read (a linked worktree's `.git` points outside the mount),
    so the paths are computed here and passed in.
    """
    worktree = absolute_path(worktree)
    entry: dict[str, object] = {
        "check": "compile csrc",
        "outcome": "SKIP",
        "why": "" if not disabled else "--no-compile was given",
        "seconds": 0.0,
    }
    if disabled:
        return entry
    touched = changed_paths(worktree, base)
    if touched is None:
        entry["outcome"] = "FAIL"
        entry["why"] = f"cannot read the range {base}..HEAD, so nothing is named"
        return entry
    script = Path(__file__).resolve().parent / "check_compiles.py"
    budget = timeout + 600
    scratch: Path | None = None
    if runner.image:
        assert runner.scratch is not None
        shutil.copy(script, runner.scratch / script.name)
        command = runner.command(
            worktree,
            [
                f"/work/{script.name}",
                "--source",
                "/src",
                "--work",
                "/work",
                "--jobs",
                str(jobs),
                "--timeout",
                str(timeout),
                "--touched",
                *touched,
            ],
        )
    else:
        root = absolute_path(
            os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
        )
        root = root / "vllm-integration"
        root.mkdir(parents=True, exist_ok=True)
        scratch = absolute_path(tempfile.mkdtemp(prefix="vllm-compile-", dir=root))
        command = [
            str(absolute_path(runner.python))
            if runner.python
            else str(absolute_path(sys.executable)),
            str(script),
            "--source",
            str(worktree),
            "--work",
            str(scratch),
            "--jobs",
            str(jobs),
            "--timeout",
            str(timeout),
            "--touched",
            *touched,
        ]
    started = time.monotonic()
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=budget, check=False
        )
    except subprocess.TimeoutExpired:
        entry["outcome"] = "FAIL"
        entry["why"] = f"did not finish in {budget}s"
        return entry
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    entry["seconds"] = round(time.monotonic() - started, 1)
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    entry["why"] = lines[-1] if lines else f"exit {done.returncode}"
    if done.returncode == 0:
        entry["outcome"] = "PASS"
    elif done.returncode != 3:
        entry["outcome"] = "FAIL"
        entry["tail"] = "\n".join((done.stdout + done.stderr).splitlines()[-15:])
    return entry


def smoke_entries(
    runner: gate.Runner,
    worktree: Path,
    base: str,
    model: str | None,
    compile_jobs: int,
    compile_timeout: float,
    no_compile: bool,
) -> list[dict[str, object]]:
    """Check the candidate imports at all, and lists a model when asked to."""
    worktree = absolute_path(worktree)
    entries: list[dict[str, object]] = default_checks(worktree, base)
    entries.append(
        compile_check(
            worktree, base, runner, compile_jobs, compile_timeout, no_compile
        )
    )
    entry: dict[str, object] = {"check": "import vllm", "outcome": "PASS", "why": ""}
    done = subprocess.run(
        runner.command(worktree, ["-c", "import vllm"]),
        cwd=str(worktree),
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        entry["outcome"], why = classify_import(
            worktree, done.stderr, container=bool(runner.image)
        )
        entry["why"] = f"{why} (exit {done.returncode})"
        if entry["outcome"] == "FAIL":
            entry["tail"] = "\n".join(done.stderr.splitlines()[-15:])
    entries.append(entry)
    if model is None:
        entries.append(
            {
                "check": "ModelRegistry",
                "outcome": "SKIP",
                "why": "no --model given; nothing to look up",
            }
        )
        return entries
    lookup = {
        "check": f"ModelRegistry has {model}",
        "outcome": "PASS",
        "why": "",
    }
    if entry["outcome"] != "PASS":
        lookup["outcome"] = "SKIP"
        lookup["why"] = "the import did not succeed, so nothing is registered"
        entries.append(lookup)
        return entries
    code = (
        "import sys\n"
        "from vllm.model_executor.models.registry import ModelRegistry\n"
        f"sys.exit(0 if {model!r} in ModelRegistry.get_supported_archs() else 1)\n"
    )
    done = subprocess.run(
        runner.command(worktree, ["-c", code]),
        cwd=str(worktree),
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        lookup["outcome"] = "FAIL"
        lookup["why"] = f"{model} is not registered (exit {done.returncode})"
        lookup["tail"] = "\n".join((done.stdout + done.stderr).splitlines()[-15:])
    entries.append(lookup)
    return entries


# ---------------------------------------------------------------------------
# the tests, on the candidate
# ---------------------------------------------------------------------------


def run_candidate_tests(
    steps: list[Step],
    entries: list[branch_manifest.Branch],
    worktree: Path,
    runner: gate.Runner,
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    """Run every declared selection with the candidate worktree as its checkout."""
    worktree = absolute_path(worktree)
    plugin_root = (
        absolute_path(args.plugin_root) if args.plugin_root else None
    )
    by_name = {b.name: b for b in entries}
    ran: list[dict[str, object]] = []
    for step in steps:
        branch = by_name.get(step.name)
        if branch is None or step.sha == "":
            continue
        for test in branch.tests:
            if test.needs_gpu and not args.gpu:
                entry = {
                    "branch": step.name,
                    "repo": test.repo,
                    "path": test.path,
                    "k": test.k,
                    "outcome": "SKIP",
                    "why": "needs a ROCm device; pass --gpu where one exists",
                    "seconds": 0.0,
                }
            else:
                entry = gate.run_tests(
                    test,
                    step.name,
                    worktree,
                    plugin_root,
                    args.test_timeout,
                    runner=runner,
                )
            step.tests.append(entry)
            ran.append(entry)
    return ran


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------


@dataclass
class Plan:
    """Everything the decision is made from."""

    release: str
    release_sha: str
    base: str
    base_sha: str
    start: str
    start_reason: str
    candidate_ref: str
    tip: str
    steps: list[Step]
    in_release: list[branch_manifest.Branch] = field(default_factory=list)
    reference: str = ""
    smoke: list[dict[str, object]] = field(default_factory=list)
    cleanup: dict[str, object] = field(default_factory=dict)
    runner: str = ""
    runner_how: str = ""
    warnings: list[str] = field(default_factory=list)
    applied: str = ""
    pushed: str = ""
    refused: str = ""
    tests_requested: bool = True

    def failures(self) -> list[str]:
        """Return every reason the candidate is red."""
        out: list[str] = []
        for step in self.steps:
            out.extend(f"{step.name}: {reason}" for reason in step.failing())
        out.extend(
            f"smoke {s['check']}: FAIL ({s['why']})"
            for s in self.smoke
            if s["outcome"] == "FAIL"
        )
        return out

    def green(self) -> bool:
        """Return whether the candidate may advance the release."""
        return not self.failures() and not self.refused

    def proven(self) -> str:
        """Say what a green verdict actually rests on, gaps included.

        A skipped smoke proves nothing, and a green that does not say so reads
        as "the candidate imports fine" when it only means "nothing could try".
        """
        ran = [t for step in self.steps for t in step.tests]
        passed = sum(1 for t in ran if t["outcome"] == "PASS")
        skipped = sum(1 for t in ran if t["outcome"] == "SKIP")
        text = f"{passed}/{len(ran)} declared selections passing"
        if skipped:
            text += f", {skipped} skipped"
        checks = sum(1 for s in self.smoke if s["outcome"] == "PASS")
        text += f", {checks}/{len(self.smoke)} candidate checks passing"
        gaps = [
            f"{s['check']}: {s['why']}" for s in self.smoke if s["outcome"] == "SKIP"
        ]
        return text + ("; nothing else was proven: " + "; ".join(gaps) if gaps else "")


def render(plan: Plan, mode: str) -> str:
    """Render the report as plain text, for a terminal or a step summary."""
    lines = [
        f"## release integration: `{plan.release}` from `{plan.base}`",
        "",
        f"- release: `{short(plan.release_sha)}`",
        f"- base `{plan.base}`: `{short(plan.base_sha)}`",
        f"- fold base: `{short(plan.start)}` ({plan.start_reason})",
        f"- branch bases: read from `{plan.reference or 'git, branch by branch'}`"
        if plan.reference
        else "- branch bases: git's own merge base per branch",
        f"- candidate: `{short(plan.tip)}`"
        + (
            f" on `{plan.candidate_ref}`"
            if plan.candidate_ref
            else " (dry run: no ref)"
        ),
        "",
    ]
    if not plan.steps:
        lines.append(
            "Nothing to fold: no declared branch is waiting for this release."
        )
    for branch in plan.in_release:
        lines.append(
            f"- `{branch.name}` (order {branch.order}, {branch.status}): already in "
            f"the release (`{gate.BRANCH_TRAILER}` in `{short(plan.start)}`'s "
            "history), not folded again"
        )
    for step in plan.steps:
        where = f"`{step.ref}`" if step.ref else "missing"
        head = f"`{step.name}` (order {step.order}, {step.status}, {where})"
        if step.conflicted:
            lines.append(f"- {head}: **CONFLICT**")
            lines.extend(f"    - `{path}`" for path in step.files)
        elif step.error:
            lines.append(f"- {head}: **ERROR** {step.error}")
        elif step.already_applied:
            lines.append(
                f"- {head}: already applied (the merge changes no path, so no "
                "commit: one feature is one subject)"
            )
        else:
            lines.append(f"- {head}: squashed as `{short(step.sha)}`")
        if step.stripped:
            lines.append(
                f"    - carried {len(step.stripped)} CI overlay path(s), kept out of "
                "the release (they live on the CI branch)"
            )
    if plan.warnings:
        lines.append("")
        lines.extend(f"warning: {w}" for w in plan.warnings)
    if plan.smoke:
        lines.append("")
        lines.append(
            "smoke (in the candidate worktree; the default checks run with this "
            f"tool's interpreter, the rest in `{plan.runner}`, {plan.runner_how}):"
        )
        for entry in plan.smoke:
            lines.append(f"- {entry['check']}: {entry['outcome']} ({entry['why']})")
            for tail_line in str(entry.get("tail", "")).splitlines()[-6:]:
                lines.append(f"    {tail_line}")
    ran = [t for step in plan.steps for t in step.tests]
    if ran:
        lines.append("")
        lines.append("pytest, on the candidate:")
        for entry in ran:
            seconds = entry.get("seconds", 0.0)
            lines.append(
                f"- `{entry['branch']}` {entry['repo']}:{entry['path']}"
                + (f" -k {entry['k']!r}" if entry["k"] else "")
                + f": {entry['outcome']} ({entry['why'] or f'{seconds}s'})"
            )
            for tail_line in str(entry.get("tail", "")).splitlines()[-6:]:
                lines.append(f"    {tail_line}")
        passed = sum(1 for e in ran if e["outcome"] == "PASS")
        skipped = sum(1 for e in ran if e["outcome"] == "SKIP")
        lines.append(f"pytest: {passed}/{len(ran)} passing, {skipped} skipped")
    if plan.cleanup:
        state = "clean" if plan.cleanup.get("clean") else "**NOT CLEAN**"
        lines.append("")
        lines.append(
            f"cleanup: worktree `{plan.cleanup['worktree']}` {state} "
            f"(registered: {plan.cleanup['registered']}, "
            f"on disk: {plan.cleanup['on_disk']})"
        )
    lines.append("")
    if plan.refused:
        lines.append(
            f"**REFUSED**: the candidate is green, `{plan.release}` did not move"
        )
        if plan.applied:
            lines.append(f"- {plan.applied}, but the run did not finish cleanly")
        lines.append(f"- {plan.refused}")
    elif plan.green():
        if plan.applied:
            target = f"pushed to {plan.pushed}" if plan.pushed else "not pushed"
            lines.append(
                f"**GREEN**: `{plan.release}` moved `{short(plan.release_sha)}` -> "
                f"`{short(plan.tip)}`, {target}"
            )
        elif plan.tip == plan.start:
            lines.append(f"**GREEN**: `{plan.release}` is already at the fold")
        else:
            lines.append(
                f"**GREEN**: would apply `{plan.release}` "
                f"`{short(plan.release_sha)}` -> `{short(plan.tip)}` "
                "(dry run: nothing written)"
            )
        lines.append(
            f"- `branches.yaml` is not written back: the `{gate.BRANCH_TRAILER}` "
            "trailer in the release's history says what is in it"
        )
        lines.append(f"proven by {plan.proven()}")
    else:
        lines.append(
            f"**RED**: `{plan.release}` stays at `{short(plan.release_sha)}`, "
            f"{len(plan.failures())} reason(s):"
        )
        lines.extend(f"- {reason}" for reason in plan.failures())
        if not any(t for step in plan.steps for t in step.tests):
            if not plan.tests_requested:
                lines.append("- pytest did not run: --no-tests was given")
            elif plan.tip == plan.start:
                lines.append("- pytest did not run: the fold produced no tree to test")
            else:
                lines.append(
                    "- no branch in the fold declares a selection: the smoke above "
                    "is all this candidate is proven by"
                )
        if plan.candidate_ref:
            lines.append(
                f"- the candidate is kept for inspection: `{plan.candidate_ref}`"
            )
    return "\n".join(lines) + "\n"


def as_json(plan: Plan, mode: str) -> str:
    """Render the same facts as JSON, for a later reader or a dashboard."""
    return json.dumps(
        {
            "generated_unix": int(time.time()),
            "mode": mode,
            "green": plan.green(),
            "failures": plan.failures(),
            "release": plan.release,
            "release_sha": plan.release_sha,
            "base": plan.base,
            "base_sha": plan.base_sha,
            "fold_base": plan.start,
            "fold_base_reason": plan.start_reason,
            "candidate_ref": plan.candidate_ref,
            "candidate": plan.tip,
            "runner": plan.runner,
            "runner_how": plan.runner_how,
            "steps": [
                {
                    "name": s.name,
                    "ref": s.ref,
                    "order": s.order,
                    "status": s.status,
                    "sha": s.sha,
                    "conflicted": s.conflicted,
                    "files": list(s.files),
                    "error": s.error,
                    "tests": s.tests,
                    # Why this step is red, in the tool's own words: the issue
                    # writer reads this instead of re-deriving a verdict.
                    "failure": s.failing(),
                }
                for s in plan.steps
            ],
            "in_release": [b.name for b in plan.in_release],
            "smoke": plan.smoke,
            "cleanup": plan.cleanup,
            "applied": plan.applied,
            "pushed": plan.pushed,
            "refused": plan.refused,
        },
        indent=2,
        default=str,
    )


# ---------------------------------------------------------------------------
# the decision
# ---------------------------------------------------------------------------


def ident_from_config() -> tuple[str, str]:
    """Return the identity the fold commits carry.

    The release's history is what a maintainer would have written by hand with
    `git merge --squash`, so the fold uses the configured identity; the bot
    identity is only the fallback of a machine with no identity at all.
    """
    name = gate.git("config", "--get", "user.name", check=False).stdout.strip()
    email = gate.git("config", "--get", "user.email", check=False).stdout.strip()
    if not name or not email:
        return gate.BOT_IDENT
    return name, email


def fast_forward(
    release_ref: str, old: str, tip: str, push_remote: str, push: bool
) -> tuple[str, str]:
    """Move the release to the candidate, refusing anything that is not a FF.

    Returns:
        The move as a human sentence, the push outcome, and why the release was
        **not** moved when it was not: a green candidate on a base the release
        has left behind must not rewrite it, and the report has to say so
        rather than print a success line.

    """
    if not is_ancestor(old, tip):
        return (
            "",
            "",
            (
                f"{short(old)} is not an ancestor of {short(tip)}: not a "
                f"fast-forward, so `{release_ref.split('/')[-1]}` must be rebuilt "
                "from its own tip"
            ),
        )
    gate.git("update-ref", "-m", "integrate_release", release_ref, tip, old)
    moved = f"moved {short(old)} -> {short(tip)}"
    if not push:
        return moved, "", ""
    done = gate.git("push", push_remote, f"{release_ref}:{release_ref}", check=False)
    if done.returncode != 0:
        return moved, "", f"the push to {push_remote} failed: {done.stderr.strip()}"
    return moved, f"{push_remote}/{release_ref.split('/')[-1]}", ""


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def resolve_base(
    args: argparse.Namespace, manifest: branch_manifest.Manifest
) -> tuple[str, str]:
    """Resolve the base revision, fetching a missing upstream tag if allowed."""
    base = args.base or manifest.upstream_tag
    if not base:
        raise IntegrationError(
            "no --base given and the manifest declares no upstream_tag"
        )
    if ref_exists(f"refs/tags/{base}^{{commit}}"):
        return base, gate.ensure_tag(base, args.remote, fetch=False)
    if not args.no_fetch:
        return base, gate.ensure_tag(base, args.remote, fetch=True)
    raise IntegrationError(f"{base} is not in this repository and --no-fetch was given")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="branches.yaml", type=Path)
    parser.add_argument(
        "--base", default="", help="upstream tag to fold onto; default: the manifest's"
    )
    parser.add_argument(
        "--release", default="", help="release branch; default: the manifest's"
    )
    parser.add_argument(
        "--merge-base-ref",
        default="",
        metavar="REF",
        help=(
            "lineage each branch's own merge base is read from; default: the "
            "manifest's release. Pass the release a rebuilt branch was based on"
        ),
    )
    parser.add_argument(
        "--branch", default="", help="a feat/* branch to fold as if it were ready"
    )
    parser.add_argument(
        "--apply", action="store_true", help="create the candidate ref and advance"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="check everything, write nothing (default)",
    )
    parser.add_argument("--no-push", action="store_true", help="never push the release")
    parser.add_argument("--push-remote", default="origin")
    parser.add_argument(
        "--remote", default="upstream", help="remote the base tag is fetched from"
    )
    parser.add_argument("--no-fetch", action="store_true")
    parser.add_argument("--tests", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--gpu", action="store_true", help="also run tests that need a ROCm device"
    )
    parser.add_argument("--plugin-root", type=Path, default=None)
    parser.add_argument(
        "--container",
        default="",
        metavar="IMAGE",
        help=(
            "test the candidate inside IMAGE; default: the manifest's "
            "integration_image, if it declares one"
        ),
    )
    parser.add_argument(
        "--no-container",
        action="store_true",
        help="test with --python or --venv, even when the manifest names an image",
    )
    parser.add_argument(
        "--container-engine",
        default="",
        help=(
            "podman or docker; default: the first of "
            f"{list(gate.CONTAINER_ENGINES)} on PATH"
        ),
    )
    parser.add_argument(
        "--python", default="", help="interpreter to test with; overrides --venv"
    )
    parser.add_argument(
        "--venv",
        default="",
        help="venv to create or reuse (default: <git-dir>/integration-venv)",
    )
    parser.add_argument(
        "--model", default="", help="a model architecture the candidate must register"
    )
    parser.add_argument("--no-smoke", action="store_true")
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="skip the cmake/compile check (it reports SKIP when it cannot run)",
    )
    parser.add_argument(
        "--compile-jobs",
        type=int,
        default=4,
        help="parallel translation units for the compile check (default: 4)",
    )
    parser.add_argument(
        "--compile-timeout",
        type=float,
        default=900.0,
        help="seconds the compile check may spend compiling (default: 900)",
    )
    parser.add_argument(
        "--sign", action="store_true", help="sign the fold commits (needs a tty)"
    )
    parser.add_argument(
        "--keep-worktree", action="store_true", help="keep the candidate worktree"
    )
    parser.add_argument("--worktree-root", type=Path, default=None)
    parser.add_argument("--test-timeout", type=int, default=1800)
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="write the full report, the per-step verdict included",
    )
    parser.add_argument("--summary-markdown", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.apply and args.dry_run:
        parser.error("--apply and --dry-run are exclusive")
    if args.container and (args.python or args.no_container):
        parser.error("--container is exclusive with --python and --no-container")
    return args


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    mode = "apply" if args.apply else "dry-run"

    try:
        manifest = branch_manifest.load(args.manifest)
    except branch_manifest.ManifestError as exc:
        print(f"branches.yaml: {exc}", file=sys.stderr)
        return 2

    try:
        release = args.release or manifest.release
        release_ref = f"refs/heads/{release}"
        if not ref_exists(release_ref):
            raise IntegrationError(
                f"{release} is not a local branch here; a candidate can only advance "
                "a branch this checkout owns"
            )
        release_sha = rev(release_ref)
        base, base_sha = resolve_base(args, manifest)
        proposed = proposed_branch(manifest, args.branch) if args.branch else None
        if is_ancestor(base_sha, release_sha):
            start = release_sha
            reason = f"the release tip, which `{base}` is an ancestor of"
        else:
            start = base_sha
            reason = f"the base itself: `{base}` is not an ancestor of the release"
        marked = gate.fold_markers(start)
        entries, warnings, in_release = fold_set(manifest, proposed, marked)
        ident = ident_from_config()
        reference = args.merge_base_ref or manifest.release
        branch_refs = gate.resolve_branch_refs(
            manifest, [branch.name for branch in entries]
        )
        steps, tip = build_candidate(
            entries,
            start,
            ident,
            args.sign,
            manifest.overlay,
            reference,
            manifest=manifest,
            branch_refs=branch_refs,
            tag=base_sha,
        )
    except (IntegrationError, gate.GateError, subprocess.CalledProcessError) as exc:
        print(f"integrate: {exc}", file=sys.stderr)
        return 2

    stamp = time.strftime("%Y-%m-%dT%H%MZ", time.gmtime())
    slug = REF_SAFE.sub("-", release.split("/", 1)[-1])
    candidate_ref = f"refs/heads/integration/{slug}-{stamp}"
    plan = Plan(
        release=release,
        release_sha=release_sha,
        base=base,
        base_sha=base_sha,
        start=start,
        start_reason=reason,
        in_release=in_release,
        reference=args.merge_base_ref or manifest.release,
        candidate_ref="",
        tip=tip,
        steps=steps,
        warnings=warnings,
        tests_requested=args.tests,
    )
    wrote = False

    try:
        if (
            args.tests
            and tip != start
            and not any(s.conflicted or s.error for s in steps)
        ):
            runner, plan.runner_how = integration_runner(args, manifest)
            plan.runner = runner.describe()
            root = (
                absolute_path(args.worktree_root)
                if args.worktree_root
                else absolute_path(
                    os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
                )
                / "vllm-integration"
            )
            try:
                path = add_candidate_worktree(root, f"{slug}-{stamp}", tip)
                plan.cleanup = {"worktree": str(path)}
                if not args.no_smoke:
                    plan.smoke = smoke_entries(
                        runner,
                        path,
                        plan.base_sha,
                        args.model or None,
                        args.compile_jobs,
                        args.compile_timeout,
                        args.no_compile,
                    )
                run_candidate_tests(steps, entries, path, runner, args)
                if not args.keep_worktree:
                    remove_candidate_worktree(path)
                plan.cleanup = cleanup_report(path, args.keep_worktree)
            finally:
                runner.close()

        if args.apply and tip != start:
            wrote = True
            gate.git("update-ref", "-m", "integrate_release", candidate_ref, tip)
            plan.candidate_ref = candidate_ref.removeprefix("refs/heads/")
            if plan.green():
                moved, pushed, refused = fast_forward(
                    release_ref, release_sha, tip, args.push_remote, not args.no_push
                )
                plan.applied = moved
                plan.pushed = pushed
                plan.refused = refused
    except (IntegrationError, gate.GateError, subprocess.CalledProcessError) as exc:
        print(f"integrate: {exc}", file=sys.stderr)
        text = render(plan, mode)
        print(text)
        # The report is written even when the run died: the step that reports
        # the failure reads this file, and a step that produced no file is a
        # failure nobody can describe.
        if args.json:
            args.json.write_text(as_json(plan, mode) + "\n", encoding="utf-8")
        return 1 if wrote else 2

    text = render(plan, mode)
    print(text, end="")
    if args.summary_markdown:
        args.summary_markdown.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(as_json(plan, mode) + "\n", encoding="utf-8")
    return 0 if plan.green() else 1


if __name__ == "__main__":
    sys.exit(main())
