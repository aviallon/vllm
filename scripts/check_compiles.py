#!/usr/bin/env python3
"""Prove a candidate configures, and compiles the units the range touches.

The integration image was CPU-only and carried no compiler, so the gate could
only infer what `cmake` would say: `scripts/check_conditionals.py` balances
`if()/endif()` and `#if/#endif`, and every defect that balance cannot see -- a
lost brace, a symbol renamed on one side of a registration, a signature that no
longer matches -- reached the build. This runs the real thing, in the image the
release itself is built in:

1. copy the tree out of the read-only mount. `cmake` generates sources back into
   `csrc/` (the ROCm paged-attention units), so the source tree has to be
   writable; the candidate worktree is not, and is not touched.
2. configure it the way `setup.py` does for a ROCm target:
   `RelWithDebInfo`, `VLLM_TARGET_DEVICE=rocm`, `gfx90a`, and the tree's own
   triton kernels source (baked into the image, because the run has no network).
3. build the object files of the translation units the range touches, with the
   compiler command `cmake` generated for each of them.

Step 2 is what refuses a missing `endif()`; step 3 is what refuses a `#endif`
lost from `csrc/rocm/torch_bindings.cpp`, which clang reports as `expected '}'
at end of input` at the end of the file and nothing at the site. A file that is
not a translation unit of this tree -- a `.hip` kernel `#include`d by another
unit, a CUDA-only source, a header -- is left out by not appearing in
`compile_commands.json`: the question is "does this tree build", never "did I
pick the same file list as a link".

Usage: check_compiles.py --source DIR --work DIR [--touched PATH ...]
                         [--jobs N] [--timeout SECONDS] [--keep]

`--touched` holds paths the range changes, relative to `--source`. `.cu` and
`.hip` name the same unit: the hipify step renames one to the other in the build
directory. With no `--touched`, only the configure step runs and the report says
nothing was compiled.

`--work` must be writable, outside `--source`, and is where the staged copy and
the build tree land; both are removed unless `--keep` is given.

Exit status: 0 configured and every touched unit compiled, 1 `cmake` or the
compiler refused, 2 unusable invocation, 3 nothing could be judged -- this
environment has no `cmake`/`ninja`/`hipcc`, or a torch that is not a ROCm build,
which is what a bare venv looks like and is reported rather than passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

#: The arch the fork's images are built for; the only hardware it targets.
ROCM_ARCH = "gfx90a"
#: Directories the staged copy does not need, and the ones that would dominate it.
STAGE_SKIP = shutil.ignore_patterns(".git", "build", ".deps", "*.egg-info")
#: How much of a refusal is quoted; the whole output goes to stderr.
TAIL = 30


def last_error(text: str, lines: int = TAIL) -> list[str]:
    """Return the tail of an output worth quoting in a report."""
    return [line for line in text.splitlines() if line.strip()][-lines:]


def environment() -> tuple[str, str]:
    """Return the ROCm python's `ROCM_HOME` and why this host cannot judge.

    The ROCm build needs a compiler that speaks HIP and a torch built against
    it; a bare venv has neither, and a CPU torch makes the "arch" question
    meaningless. Both are named rather than skipped silently.
    """
    for tool in ("cmake", "ninja", "hipcc"):
        if shutil.which(tool) is None:
            return "", f"no `{tool}` on PATH: this check runs in the ROCm image"
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from torch.utils.cpp_extension import ROCM_HOME; print(ROCM_HOME or '')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    rocm_home = done.stdout.strip()
    if done.returncode != 0 or not rocm_home:
        why = last_error(done.stderr, 1)
        return "", (
            "this interpreter's torch is not a ROCm build"
            + (f" ({why[0]})" if why else "")
            + " -- no HIP target to configure against"
        )
    return rocm_home, ""


def stage(source: Path, work: Path) -> Path:
    """Copy the tree somewhere writable, where `cmake` may generate into `csrc`."""
    tree = work / "tree"
    if tree.exists():
        shutil.rmtree(tree)
    shutil.copytree(source, tree, symlinks=True, ignore=STAGE_SKIP)
    return tree


def configure_argv(tree: Path, build: Path, work: Path, rocm_home: str) -> list[str]:
    """Return the configure command, mirroring `setup.py`'s ROCm arguments."""
    return [
        str(shutil.which("cmake")),
        "-S",
        str(tree),
        "-B",
        str(build),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
        "-DVLLM_TARGET_DEVICE=rocm",
        f"-DVLLM_PYTHON_EXECUTABLE={sys.executable}",
        f"-DVLLM_PYTHON_PATH={':'.join(sys.path)}",
        f"-DROCM_PATH={rocm_home}",
        f"-DFETCHCONTENT_BASE_DIR={work / 'deps'}",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    ]


def build_env(tree: Path, work: Path) -> dict[str, str]:
    """Return the environment configure and the build run with.

    `PYTHONPATH` points at the staged copy so the scripts cmake runs while
    configuring import this tree and not an installed vllm; `HOME` points into
    the work directory because the run's root filesystem is read-only.
    """
    env = dict(os.environ)
    env["VLLM_TARGET_DEVICE"] = "rocm"
    env["PYTORCH_ROCM_ARCH"] = ROCM_ARCH
    env["PYTHONPATH"] = str(tree)
    env["HOME"] = str(work)
    return env


def unit_name(relative: str) -> str:
    """Return the name a source has once hipify has rewritten it.

    The hipify step compiles `csrc/x.cu` as `csrc/x.hip` in the build tree, so
    the two spellings name the same translation unit and compare equal.
    """
    return re.sub(r"\.(?:cu|hip)$", ".hip", relative)


def relative(path: str, roots: list[Path]) -> str:
    """Return `path` relative to the first tree root that contains it."""
    for root in roots:
        prefixed = str(root) + os.sep
        if path.startswith(prefixed):
            return path[len(prefixed) :]
    return path


def translation_units(build: Path, tree: Path, touched: list[str]) -> list[str]:
    """Return the object files of the touched translation units, as ninja targets.

    `output` is the object path cmake generated, so it is both the ninja target
    and the evidence that this tree compiles that source at all. A source is
    named relative to the tree when hipify left it in place and relative to the
    build directory when it rewrote it there, so both roots are stripped.
    """
    commands = build / "compile_commands.json"
    if not commands.exists():
        return []
    entries = json.loads(commands.read_text(encoding="utf-8"))
    wanted = {unit_name(path) for path in touched}
    picked: list[str] = []
    for entry in entries:
        source = relative(entry["file"], [tree, build])
        if unit_name(source) in wanted:
            picked.append(entry["output"])
    return picked


def run(
    argv: list[str], cwd: Path, env: dict[str, str], budget: float
) -> tuple[int, str, float]:
    """Run a build step under a budget, returning its status, output and time."""
    started = time.monotonic()
    try:
        done = subprocess.run(
            argv,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=budget,
            check=False,
        )
    except subprocess.TimeoutExpired as expired:
        output = (expired.stdout or "") + (expired.stderr or "")
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        return 124, output + f"\ntimed out after {budget:.0f}s", time.monotonic() - started
    return (
        done.returncode,
        done.stdout + done.stderr,
        time.monotonic() - started,
    )


def compile_units(
    build: Path, objects: list[str], jobs: int, budget: float, env: dict[str, str]
) -> tuple[int, str, float]:
    """Build the given object files, keeping going past the first refusal."""
    argv = [
        str(shutil.which("ninja")),
        "-C",
        str(build),
        "-j",
        str(jobs),
        "-k",
        "0",
        *objects,
    ]
    return run(argv, build, env, budget)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, type=Path, help="the tree to build")
    parser.add_argument("--work", required=True, type=Path, help="writable scratch")
    parser.add_argument("--touched", nargs="*", default=[], metavar="PATH")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--configure-timeout", type=float, default=300.0)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)

    source = args.source.resolve()
    work = args.work.resolve()
    if not source.is_dir() or not (source / "csrc").is_dir():
        print(f"COMPILES: SKIP {source} is not a vllm tree", file=sys.stderr)
        return 2
    if work == source or source in work.parents:
        print(f"COMPILES: SKIP {work} is inside the tree under test", file=sys.stderr)
        return 2

    rocm_home, why = environment()
    if why:
        print(f"COMPILES: SKIP {why}")
        return 3

    work.mkdir(parents=True, exist_ok=True)
    tree = stage(source, work)
    build = work / "build"
    env = build_env(tree, work)
    try:
        code, output, seconds = run(
            configure_argv(tree, build, work, rocm_home),
            work,
            env,
            args.configure_timeout,
        )
        if code != 0:
            print("\n".join(last_error(output)))
            print(
                "COMPILES: FAILED cmake refused the tree "
                f"({seconds:.1f}s; the defect is in a build file or a generated source)"
            )
            return 1
        configure_seconds = seconds

        objects = translation_units(build, tree, args.touched)
        if not objects:
            print(
                f"COMPILES: configured in {configure_seconds:.1f}s, but none of the "
                f"{len(args.touched)} touched paths is a translation unit of this "
                "tree -- nothing was compiled"
            )
            return 0
        code, output, seconds = compile_units(build, objects, args.jobs, args.timeout, env)
        if code != 0:
            print("\n".join(last_error(output)))
            refused = f"timed out after {args.timeout:.0f}s" if code == 124 else "refused"
            print(
                f"COMPILES: FAILED the compiler {refused} "
                f"{len(objects)} translation unit(s) the range touches "
                f"({seconds:.1f}s; configure took {configure_seconds:.1f}s)"
            )
            return 1
        print(
            f"COMPILES: configured in {configure_seconds:.1f}s, compiled "
            f"{len(objects)} translation unit(s) in {seconds:.1f}s (jobs {args.jobs}, "
            f"{ROCM_ARCH})"
        )
        return 0
    finally:
        if not args.keep:
            shutil.rmtree(work / "tree", ignore_errors=True)
            shutil.rmtree(build, ignore_errors=True)
            shutil.rmtree(work / "deps", ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
