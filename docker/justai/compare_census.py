#!/usr/bin/env python3
"""Diff two `verify_image.py census` reports, and say what the difference means.

Two images built from the same release tree differ in exactly one way: the
commit the release is at became a new one when the image recipe landed in it, so
`vllm.__version__` (and the wheel's own distribution version) carries the new
sha. Every other fact -- the twenty python surfaces, the installed distributions,
the `nixl` stub and its re-export identity, the patched runtime's sha256 and
build id, ffmpeg/numactl -- is a fact about the TREE, and adding files under
`docker/` cannot move one of them.

So this script has an allowlist of keys whose difference is expected, and
anything outside it is a real difference: exit 1 and name it. That is the point
-- "same except the version" is a claim, and this is the check that can fail.

  compare_census.py <reference.json> <candidate.json> [--allow <key>,...]
"""

from __future__ import annotations

import json
import sys

# Keys that are a function of the release COMMIT and not of the tree's content:
# the engine's version string, the wheel's own distribution version, the same
# string again in the pinned-package block, and `vllm-rs --version` (the Rust
# frontend is built with VLLM_RS_BUILD_VERSION, i.e. the release sha). Each of
# them renders the sha and nothing else, so each moves when the commit moves.
VERSION_KEYS = {
    "vllm_version",
    "vllm_dist_version",
    "dist_versions.vllm",
    "rust_frontend",
}


def flatten(prefix: str, value, out: dict) -> dict:
    if isinstance(value, dict):
        for key, sub in value.items():
            flatten(f"{prefix}.{key}" if prefix else key, sub, out)
    elif isinstance(value, list):
        out[prefix] = json.dumps(value, sort_keys=True)
    else:
        out[prefix] = value
    return out


def main(argv: list[str]) -> int:
    allowed = set(VERSION_KEYS)
    if "--allow" in argv:
        i = argv.index("--allow")
        allowed |= {k.strip() for k in argv[i + 1].split(",") if k.strip()}
        del argv[i : i + 2]
    if len(argv) != 3:
        print(__doc__)
        return 2
    ref_path, cand_path = argv[1], argv[2]
    ref = flatten("", json.load(open(ref_path)), {})
    cand = flatten("", json.load(open(cand_path)), {})

    only_ref = sorted(set(ref) - set(cand))
    only_cand = sorted(set(cand) - set(ref))
    diffs = {k: (ref[k], cand[k]) for k in sorted(set(ref) & set(cand)) if ref[k] != cand[k]}

    print(f"reference: {ref_path}")
    print(f"candidate: {cand_path}")
    for key in only_ref:
        print(f"ONLY-IN-REFERENCE {key} = {ref[key]}")
    for key in only_cand:
        print(f"ONLY-IN-CANDIDATE {key} = {cand[key]}")
    for key, (before, after) in diffs.items():
        verdict = "EXPECTED" if key in allowed else "UNEXPECTED"
        print(f"{verdict} {key}: {before} -> {after}")

    unexpected = [
        k for k in diffs if k not in allowed
    ] + only_ref + only_cand
    print(
        f"\n{len(diffs)} differences, {len(diffs) - len([k for k in diffs if k not in allowed])}"
        f" of them expected (the release commit moved: {', '.join(sorted(VERSION_KEYS))})"
    )
    if unexpected:
        print("FAIL: the candidate is not the reference plus a new release commit")
        return 1
    print("PASS: same tree, same python surfaces, same stub, same runtime -- only the commit moved")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
