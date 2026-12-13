#!/usr/bin/env python3
"""Split this campaign's evidence: the auditable numbers stay in the repo, the
bulky per-pass aiperf trees go to a persistent directory outside it.

In the repo (committed): session.log, serve-*.log, clocks-*.txt, gpu-sample.txt,
summary-*.json, probe/, the rust dry-run/preflight verdict, and — for a prefill
pass, where the per-request TTFT is the whole point — its
`profile_export.jsonl`.

Outside the repo (~/.local/share/vllm-c8-evidence/pf-small): the per-pass input
tables and 256-token per-chunk arrays, which git should not carry. INDEX-RAW.md
in the repo maps every moved artifact to its path, so nothing is discarded.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(
    "research/w4a8-c8-harvest/evidence-pf-small"
).resolve()
STORE = Path.home() / ".local/share/vllm-c8-evidence/pf-small"

KEEP_FILES = ("session.log", "gpu-sample.txt", "rust-dryrun.json", "rust-preflight.err")
KEEP_PREFIX = ("serve-", "clocks-", "summary-")


def main() -> int:
    STORE.mkdir(parents=True, exist_ok=True)
    index = ["# Where the raw per-pass artifacts live", ""]
    moved = kept = 0
    for sess in sorted(ROOT.iterdir()):
        if not sess.is_dir():
            continue
        for child in sorted(sess.iterdir()):
            name = child.name
            keep = name in KEEP_FILES or name.startswith(KEEP_PREFIX) or name == "probe"
            if child.is_dir() and not keep:
                if "prefill" in name:
                    # prefill: three requests per pass, so the whole export is a
                    # few hundred KB and the per-request records ARE the evidence.
                    # The pass tree stays in the repo whole — an earlier revision
                    # moved everything but the .jsonl and deleted the summary the
                    # analyzer reads.
                    kept += 1
                    continue
                if "small-" in name:
                    # small requests: keep the exported summary, drop the inputs and
                    # the per-chunk arrays.
                    for f in list(child.iterdir()):
                        if f.name == "profile_export_aiperf.json" or f.is_dir():
                            continue
                        if f.is_file() and f.name != "profile_export_console.txt":
                            dest = STORE / sess.name / name / f.name
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(f), str(dest))
                            index.append(f"* `{sess.name}/{name}/{f.name}` -> `{dest}`")
                            moved += 1
                    for f in list(child.iterdir()):
                        if f.is_dir():
                            dest = STORE / sess.name / name / f.name
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            if dest.exists():
                                shutil.rmtree(dest)
                            shutil.move(str(f), str(dest))
                            index.append(f"* `{sess.name}/{name}/{f.name}/` -> `{dest}`")
                            moved += 1
                    kept += 1
                    continue
            if keep:
                kept += 1
                continue
            dest = STORE / sess.name / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                dest.unlink() if dest.is_file() else shutil.rmtree(dest)
            shutil.move(str(child), str(dest))
            index.append(f"* `{sess.name}/{name}` -> `{dest}`")
            moved += 1
    (ROOT / "INDEX-RAW.md").write_text("\n".join(index) + "\n")
    total = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
    print(f"kept {kept} entries in the repo, moved {moved} to {STORE}")
    print(f"repo evidence size now {total / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
