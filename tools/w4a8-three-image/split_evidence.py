#!/usr/bin/env python3
"""Split the benchmark evidence: the auditable summary stays in the repo, the
bulky raw per-pass artifacts go to a persistent directory outside it.

In the repo (committed): session.log, serve-*.log, clocks-*.txt, gpu-sample.txt,
summary-*.json, probe/*.json, and the prefill per-request records (three
requests per pass, the source of §5.1).
Outside the repo (~/.local/share/vllm-c8-evidence/bench3): the per-pass aiperf
artifact trees -- 6.5 MB of per-chunk ITL arrays per c=64 pass, which git should
not carry. An INDEX.md in the repo says where each one lives.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path.home() / "Programing/Pro/vllm-meta/vllm-c8-harvest/research/w4a8-c8-harvest/evidence-bench3"
STORE = Path.home() / ".local/share/vllm-c8-evidence/bench3"

KEEP_FILES = ("session.log", "gpu-sample.txt")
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
            keep = (
                name in KEEP_FILES
                or name.startswith(KEEP_PREFIX)
                or name == "table.json"
            )
            if child.is_dir():
                if name == "probe":
                    keep = True
                elif "prefill" in name:
                    # keep only the small per-request record of a prefill pass
                    dest = STORE / sess.name / name
                    if dest.exists():
                        shutil.rmtree(dest)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(child, dest)
                    for f in child.iterdir():
                        if f.name != "profile_export.jsonl":
                            if f.is_file():
                                f.unlink()
                            else:
                                shutil.rmtree(f)
                    index.append(f"* `{sess.name}/{name}/` -> `{dest}` (only "
                                 f"`profile_export.jsonl` kept in the repo)")
                    kept += 1
                    continue
                else:
                    keep = False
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
