#!/usr/bin/env python3
"""Host-resident memory of the serving engine, per process and in total.

The mission's cap is on DRAM, so the instrument must read the DRAM the engine
actually holds: VmRSS of every vLLM process (api server, EngineCore, the TP
workers) plus the container cgroup's own accounting. Reading one process would
miss the worker tensors; reading only the cgroup would mix in page cache.

Usage:
  rss.py snapshot <tag>     one line: tag, per-pid rss, total, cgroup
  rss.py watch <tag> <secs> sample every 0.5 s and record the series
  rss.py peaks             max total RSS per tag, from the recorded series

Rows are TSV: tag, iso-ts, pid, proc-title, rss_kb, cgroup_current_kb,
cgroup_anon_kb.
"""

from __future__ import annotations

import os
import sys
import time

SELF = os.getpid()


def is_engine_process(pid: str) -> str | None:
    """The vLLM process's title, if this pid is one of them.

    Matched on /proc/<pid>/cmdline or /proc/<pid>/comm, never on this script's
    own argv (the session script's argv holds the whole run body, so a loose
    pattern would count the shell).
    """
    if pid == str(SELF):
        return None
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            cmd = fh.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return None
    if "rss.py" in cmd or "aiperf" in cmd:
        return None
    if "VLLM::" in cmd:
        # fork_* sets the title; keep only the title
        for tok in cmd.split():
            if tok.startswith("VLLM::"):
                return tok
        return "VLLM::?"
    if "vllm serve" in cmd or cmd.startswith("vllm "):
        return "vllm-serve"
    if "/usr/local/bin/vllm" in cmd:
        return "vllm"
    return None


def rss_kb(pid: str) -> int:
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def cgroup() -> tuple[int, int]:
    """(memory.current, anon) from the container's cgroup, in KiB."""
    cur = anon = 0
    try:
        with open("/sys/fs/cgroup/memory.current") as fh:
            cur = int(fh.read().strip()) // 1024
    except OSError:
        pass
    try:
        with open("/sys/fs/cgroup/memory.stat") as fh:
            for line in fh:
                if line.startswith("anon "):
                    anon = int(line.split()[1]) // 1024
    except OSError:
        pass
    return cur, anon


def row(tag: str) -> list[tuple]:
    cur, anon = cgroup()
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out = []
    for pid in sorted(os.listdir("/proc")):
        if not pid.isdigit():
            continue
        title = is_engine_process(pid)
        if title is None:
            continue
        out.append((tag, ts, pid, title, rss_kb(pid), cur, anon))
    return out


def snapshot(tag: str, path: str) -> int:
    rows = row(tag)
    with open(path, "a") as fh:
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
    total = sum(r[4] for r in rows)
    cur, anon = cgroup()
    print(
        f"RSS {tag}: total={total / 1048576:.2f} GiB over {len(rows)} procs "
        f"(cgroup_current={cur / 1048576:.2f} GiB anon={anon / 1048576:.2f} GiB)"
    )
    for r in rows:
        print(f"    {r[3]:<14} pid={r[2]:<7} {r[4] / 1048576:.2f} GiB")
    return 0


def watch(tag: str, secs: float, path: str) -> int:
    end = time.monotonic() + secs
    peak = 0
    peak_cg = 0
    while time.monotonic() < end:
        rows = row(tag)
        if rows:
            tot = sum(r[4] for r in rows)
            peak = max(peak, tot)
            peak_cg = max(peak_cg, rows[0][5])
            with open(path, "a") as fh:
                for r in rows:
                    fh.write("\t".join(str(x) for x in r) + "\n")
        time.sleep(0.5)
    print(
        f"RSS_PEAK {tag}: rss_total={peak / 1048576:.2f} GiB "
        f"cgroup_current={peak_cg / 1048576:.2f} GiB"
    )
    return 0


def peaks(path: str) -> int:
    """Max total RSS per tag, from the sampled TSV.

    Several samples can share a one-second timestamp, so the rows are keyed by
    (tag, instant, pid) and the max is kept: summing raw rows would count the
    same process two or three times and report three times the memory (measured:
    a 81 GiB engine read as 243 GiB). The sum is taken over PIDS at one instant.
    """
    from collections import defaultdict

    per_pid: dict[tuple[str, str, str], int] = {}
    cg: dict[tuple[str, str], int] = {}
    try:
        with open(path) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) < 7:
                    continue
                key = (f[0], f[1], f[2])
                per_pid[key] = max(per_pid.get(key, 0), int(f[4]))
                cg[(f[0], f[1])] = max(cg.get((f[0], f[1]), 0), int(f[5]))
    except OSError:
        print(f"no RSS series at {path}")
        return 1
    tags: dict[tuple[str, str], int] = defaultdict(int)
    for (tag, ts, _pid), v in per_pid.items():
        tags[(tag, ts)] += v
    best: dict[str, int] = {}
    for (tag, _ts), v in tags.items():
        best[tag] = max(best.get(tag, 0), v)
    best_cg: dict[str, int] = {}
    for (tag, _ts), v in cg.items():
        best_cg[tag] = max(best_cg.get(tag, 0), v)
    for tag in sorted(best):
        print(
            f"RSS_MAX {tag}: rss_total={best[tag] / 1048576:.2f} GiB "
            f"cgroup_current={best_cg.get(tag, 0) / 1048576:.2f} GiB"
        )
    return 0


def main() -> int:
    mode = sys.argv[1]
    path = "/results/rss.tsv"
    if mode == "snapshot":
        return snapshot(sys.argv[2], path)
    if mode == "watch":
        return watch(sys.argv[2], float(sys.argv[3]), path)
    if mode == "peaks":
        return peaks(path)
    print(f"unknown mode {mode}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

