# Evidence index — kv-offload

Everything a number in `REPORT.md` can be traced to.

**The bulky artifacts are not in git** (23 MB + 60 MB of aiperf exports and RSS
series). They live on disk, outside the worktree so that a `git worktree remove`
cannot take them with it:

```
~/.local/share/vllm-kvoff-evidence/kvoff-ab-1/
~/.local/share/vllm-kvoff-evidence/kvoff-ab-3/
```

`fetch.sh <session>` regenerates a copy into `tools/kv-offload/evidence/<session>/`
whenever it is needed. What IS committed here is this index and the rendered
session scripts (`script-*.sh`, `render-*.yaml`), which are small and are the
thing a reviewer reads.

## Sessions (Kueue `gpu-test`, DRA-pinned `numaNode == 1`, TP=2 MI210 gfx90a)

| session | what it is | evidence |
|---|---|---|
| `kvoff-smoke-1` | mechanism smoke: the treatment arm alone, one small cell + a reuse battery. Proves the engine accepts the flag, the tier allocates, and the cap arithmetic. | **not archived** (its numbers are quoted from the session log; 6m46s, rc=0) |
| `kvoff-ab-1` | the A/B, first attempt. The control arm completed (c8 ×2, c64 ×2); the long cell was sized at 400 requests × 512 tokens of decode, which is 44 min a pass on this model, so it was stopped rather than run past the session deadline. Its control numbers are a second, independent sample of the same cells. | `~/.local/share/vllm-kvoff-evidence/kvoff-ab-1/` |
| `kvoff-ab-2` | A/B with a cheaper long cell. Superseded before it was admitted by `kvoff-ab-3` (which adds the `churn` cell). | — |
| `kvoff-ab-3` | **the measurement**: `ctl` (production flags) vs `off` (+`--kv-offloading-size 8`), cells c8 ×2, c64 ×2, churn ×2 (8 k prompts, no shared prefix — the pure-store cost), long ×2 (8 k prompts, 4 k shared prefix — the reuse case), plus the coherence batteries. | `~/.local/share/vllm-kvoff-evidence/kvoff-ab-3/` |
| `kvoff-load-2` | mechanism demonstration: the same host tier against a **6 GiB GPU pool**, so a long shared-prefix load must evict and fetch blocks back. **Never admitted** (queue yielded); the spec is committed at `../specs/kvoff-load-2.toml` and it has not run. | — |

## Per-session files worth opening

* `session.log` — the whole run, in order (every cell's aiperf extraction, every
  RSS snapshot, the cap check).
* `serve-<arm>.log` — the engine's own log: the resolved args, `Creating v1
  connector with name: OffloadingConnector`, `kv cache group sizes`, `GPU KV
  cache size`, `Extended KV cache to N blocks`.
* `kvmetrics-<arm>-<cell>.txt` — the `/metrics` scrape after each cell. Holds
  `vllm:kv_offload_config_info` (the engine's own cap arithmetic),
  `kv_offload_total_bytes_total` per direction, `prefix_cache_hits_total`,
  `kv_offload_cpu_cache_resident_perc`.
* `rss.tsv` — every RSS sample, one row per process per instant
  (`tag, ts, pid, title, rss_kb, cgroup_current, cgroup_anon`). `rss.py peaks`
  reduces it.
* `<arm>-<cell>/f1-<arm>-<cell>.json` — the whole `profile_export_aiperf.json`
  the cell's numbers are read from.
* `coherence-<arm>-{a,b}.json` — the two n=1 batteries per arm, which is also
  the determinism measurement: the same prompt at `temperature 0, seed 42`
  returned *different* completions in the two control passes, so exact-text
  equality is not an oracle on this engine.

## Tools (in `../`, committed with the report)

* `make_session.py` — renders the session TOML (`--mode ab|smoke|load`), which is
  then submitted through the repo's own `gpu-test-session.sh`.
* `payload/extract.py`, `payload/rss.py`, `payload/coherence.py`,
  `payload/kvmetrics.py` — the in-pod instruments.
* `summarize.py <evidence-dir>` — the A/B table with each arm's pass-to-pass
  spread.
* `metrics_table.py <evidence-dir>` — per-cell transfer/prefix counters.
* `fetch.sh <session>` — copies a session's results off the node.
