# Where every number in REPORT.md comes from

Committed here (small, re-derivable):

| file | what it is |
|---|---|
| `grid-2.json` | `analyze_mtp.py` output for the four-arm grid (`K=0,1,2,3` × c=1,2,4,8,16, temperature 1.0 and 0) — per form: ITL p50/p99, tok/s/user, aggregated tok/s, TTFT, and the spec-decode counter deltas |
| `dyn-1.json` | the same for the conditioning session (control, static `K=3`, two dynamic schedules) |
| `cond-1.json`, `cond-2.json` | the two back-to-back conditioning A/Bs at c=8/c=16 (three passes per arm) |

Not committed (too large for git, kept on disk and on the node):

* `research/mtp/evidence-{grid-2,dyn-1,cond-1,cond-2}/` — the pods' full `/results`
  trees: every `profile_export_aiperf.json`, the `/metrics` snapshots taken before
  and after each form, and the serve logs. ~57 MB, on this workstation.
* `/srv/gpu-test-sessions/gpu-test-mtp-{grid-2,dyn-1,cond-1,cond-2,prof-1}/` on
  `aragorn` — the authoritative copies (the pods' `hostPath` results dirs), plus
  the 12 GB of `rocprofv3` kernel traces from `mtp-prof-1`.

Reproduce a table: `python3 tools/w4a8-mtp/analyze_mtp.py <session-evidence-dir>`
prints the per-form table and the acceptance deltas; every session is one TOML in
`tools/w4a8-mtp/gpu-test/specs/`, submitted with
`./tools/w4a8-mtp/gpu-test/gpu-test-session.sh submit <spec>`.
