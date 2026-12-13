# Item 2 evidence index

What each artifact backs, in the order a reader needs them.

Three things stay on disk in this worktree and are **not** in git, by design
(`.gitignore` drops `*.log`, and the traces/artifacts are hundreds of megabytes):
the `.log` files named below, the raw `*_kernel_trace.csv` (2.9 GB), and the
per-request aiperf dirs. Everything cited in [`REPORT-ITEM2.md`](REPORT-ITEM2.md)
is either reproduced by the committed JSON/TXT here, or recensused from the CSVs
with `tools/census.py`, or is a bare log line quoted verbatim in the report.

| path | what it is | backs |
|---|---|---|
| `evidence-hcar-num-3/hc-ar-numerics.log` (on disk) | the numerics gate, first (row-per-program) form | §3 |
| `evidence-item2-quick-2/hc-ar-numerics.log` (on disk) | the numerics gate, **final (row,stream) form**, 48/48 bit-identical + mutation | §3 |
| `evidence-item2-ab-1/{f1-*.json}` + its `.log`s (on disk) | both arms, c=8 ×2 and c=1 ×2, `justai145` (first form) | §4 table |
| `evidence-item2-ab-1/probe/{stats-ctl,stats-fus}.json` | the degeneracy battery, both arms (n=1,4,8,16 ×2) | §0, §4 |
| `evidence-item2-ab-1/probe/{sweep-ctl,sweep-fus}.json` | the logprob sweeps — kept (on disk, they are thousands of lines of stream) as the evidence that **the sweep cannot discriminate arms on this stack**, see §6.2 | §6.2 |
| `evidence-item2-ab-1/census-pc0.txt` | control traced serve, medians per kernel | §5 |
| `evidence-item2-quick-2/{f1-*.json}` + its `.log`s (on disk) | the **final form** at c=1, both arms, 2 passes each | §4 table |
| `evidence-item2-quick-2/serve-{ctl,fus}.log` (on disk) | the branch proof: `ACTIVE` at graph capture in the fused arm, absent in the control, fallback at rows=4096 | §0, §2 |
| `tools/w4a8-c8-harvest/evidence-hcar-*/` | overlay build: provenance, build log, identity gates, registry digest **and the manifest digest pulled back by reference** | §8 |
| `research/w4a8-c8-harvest/evidence-prod-{census-1,census-3}/` | the two-way census on the deployed digest (control and prod's settings) | [`PROD-JUSTAI143.md`](PROD-JUSTAI143.md) §6 |
| `research/w4a8-c8-harvest/evidence-prod-justai143/` (JSON/TXT in git, logs on disk) | prod coherence battery, the whole startup log, long-generation probe | [`PROD-JUSTAI143.md`](PROD-JUSTAI143.md) §2-§5 |

## Recensus a trace yourself

```sh
python3 tools/w4a8-c8-harvest/tools/census.py <trace-dir> [SUBSTR ...]
```

It prints **median / mean / p99** per kernel; use the median. The AR's duration
includes the time it waited for its peer, so its mean is 5-10x its median and its
maximum is hundreds of milliseconds.
