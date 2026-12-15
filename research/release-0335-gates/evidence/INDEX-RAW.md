# Where the bulky evidence lives

The report quotes numbers; the artifacts behind them that git should not carry
(per-pass `aiperf` trees, rocprofv3 kernel traces) are listed here with the exact
path they were kept at. **Nothing was discarded** — only kept where a repository
should not put 100 MB of CSVs.

| what | where | why not in git |
|---|---|---|
| the ten aiperf passes of §3.4 (`profile_export.jsonl`, `inputs.json`, per-chunk ITL arrays) | `~/.local/share/vllm-c8-evidence/release-0335-bench3/release-<form>-p<pass>/` | 24 MB; the summaries and the aiperf/serve logs are in git beside this file |
| §3.5's two kernel-trace CSVs (one per rank, 71 MB) | `~/.local/share/vllm-c8-evidence/release-0335-probe2/` | the census output it produces is `evidence/probe2/census-probe.txt`; `tools/w4a8-release-0335/payload/census_expected.py <that dir> probe` reproduces the table |
| the n = 8 and n = 16 census traces of §3.2 and §3.5 | `evidence/census/trace-census-n8/` and `evidence/census2/trace-census-n8/` — **left where they were**, untracked | they are the cancelled worker's artifacts, not this session's to move; the numbers read from them are in `census2/census-expected-census-n{8,16}.txt` |

The node keeps its own copies under `/srv/gpu-test-sessions/gpu-test-gpu-test-release0335-*/`,
including the sessions whose jobs were deleted after their results were fetched.
