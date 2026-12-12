# Evidence index — the small-M decode degeneracy

Everything bulky lives outside the repo; this file says what each artifact backs.

| what | where | backs |
|---|---|---|
| exported probe JSON, all 6 arms of the first matrix | `~/.local/share/w4a8-degen-evidence/diag-4/` | `REPORT.md` §4.2, §4.6 |
| the sanctioned shot on another agent's deployment (5 requests in flight) | `~/.local/share/w4a8-degen-evidence/oneshot-sub405/probe5-n5-18765.json` + the script beside it | `REPORT.md` §4.1 |
| exported probe JSON, the three switch arms (`fnq0`, `skinny0`, `unitout0`) | `~/.local/share/w4a8-degen-evidence/sw-1/stats-*.json` | `REPORT-TP2-PATHN.md` §6 |
| exported probe JSON, the served TP=1 engine (`stats-tp1.json`) | `~/.local/share/w4a8-degen-evidence/tp1-3/` | `REPORT-TP2-PATHN.md` §1 |
| exported probe JSON, the band in n (5,6,7,8,16 + the text battery at n=8) | `~/.local/share/w4a8-degen-evidence/band-1/` | `REPORT-TP2-PATHN.md` §3, §7 |
| the routed dense GEMM in isolation (`gemmcheck*.py`, both pods) | node trees below, `probe/` and `probe2/` | `REPORT-TP2-PATHN.md` §5 |
| node-side session trees (session.log + serve-*.log per arm) | `aragorn:/srv/gpu-test-sessions/gpu-test-degen-{tp1-3,sw-1,band-1,band-2,gemm-1,gemm-2,gemm-3,gemm-4,ag-2,tpctrl-1,qsa2-1,edge-1}/` | all |
| session specs that ran (rendered, self-contained) | `tools/w4a8-degen/gpu-test/specs/` | reproduction |
| single-stream and unthrottled real-router censuses | `~/.local/share/w4a8-degen-evidence/1ulp/{measure-streamoff-2,measure-2,measure-4}/` | `REPORT-1ULP-ANALYSIS.md` §2.1, §2.3 |
| controlled two-stream split-K race with timing events | `~/.local/share/w4a8-degen-evidence/1ulp/race-{5,6}/` | `REPORT-1ULP-ANALYSIS.md` §2.4 |
| served base/stream-off/router-selection controls | `~/.local/share/w4a8-degen-evidence/1ulp/{controls-1,1ulp-2}/` | `REPORT-1ULP-ANALYSIS.md` §2.5-2.6 |
| synthetic ±1-ULP graph batteries | `~/.local/share/w4a8-degen-evidence/1ulp/synth-1/` | `REPORT-1ULP-ANALYSIS.md` §2.2 |
| archived specs (cluster audit trail) | `aragorn:~/Programing/Pro/aragorn/gpu-test-sessions/done/` | — |

Reading order for a reviewer: `REPORT-1ULP-ANALYSIS.md` (the 1-ULP
explanation is refuted and the cross-stream race is identified) →
`REPORT-TP2-PATHN.md` §1-4 (the original band and path-N attribution) →
`REPORT.md` §4.2 for the seven earlier arms. The 1-ULP amplification
interpretation in `REPORT-TP2-PATHN.md` §5 is superseded by the controlled
measurements in `REPORT-1ULP-ANALYSIS.md`.

The probes are re-runnable as they stand:
`python3 tools/w4a8-degen/gpu-test/make_sessions.py --name <new> --script <serve-*.sh> --image <TAG@sha256:…>`
then `gpu-test-session.sh submit <spec>`. The battery is
`decprobe.py --mode stats` (one checkable product per request, scored per
request: the mode that does not conflate "wrong" with "answered a different
question").
