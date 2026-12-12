# Evidence index — the small-M decode degeneracy

Everything bulky lives outside the repo; this file says what each artifact backs.

| what | where | backs |
|---|---|---|
| exported probe JSON, all 6 arms (sweep / text / ppl) | `~/.local/share/w4a8-degen-evidence/diag-4/` | §4.2, §4.6 |
| the sanctioned shot on another agent's deployment (5 requests in flight) | `~/.local/share/w4a8-degen-evidence/oneshot-sub405/probe5-n5-18765.json` + the script beside it | §4.1 |
| node-side session trees (session.log, serve-*.log per arm, probe/) | `aragorn:/srv/gpu-test-sessions/gpu-test-degen-{diag-4,arms2-2,bisect-6,bisect-7,tp1-1,tp1-2}/` | all |
| session specs that ran (rendered, self-contained) | `tools/w4a8-degen/gpu-test/specs/` | reproduction |
| archived specs (cluster audit trail) | `aragorn:~/Programing/Pro/aragorn/gpu-test-sessions/done/` | — |

Reading order for a reviewer: `REPORT.md` §4.2 (the arm matrix) → §4.4 (three
more arms) → §4.6 (the deterministic row difference) → §6 (what is left).

The probes are re-runnable as they stand:
`python3 tools/w4a8-degen/gpu-test/make_sessions.py --name <new> --script serve-degen.sh --image <TAG@sha256:…>`
then `gpu-test-session.sh submit <spec>`, and `analyze.py <results-dir>` on the
exported JSON.
