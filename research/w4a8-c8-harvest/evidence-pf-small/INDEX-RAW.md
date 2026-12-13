# Where the raw per-pass artifacts live

The repository keeps, for every session: `session.log`, the serve log(s),
clocks before/after, the 5 s GPU sampler, the coherence probe, the
Rust dry-run verdict, and each pass's `profile_export_aiperf.json`
(the summary every number in the report is read from) plus its console
rendering.

**Prefill passes** are kept whole, per-request records included: three
requests per pass is the evidence for the cold-code-path signature.

**Small-request passes** (9 cells x 2 passes x 2 sessions, 256 output
tokens each) keep only their summary in the repo; the input tables and the
per-chunk arrays live outside it, at the same relative path under:

`/home/aviallon/.local/share/vllm-c8-evidence/pf-small`

Moved there (nothing is discarded; `du -sh` 43 MiB):

* `ps-pf-tp1b/aiperf-install.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp1b/aiperf-install.log`
* `ps-pf-tp1b/w4a8-prefill-python-pf-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp1b/w4a8-prefill-python-pf-p1`
* `ps-pf-tp1b/w4a8-prefill-python-pf-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp1b/w4a8-prefill-python-pf-p1.log`
* `ps-pf-tp1b/w4a8-prefill-python-pf-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp1b/w4a8-prefill-python-pf-p2`
* `ps-pf-tp1b/w4a8-prefill-python-pf-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp1b/w4a8-prefill-python-pf-p2.log`
* `ps-pf-tp2/aiperf-install.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp2/aiperf-install.log`
* `ps-pf-tp2/w4a8-prefill-python-pf-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp2/w4a8-prefill-python-pf-p1`
* `ps-pf-tp2/w4a8-prefill-python-pf-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp2/w4a8-prefill-python-pf-p1.log`
* `ps-pf-tp2/w4a8-prefill-python-pf-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp2/w4a8-prefill-python-pf-p2`
* `ps-pf-tp2/w4a8-prefill-python-pf-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-pf-tp2/w4a8-prefill-python-pf-p2.log`
* `ps-small-py/aiperf-install.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/aiperf-install.log`
* `ps-small-py/w4a8-small-python-c16i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i1-p1`
* `ps-small-py/w4a8-small-python-c16i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i1-p1.log`
* `ps-small-py/w4a8-small-python-c16i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i1-p2`
* `ps-small-py/w4a8-small-python-c16i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i1-p2.log`
* `ps-small-py/w4a8-small-python-c16i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i2-p1`
* `ps-small-py/w4a8-small-python-c16i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i2-p1.log`
* `ps-small-py/w4a8-small-python-c16i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i2-p2`
* `ps-small-py/w4a8-small-python-c16i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i2-p2.log`
* `ps-small-py/w4a8-small-python-c16i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i3-p1`
* `ps-small-py/w4a8-small-python-c16i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i3-p1.log`
* `ps-small-py/w4a8-small-python-c16i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i3-p2`
* `ps-small-py/w4a8-small-python-c16i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c16i3-p2.log`
* `ps-small-py/w4a8-small-python-c1i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i1-p1`
* `ps-small-py/w4a8-small-python-c1i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i1-p1.log`
* `ps-small-py/w4a8-small-python-c1i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i1-p2`
* `ps-small-py/w4a8-small-python-c1i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i1-p2.log`
* `ps-small-py/w4a8-small-python-c1i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i2-p1`
* `ps-small-py/w4a8-small-python-c1i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i2-p1.log`
* `ps-small-py/w4a8-small-python-c1i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i2-p2`
* `ps-small-py/w4a8-small-python-c1i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i2-p2.log`
* `ps-small-py/w4a8-small-python-c1i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i3-p1`
* `ps-small-py/w4a8-small-python-c1i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i3-p1.log`
* `ps-small-py/w4a8-small-python-c1i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i3-p2`
* `ps-small-py/w4a8-small-python-c1i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c1i3-p2.log`
* `ps-small-py/w4a8-small-python-c8i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i1-p1`
* `ps-small-py/w4a8-small-python-c8i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i1-p1.log`
* `ps-small-py/w4a8-small-python-c8i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i1-p2`
* `ps-small-py/w4a8-small-python-c8i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i1-p2.log`
* `ps-small-py/w4a8-small-python-c8i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i2-p1`
* `ps-small-py/w4a8-small-python-c8i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i2-p1.log`
* `ps-small-py/w4a8-small-python-c8i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i2-p2`
* `ps-small-py/w4a8-small-python-c8i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i2-p2.log`
* `ps-small-py/w4a8-small-python-c8i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i3-p1`
* `ps-small-py/w4a8-small-python-c8i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i3-p1.log`
* `ps-small-py/w4a8-small-python-c8i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i3-p2`
* `ps-small-py/w4a8-small-python-c8i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py/w4a8-small-python-c8i3-p2.log`
* `ps-small-py2/aiperf-install.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/aiperf-install.log`
* `ps-small-py2/w4a8-small-python-c16i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i1-p1`
* `ps-small-py2/w4a8-small-python-c16i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i1-p1.log`
* `ps-small-py2/w4a8-small-python-c16i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i1-p2`
* `ps-small-py2/w4a8-small-python-c16i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i1-p2.log`
* `ps-small-py2/w4a8-small-python-c16i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i2-p1`
* `ps-small-py2/w4a8-small-python-c16i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i2-p1.log`
* `ps-small-py2/w4a8-small-python-c16i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i2-p2`
* `ps-small-py2/w4a8-small-python-c16i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i2-p2.log`
* `ps-small-py2/w4a8-small-python-c16i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i3-p1`
* `ps-small-py2/w4a8-small-python-c16i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i3-p1.log`
* `ps-small-py2/w4a8-small-python-c16i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i3-p2`
* `ps-small-py2/w4a8-small-python-c16i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c16i3-p2.log`
* `ps-small-py2/w4a8-small-python-c1i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i1-p1`
* `ps-small-py2/w4a8-small-python-c1i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i1-p1.log`
* `ps-small-py2/w4a8-small-python-c1i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i1-p2`
* `ps-small-py2/w4a8-small-python-c1i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i1-p2.log`
* `ps-small-py2/w4a8-small-python-c1i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i2-p1`
* `ps-small-py2/w4a8-small-python-c1i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i2-p1.log`
* `ps-small-py2/w4a8-small-python-c1i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i2-p2`
* `ps-small-py2/w4a8-small-python-c1i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i2-p2.log`
* `ps-small-py2/w4a8-small-python-c1i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i3-p1`
* `ps-small-py2/w4a8-small-python-c1i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i3-p1.log`
* `ps-small-py2/w4a8-small-python-c1i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i3-p2`
* `ps-small-py2/w4a8-small-python-c1i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c1i3-p2.log`
* `ps-small-py2/w4a8-small-python-c8i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i1-p1`
* `ps-small-py2/w4a8-small-python-c8i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i1-p1.log`
* `ps-small-py2/w4a8-small-python-c8i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i1-p2`
* `ps-small-py2/w4a8-small-python-c8i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i1-p2.log`
* `ps-small-py2/w4a8-small-python-c8i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i2-p1`
* `ps-small-py2/w4a8-small-python-c8i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i2-p1.log`
* `ps-small-py2/w4a8-small-python-c8i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i2-p2`
* `ps-small-py2/w4a8-small-python-c8i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i2-p2.log`
* `ps-small-py2/w4a8-small-python-c8i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i3-p1`
* `ps-small-py2/w4a8-small-python-c8i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i3-p1.log`
* `ps-small-py2/w4a8-small-python-c8i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i3-p2`
* `ps-small-py2/w4a8-small-python-c8i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-py2/w4a8-small-python-c8i3-p2.log`
* `ps-small-rs2/aiperf-install.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/aiperf-install.log`
* `ps-small-rs2/w4a8-small-rust-c16i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i1-p1`
* `ps-small-rs2/w4a8-small-rust-c16i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i1-p1.log`
* `ps-small-rs2/w4a8-small-rust-c16i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i1-p2`
* `ps-small-rs2/w4a8-small-rust-c16i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i1-p2.log`
* `ps-small-rs2/w4a8-small-rust-c16i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i2-p1`
* `ps-small-rs2/w4a8-small-rust-c16i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i2-p1.log`
* `ps-small-rs2/w4a8-small-rust-c16i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i2-p2`
* `ps-small-rs2/w4a8-small-rust-c16i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i2-p2.log`
* `ps-small-rs2/w4a8-small-rust-c16i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i3-p1`
* `ps-small-rs2/w4a8-small-rust-c16i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i3-p1.log`
* `ps-small-rs2/w4a8-small-rust-c16i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i3-p2`
* `ps-small-rs2/w4a8-small-rust-c16i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c16i3-p2.log`
* `ps-small-rs2/w4a8-small-rust-c1i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i1-p1`
* `ps-small-rs2/w4a8-small-rust-c1i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i1-p1.log`
* `ps-small-rs2/w4a8-small-rust-c1i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i1-p2`
* `ps-small-rs2/w4a8-small-rust-c1i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i1-p2.log`
* `ps-small-rs2/w4a8-small-rust-c1i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i2-p1`
* `ps-small-rs2/w4a8-small-rust-c1i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i2-p1.log`
* `ps-small-rs2/w4a8-small-rust-c1i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i2-p2`
* `ps-small-rs2/w4a8-small-rust-c1i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i2-p2.log`
* `ps-small-rs2/w4a8-small-rust-c1i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i3-p1`
* `ps-small-rs2/w4a8-small-rust-c1i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i3-p1.log`
* `ps-small-rs2/w4a8-small-rust-c1i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i3-p2`
* `ps-small-rs2/w4a8-small-rust-c1i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c1i3-p2.log`
* `ps-small-rs2/w4a8-small-rust-c8i1-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i1-p1`
* `ps-small-rs2/w4a8-small-rust-c8i1-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i1-p1.log`
* `ps-small-rs2/w4a8-small-rust-c8i1-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i1-p2`
* `ps-small-rs2/w4a8-small-rust-c8i1-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i1-p2.log`
* `ps-small-rs2/w4a8-small-rust-c8i2-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i2-p1`
* `ps-small-rs2/w4a8-small-rust-c8i2-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i2-p1.log`
* `ps-small-rs2/w4a8-small-rust-c8i2-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i2-p2`
* `ps-small-rs2/w4a8-small-rust-c8i2-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i2-p2.log`
* `ps-small-rs2/w4a8-small-rust-c8i3-p1/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i3-p1`
* `ps-small-rs2/w4a8-small-rust-c8i3-p1.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i3-p1.log`
* `ps-small-rs2/w4a8-small-rust-c8i3-p2/` (inputs.json, profile_export.jsonl, phases/, server metrics, csv) -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i3-p2`
* `ps-small-rs2/w4a8-small-rust-c8i3-p2.log` -> `/home/aviallon/.local/share/vllm-c8-evidence/pf-small/ps-small-rs2/w4a8-small-rust-c8i3-p2.log`
