# Raw digests behind `REPORT-WEIGHT-UPDATE.md`

Produced 2026-12-13 by `tools/w4a8-mtp/` on this branch. Each file is the
unmodified JSON output of one run; the report quotes them, nothing here is
transcribed by hand.

| file | what it is | produced by |
| --- | --- | --- |
| `hf-mtp-42b50dc5.json` | sha256 of each of the 31 `mtp.*` tensor byte ranges at HF revision `42b50dc5d504` (the 2026-12-03 init commit), streamed with 32 MB Range requests, nothing written to disk | `hf_tensor_hash.py Qwen/Qwen4-35B-A3B 42b50dc5d504` |
| `local-bf16-mtp.json` | sha256 of the same ranges in `/srv/models/Qwen4-35B-A3B` on `aragorn` (the shard digests run on the node, over ssh) | `local_tensor_hashes.py /srv/models/Qwen4-35B-A3B` |
| `local-w4a8-mtp.json` | sha256 of the 33 `mtp.*` tensors of `/srv/models/Qwen4-35B-A3B-W4A8` — the 31 names plus the two `_scale` tensors | `local_tensor_hashes.py /srv/models/Qwen4-35B-A3B-W4A8` |
| `prov-experts-w4a8.json` | the two int4 MTP experts of the W4A8 checkpoint compared against an exact re-quantisation of the bf16 source: `codes_differing = 0` of 805 306 368, `scale_max_abs_rel_diff = 0.0` | `verify_mtp_provenance.py --src /srv/models/Qwen4-35B-A3B --cand …-W4A8 --only-experts` |
| `prov-experts-v2.json` | the same comparison against `…-W4A8-V2`, whose experts are packed in the v2 (tile-transposed) layout — the control that shows the comparison catches a reordering: scales still identical, 86.8 % / 86.9 % of codes differ | `verify_mtp_provenance.py … --cand …-W4A8-V2 --only-experts` |

The whole-file shard digests quoted in the report (§4) are not in these files —
they are `sha256sum` of `model-00031/32/33-of-00033.safetensors` on the node,
compared against `lfs.oid` from
`POST https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/paths-info/<rev>`.
Both values are quoted verbatim in the report.
