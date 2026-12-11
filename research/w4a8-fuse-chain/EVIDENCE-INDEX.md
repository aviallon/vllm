# Evidence index — W4A8 decode chain (W1/W2), session pair `fuse-chain-*`

Two gpu-test sessions on `aragorn` (Kueue `gpu-test`), image
`v0.31.1rc0-aec0d0b555-justai128@sha256:40c8fa3f…`, 2026-12-11.

| what | where |
|---|---|
| image build (gates, wheel, push, digest) | `tools/w4a8-fuse-chain/evidence-aec0d0b555/` |
| build log (kernel gates + wheel + identity gate) | `…/build-aec0d0b555.log` |
| registry digest proof | `…/registry-digest-aec0d0b555.txt` |
| session specs (rendered) | `tools/w4a8-fuse-chain/gpu-test/specs/` |
| session renderer | `tools/w4a8-fuse-chain/gpu-test/make_sessions.py` |
| session scripts | `tools/w4a8-fuse-chain/gpu-test/scripts/` |
| session payloads | `tools/w4a8-fuse-chain/gpu-test/payload/` |

## Node-side (not in git, bulky)

`/srv/gpu-test-sessions/gpu-test-fuse-chain-kernel-1/` and
`…/gpu-test-fuse-chain-serve-5/` hold the sessions' `/results` trees (session.log,
serve logs, aiperf exports, census JSONs, rocprofv3 traces). Pull them with
`tools/w4a8-fuse-chain/gpu-test/gpu-test-session.sh fetch <name> <dir>`; the
traces are the bulky part (hundreds of MB) and are regenerable from the spec.

## Staged on the node outside the pod

`/srv/gpu-test-sessions/fuse-chain-payload/moe_w4a8.hip` — the kernel source the
kernel-gate session compiles (300 KB: an embedded base64 payload would sit within
a few KB of the 128 KiB argv cap). sha256
`6bd3e3b00f3fee10877dd56325bdd4fe9597becd9be26c248c68866dad89878d`, checked
in-pod against the spec's own `EXPECTED_SHA`. Created by
`sudo mkdir/chown` on a root-owned scratch root; it is a build input, and the
same bytes are in the image the second session serves.

## What is NOT in this set

* no M=8 wall-clock measurement: the M=8 non-regression argument is structural
  (the GEMM band's dispatch is byte-identical; only the quantizer's input dtype
  changes) plus the M=8 numeric A/B — see the report §7;
* no W3 trace: the router change was not implemented (report §6);
* the profiled serves' traces are left on the node.

## Repair session (2026-12-11, second pair)

Image `v0.31.1rc0-7575dfc943-justai130`
(`sha256:903a729eb4678cadd44c321673731ac7ccc182f0a7cdf2eb857c093f998db879`,
the wrapper fix) against the production anchor
`v0.31.1rc0-42b3d6bea7-justai127@sha256:b82e2254…`.

| what | where |
|---|---|
| build (gates, wheel, push, digest) | `tools/w4a8-fuse-chain/evidence-7575dfc943/` |
| session spec renderer | `tools/w4a8-fuse-chain/gpu-test/make_sessions_repair.py` |
| session body (arms, F1×2, probes, census) | `tools/w4a8-fuse-chain/gpu-test/scripts/serve-repair.sh` |
| the served-engine probe (new) | `tools/w4a8-fuse-chain/gpu-test/payload/probe.py` |
| arms table from the exports | `tools/w4a8-fuse-chain/summarize_repair.py` |
| report | `research/w4a8-fuse-chain/REPORT-REPAIR.md` |

Node-side (`/srv/gpu-test-sessions/gpu-test-fuse-chain-{anchor-1,fix-4,fix-5}/`),
and locally under `~/.local/share/w4a8-fuse-chain-evidence/`: the fetched
results, the two rocprofv3 traces (397 MB + 2 × 333 MB, regenerable from the
specs), and the all-cards co-tenant sampler.

`tools/w4a8-fuse-chain/evidence-*/build-*.log` (1.9 MB each) stay untracked:
they are build transcripts, and the digests they produced are in the index.
