#!/usr/bin/env python3
"""Render one gpu-test session spec for the small-M decode diagnosis.

Payloads travel base64+xz as heredocs (the renderer's cap is 128 KiB per argv
element; the embedded script is a single heredoc line).

  make_sessions.py --name degen-diag-4 --script serve-degen.sh \\
      --image TAG@sha256:DIGEST
  make_sessions.py --name degen-bisect-1 --script serve-bisect.sh \\
      --gpus 1 --cpu 4 --memory 40Gi --image TAG@sha256:DIGEST
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import lzma
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"
OUT = HERE / "specs"

XZDECODE = (
    'python3 -c "import base64,lzma,sys;'
    'sys.stdout.buffer.write(lzma.decompress(base64.b64decode(sys.stdin.read())))"'
)

HEAD = """# DEGEN diagnosis session — @WHAT@
#
# @WHY@
owner = "aviallon"
gpus = @GPUS@
lock_clocks = false
image = "@IMAGE@"
active_deadline_seconds = 10800
results = true
cpu = "@CPU@"
memory = "@MEMORY@"
shm_size = "16Gi"
ttl_seconds_after_finished = 86400

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

script = '''
"""

TAIL = """'''

# LAST in the file on purpose: in TOML every key after a table header belongs to
# that table (a `script` written below [env] becomes env.script).
[env]
HSA_ENABLE_IPC_MODE_LEGACY = "0"
VLLM_WORKER_MULTIPROC_METHOD = "spawn"
PYTHONDONTWRITEBYTECODE = "1"
"""

WHAT = {
    "serve-degen.sh": "four serving arms, one variable each",
    "serve-census.sh": "the kernel census, 4 sequences vs 5",
    "serve-bisect.sh": "the module bisect, offline, one GPU",
    "serve-clean.sh": "the cache-free arms: nopc / nopc-c4",
    "serve-arms2.sh": "the QSA split-K arm and the two-instrument arm",
    "serve-tp1.sh": "the served TP=1 arm, the one link never measured",
    "serve-sw.sh": "the fork switches nobody varied, at TP=2, one pod",
    "serve-gemm.sh": "the path-N dense GEMM in isolation: right, or only fast",
    "serve-gemm2.sh": "the routed dense GEMM, path N on vs off, bitwise",
    "serve-band.sh": "the band in n, then the kernel census at 4 vs 5",
    "serve-ag.sh": "the per-row TP=2 collectives, model-free",
    "serve-tpctrl.sh": "TP vs max_model_len, width vs client count, path N again",
    "serve-gemm3.sh": "the TP=2 shard shapes path N catches, bitwise",
    "serve-band2.sh": "where exactly the TP=2 cliff ends, n = 8..16",
    "serve-qsa2.sh": "the fused QSA prepare, which only runs at TP>1",
    "serve-edge.sh": "5 rows or 6? eager, so the padding cannot hide it",
    "serve-1ulp.sh": "real router flip census and exact-error relocation controls",
    "serve-gemmrace.sh": "path N's global split-K workspace, two streams",
}
WHY = {
    "serve-degen.sh": """# The defect under diagnosis: n <= 4 requests in flight answer correctly, n >= 5
# are ruined — on this (production) image and on the fixed chain. Everything that
# changes between 4 and 5 is a switch, so one arm per switch, one pod, one client,
# and the same greedy prompt in every request of a batch: base / pathn0 / gnone /
# pathn0gnone / bi / noar / chunk4. `decprobe.py` records the top-k (token,
# logprob) stream per request, so a corrupted forward pass is a DIFFERENCE in the
# numbers rather than an opinion about the text.""",
    "serve-census.sh": """# What changes between a 4-sequence and a 5-sequence decode step, asked as a
# census rather than as a hypothesis: the same pod, image and flags twice under
# rocprofv3 with only the number of requests in flight differing, then a diff of
# kernel names, counts and grids.""",
    "serve-clean.sh": """# The cache-free repeat: with prefix caching on, a batch mixes cached and
# recomputed rows, so "the rows disagree" cannot be attributed to the batch
# mathematics. No caching, same switch set, same sweep, plus the W4A8 seam
# called in <= 4-row slices.""",
    "serve-arms2.sh": """# The two remaining dispatches that key on four: the Qwen4 sparse attention's
# split-K degree (64 splits at rows <= 4, 32 above) and both instruments at once.
# The QSA instrument calls the sparse attention one row at a time, which is exact
# and pins the split count at 64 for every row count.""",
    "serve-bisect.sh": """# The module bisect: every row of a batch carrying the same prompt must produce
# the same numbers, so the first leaf module whose rows disagree is where the
# batch stops being a stack of independent sequences. Offline LLM API, one GPU,
# eager and under FULL_DECODE_ONLY graphs.""",
    "serve-tp1.sh": """# The served TP=1 engine: every arm so far ran TP=2 (loud) or was offline LLM()
# (1 bf16 ULP, harmless), so whether the corruption survives with no tensor
# parallelism at all has never been measured. Repeated battery, per n, one GPU:
# clean at 1..16 in flight makes the ">= 5" threshold a TP=2 fact; if it collapses
# instead, the next arm removes the dense-GEMM band switch that sits exactly at
# 4 -> 5 on gfx90a (wvSplitK serves n <= 4, excluded at n == 5 by design).""",
    "serve-sw.sh": """# The three fork switches that are ON in production and were never varied:
# fused rmsnorm+int8 quantisation, the skinny/wvSplitK dense path (which is
# exactly what switches at 4 -> 5 on gfx90a) and the unit-output gate
# reduction. Paired against a fresh `base` engine in the same pod, on the same
# two cards, with a REPEATED battery — the collapse is not deterministic.""",
    "serve-edge.sh": """# With FULL_DECODE_ONLY graphs and capture sizes 1,2,4,8,16 a 5, 6 or 7-sequence
# step runs an 8-ROW batch, so "5 requests" and "6..8 rows on the wire" are the
# same experiment. Path N serves 6..8 rows and nothing else in this stack
# switches between 4 and 8, so eager — no padding — separates "the batch has
# >= 5 rows" from "the batch has 6..8 rows" in one arm.""",
    "serve-qsa2.sh": """# supports_fused_pre_indexer requires num_kv_heads == 1 — the PER-RANK count, 2
# at TP=1 and 1 at TP=2 — so the fork's fused QSA prepare kernel runs only in a
# tensor-parallel engine, which is the one structural difference between the
# served TP=1 engine (on the model's floor at every n up to 16) and the served
# TP=2 engine (0/16 at n = 8, 30/32 at n = 16). The earlier QSA arm row-looped
# the sparse ATTENTION, never this prepare kernel.""",
    "serve-band2.sh": """# Two independent TP=2 engines (degen-band-1, degen-tpctrl-1) agree that n = 5..8
# degenerate and n = 16 does not. Path N stops at 8 rows and the graph request
# buckets are 1,2,4,8,16,…, so n = 9..15 is the only stretch where "path N is
# off" and "the batch is still padded to the 8 bucket" disagree; mapping it says
# which of the two the cliff follows.""",
    "serve-gemm3.sh": """# The (m,k) pairs that are IN the path-N table only once the weights are sharded
# for TP=2 — the shared expert's gate_up (512,2048) and down (2048,256) — plus
# the ones routed at both widths, at n = 6..9, compared BITWISE against the
# fall-through with the difference in bf16 ulps, row invariance, and 20 graph
# replays. This is the asymmetry that can make path N harmless at TP=1 (clean at
# n = 8) and harmful at TP=2 (0/16 at n = 8, 30/32 at n = 16).""",
    "serve-tpctrl.sh": """# Three controls that separate the TP=2 defect from its covariates. `mm4096`
# (TP=2 at --max-model-len 4096) is the only covariate the TP=1 control arm had,
# so it decides whether TP or the KV geometry is the factor. `seqs4` keeps 8
# requests in flight but caps the engine at 4 sequences: does the collapse
# follow the FORWARD width or the number of live requests? `pathn0` replicates
# the one arm of the earlier matrix whose eight answers at n = 8 were all
# coherent, against a paired `base` engine in the same pod.""",
    "serve-ag.sh": """# The two collectives whose message grows with the number of sequences at TP=2,
# at this model's exact shapes: the vocab-parallel logits gather (124160/2 fp32
# rows = 248320 B per row, so 4 rows is just under 1 MiB and 5 rows is just
# over) and the row-parallel bf16 all-reduce. Bitwise against the exact
# expected bytes, 20 repetitions per n, under the default protocol and under
# NCCL_PROTO=LL / Simple so that "the protocol changes at 1 MiB" is a controlled
# variable rather than a guess. No model, no engine.""",
    "serve-band.sh": """# Two questions in one pod. First, where in n does the served TP=2 decode stop
# being the model (n = 4,5,6,7,8,16, repeated, each request asking its own
# checkable product): path N serves 6..8 rows and a 5..7-sequence step is padded
# to 8 by the graph request bucket, so n = 16 separates "the band is on the
# wire" from ">= 5 requests is the trigger". Then the kernel census: the same
# pod and flags twice under rocprofv3 with only the number of sequences in
# flight differing (4 vs 5, short prompt so the prefill is one step in both) and
# a diff of kernel names, counts and grids.""",
    "serve-gemm2.sh": """# The routed dense GEMM (`rocm_unquantized_gemm_impl`), the model's own (m,k)
# pairs and n = 5..9,16, run twice in two processes with
# VLLM_ROCM_DENSE_GEMM_PATH_N=1 and =0 and compared BITWISE: max rel error
# against an fp32 reference per arm, how many output elements differ between the
# arms, row invariance, and the vendored kernel's own planner report so that
# "path N dispatched" is a fact rather than an env var.""",
    "serve-gemm.sh": """# The vendored path-N dense bf16 GEMM, asked whether it is right rather than
# whether it is different: error against an fp32 reference (for it AND for the
# fall-through it replaces), row invariance with identical activation rows, and
# launch-to-launch stability bare, interleaved with another shape, and under a
# CUDA-graph capture replayed 40 times. No model, no server: seconds per shape.""",
    "serve-1ulp.sh": """# Does a 1-ULP alternative flip the model's top-8
# routing, and is that enough to explain the degenerate text? First measure path N against the
# exact dispatcher reference on the real served tensors. Then return the
# reference plus the SAME bf16 bit deltas, moved or negated, and isolate the
# router family. Equivalent noise that stays coherent refutes the amplification
# story; equivalent noise that degenerates supports it quantitatively.""",
    "serve-gemmrace.sh": """# The shared expert runs on aux while the router
# runs on main stream, but path N documents a one-launch-at-a-time contract for its global
# split-K scratch and counters. Run the exact TP=2 shapes serialized versus
# concurrent on two streams and compare both against the dispatcher reference.""",
}


def embed(dest: str, path: Path) -> str:
    blob = base64.b64encode(lzma.compress(path.read_bytes(), preset=9)).decode()
    return (
        f"{XZDECODE} > {dest} <<'B64'\n{blob}\nB64\n"
        f'echo "{hashlib.sha256(path.read_bytes()).hexdigest()}  {dest}" '
        f"| sha256sum -c -\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--script", default="serve-degen.sh")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--cpu", default="14")
    ap.add_argument("--memory", default="120Gi")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    embeds = (
        "mkdir -p /work/dbg\n"
        + embed("/work/dbg/sitecustomize.py", PAYLOAD / "sitecustomize.py")
        + embed("/work/decprobe.py", PAYLOAD / "decprobe.py")
    )
    if a.script in ("serve-census.sh", "serve-band.sh"):
        embeds += embed("/work/kcensus.py", PAYLOAD / "kcensus.py")
    if a.script == "serve-bisect.sh":
        embeds += embed("/work/layerbisect.py", PAYLOAD / "layerbisect.py")
    if a.script in ("serve-gemm.sh", "serve-gemm2.sh"):
        embeds += embed("/work/gemmcheck.py", PAYLOAD / "gemmcheck.py")
    if a.script == "serve-gemm3.sh":
        embeds += embed("/work/gemmcheck3.py", PAYLOAD / "gemmcheck3.py")
    if a.script == "serve-gemmrace.sh":
        embeds += embed("/work/gemmrace.py", PAYLOAD / "gemmrace.py")
    if a.script == "serve-ag.sh":
        embeds += embed("/work/allgather_check.py", PAYLOAD / "allgather_check.py")
    if a.script == "serve-gemm2.sh":
        embeds += embed("/work/gemmcheck2.py", PAYLOAD / "gemmcheck2.py")

    script = (
        HEAD.replace("@WHAT@", WHAT[a.script])
        .replace("@WHY@", WHY[a.script])
        .replace("@GPUS@", str(a.gpus))
        .replace("@CPU@", a.cpu)
        .replace("@MEMORY@", a.memory)
        .replace("@IMAGE@", a.image)
        + embeds
        + "\n"
        + (HERE / "scripts" / a.script).read_text()
        + TAIL
    )
    path = OUT / f"{a.name}.toml"
    path.write_text(script)
    print(f"wrote {path} ({len(script)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
