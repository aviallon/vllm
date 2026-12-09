#!/usr/bin/env python3
"""HARNESS: int-gpu3 — fixed-harness reruns + the mhc tilelang A/B discrimination.

Part 1 (reruns with the fixed harness): dsv41 interpreted kernels (kernel SOURCE
copied from the installed wheel, sha256-proven against the worktree), moe group
(dist_init fixture now in the shim), the tilelang-hijack check (script now shipped).

Part 2 (A/B, mutation-style attribution): the SAME failing mhc subset runs twice on
the SAME image — first with the installed (upstream-adopted) tilelang kernels
(control, expected FAIL per int-gpu1), then with the campaign-base (11903fab15)
tilelang.py + tilelang_kernels.py copied over the installed files IN THE POD ONLY
(override, never a repo patch). If the override passes where the control fails, the
numerical regression is attributable to the merge's adoption of the upstream kernels.
"""

import argparse
import base64
import gzip
import hashlib
from pathlib import Path

import make_sessions as ms

HERE = Path(__file__).resolve().parent
WT = ms.WT
IMAGE_DEFAULT = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:"
    "v0.31.1rc0-3c66771cd6-justai120@sha256:aa9fc508c8f065d2940d9d1617d052c8d26b41f"
    "23b484f140689c168c3377e7e"
)
SUBSET = (
    "test_mhc_pre_tilelang or test_mhc_fused_post_pre or supports_compile "
    "or (pre_delayed and carried)"
)


def b64gz(data: bytes) -> str:
    return base64.b64encode(gzip.compress(data)).decode()


def wrap(s: str, w: int = 100) -> str:
    return "\n".join(s[i : i + w] for i in range(0, len(s), w))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=IMAGE_DEFAULT)
    args = ap.parse_args()

    mini = ms.build_tar_b64()
    kernel_src = WT / "vllm/v1/attention/ops/dsv41_int8_wo_a_bmm.py"
    kernel_sha = hashlib.sha256(kernel_src.read_bytes()).hexdigest()
    camp = {
        n: (HERE / f"campaign-{n}").read_bytes()
        for n in ("tilelang.py", "tilelang_kernels.py")
    }
    camp_sha = {n: hashlib.sha256(b).hexdigest() for n, b in camp.items()}
    # the installed (upstream-adopted) kernel file, for arm 3's restore
    up_bytes = (WT / "vllm/model_executor/kernels/mhc/tilelang_kernels.py").read_bytes()
    up_sha = hashlib.sha256(up_bytes).hexdigest()
    (HERE / "upstream-tilelang_kernels.py").write_bytes(up_bytes)
    # the embedded campaign files must be exactly the campaign-base blobs
    import subprocess

    for n in camp:
        ref = subprocess.run(
            ["git", "-C", str(WT), "show", f"11903fab15:vllm/model_executor/kernels/mhc/{n}"],
            capture_output=True, check=True,
        ).stdout
        assert ref == camp[n], n

    script = f"""set -uo pipefail
cd /work
echo "=== device ==="
python3 -c 'import torch; p=torch.cuda.get_device_properties(0); print(p.name, getattr(p,"gcnArchName","?")); assert "gfx90a" in str(getattr(p,"gcnArchName",""))'
python3 -c 'import vllm; print("vllm", vllm.__version__); assert "3c66771cd6" in vllm.__version__'
# Payload pre-staged in the session results dir (campaign pattern, dsv41-ipc-real):
# a >128 KiB bash -c argument dies with E2BIG ("argument list too long", measured
# on int-gpu1 attempt 1 and int-gpu3 attempt 1), so the body stays small.
cp /results/mini.tar.gz /work/mini.tar.gz
echo "{hashlib.sha256((HERE / 'mini.tar.gz').read_bytes()).hexdigest()}  /work/mini.tar.gz" | sha256sum -c -
mkdir -p /work/mini && tar -xzf /work/mini.tar.gz -C /work/mini
cd /work/mini
export PYTHONDONTWRITEBYTECODE=1

echo; echo "===== MHC A/B — CONTROL (installed upstream-adopted kernels, cold cache) ====="
# Attempt 2 was VACUOUS: the override arm never recompiled (no TileLang compile
# lines) — the JIT disk cache served the control's binaries. Clear it between arms.
export TILELANG_CACHE_DIR=/work/tl-cache-control
python3 -m pytest tests/kernels/mhc/test_mhc_kernels.py -q --no-header -p no:cacheprovider -k "{SUBSET}"
rc_control=$?; echo "RC_mhc_control=$rc_control"

echo; echo "===== MHC A/B — OVERRIDE (campaign-base tilelang_kernels.py ONLY, cold cache) ====="
# The failing test BODIES are byte-identical across campaign/upstream/HEAD
# (ast-verified); the numerics live in tilelang_kernels.py — override ONLY that
# file; the upstream wrapper stays (the union test imports its symbols).
PKG="$(python3 -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')"
cp /results/campaign-tilelang_kernels.py "$PKG/model_executor/kernels/mhc/tilelang_kernels.py"
echo "{camp_sha["tilelang_kernels.py"]}  $PKG/model_executor/kernels/mhc/tilelang_kernels.py" | sha256sum -c -
export TILELANG_CACHE_DIR=/work/tl-cache-campaign
python3 -m pytest tests/kernels/mhc/test_mhc_kernels.py -q --no-header -p no:cacheprovider -k "{SUBSET}"
rc_campaign=$?; echo "RC_mhc_campaign=$rc_campaign"

echo; echo "===== ARM 3 — tilelang 0.1.15 (the merged tree's pin), upstream kernels, cold cache ====="
# HARNESS environment adjustment: the nightly ships tilelang 0.1.10 while
# requirements/rocm.txt pins 0.1.15. Restore the installed kernel file first.
cp /results/upstream-tilelang_kernels.py "$PKG/model_executor/kernels/mhc/tilelang_kernels.py"
echo "{up_sha}  $PKG/model_executor/kernels/mhc/tilelang_kernels.py" | sha256sum -c -
python3 -m pip install --no-cache-dir 'tilelang==0.1.15' 2>&1 | tail -2
python3 -c 'import tilelang; print("tilelang now", tilelang.__version__)'
export TILELANG_CACHE_DIR=/work/tl-cache-tl15
python3 -m pytest tests/kernels/mhc/test_mhc_kernels.py -q --no-header -p no:cacheprovider -k "{SUBSET}"
rc_tl15=$?; echo "RC_mhc_tl15=$rc_tl15"

echo; echo "===== SUMMARY ====="
echo "mhc_control=$rc_control mhc_campaign=$rc_campaign mhc_tl15=$rc_tl15"
exit 0
"""
    toml = f'''# int-gpu3: fixed-harness reruns (dsv41/moe/hijack) + mhc tilelang A/B attribution
# (control = installed upstream-adopted kernels; override = campaign-base kernels,
# pod-only copy, sha256-proven; never a repo patch).
owner = "aviallon"
gpus = 1
lock_clocks = false
image = "{args.image}"
active_deadline_seconds = 7200
ttl_seconds_after_finished = 3600
results = true
cpu = "8"
memory = "32Gi"

script = \'\'\'
{script}\'\'\'
'''
    (HERE / "int-gpu3.toml").write_text(toml)
    print("wrote int-gpu3.toml,", len(toml), "bytes")


if __name__ == "__main__":
    main()