#!/usr/bin/env python3
"""HARNESS: generate the gpu-test session TOMLs for the merged-branch GPU validation.

Builds a mini `tests/` tree from the merged worktree (selected campaign + kernel
suites, helper modules, and a SHIM root conftest carrying verbatim copies of the
three fixtures the selected tests use — the real 2126-line tests/conftest.py assumes
the full serving stack and tblib, the campaign's --noconftest lesson). Embeds it
base64 into int-gpu1.toml. Writes int-gpu2.toml (Qwen4-35B smoke, TP=2).

Usage: python3 make_sessions.py --image <full image ref with digest> [--sha 3c66771cd6]
"""

import argparse
import base64
import io
import os
import tarfile
from pathlib import Path

WT = Path.home() / "Programing/Pro/vllm-meta/vllm-rebase-prep"
HERE = Path(__file__).resolve().parent

SHIM_CONFTEST = '''# HARNESS SHIM (GPU validation of rebase-prep-qwen4-20261208): replaces the merged
# tree's tests/conftest.py (2126 lines, assumes the full serving stack + tblib).
# The fixtures below are VERBATIM copies from tests/conftest.py @ 3c66771cd6.
import contextlib
import os
import tempfile

import pytest
import torch

from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.platforms import current_platform


@pytest.fixture
def default_vllm_config():
    """Set a default VllmConfig for tests that directly test CustomOps or pathways
    that use get_current_vllm_config() outside of a full engine context.
    """
    from vllm.config import VllmConfig, set_current_vllm_config

    config = VllmConfig()
    with set_current_vllm_config(config):
        yield config


@pytest.fixture()
def should_do_global_cleanup_after_test(request) -> bool:
    """Allow subdirectories to skip global cleanup by overriding this fixture."""
    return not request.node.get_closest_marker("skip_global_cleanup")


@pytest.fixture(autouse=True)
def cleanup_fixture(should_do_global_cleanup_after_test: bool):
    yield
    if should_do_global_cleanup_after_test:
        cleanup_dist_env_and_memory()


@pytest.fixture
def workspace_init():
    """Initialize the workspace manager for tests that need it."""
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    if torch.accelerator.is_available():
        init_workspace_manager(torch.device(0))
    yield
    reset_workspace_manager()


@pytest.fixture
def dist_init():
    # HARNESS: ensure_current_vllm_config copied VERBATIM from tests/utils.py
    # @ 3c66771cd6 instead of importing tests.utils — that module imports the
    # serve CLI stack, which needs orjson (a NEW upstream dependency the merge
    # brought, absent from the nightly base; see report).
    from contextlib import contextmanager

    @contextmanager
    def ensure_current_vllm_config():
        from vllm.config import (
            VllmConfig,
            get_current_vllm_config_or_none,
            set_current_vllm_config,
        )

        if get_current_vllm_config_or_none() is not None:
            yield
        else:
            with set_current_vllm_config(VllmConfig()):
                yield

    # Close the fd returned by mkstemp; FileStore opens the path itself.
    # Leaving it open leaks one FD per test and eventually exhausts the
    # ulimit, causing FileStore's destructor to throw c10::DistStoreError
    # ("Too many open files") during gc and abort the process.
    fd, temp_file = tempfile.mkstemp()
    os.close(fd)

    try:
        with ensure_current_vllm_config():
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
        cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)
'''

FILES = [
    "tests/__init__.py",
    "tests/kernels/__init__.py",
    "tests/kernels/conftest.py",
    "tests/kernels/utils.py",
    "tests/kernels/quant_utils.py",
    "tests/kernels/scripts/check_no_tilelang_hijack.py",
    "tests/kernels/quantization/nvfp4_utils.py",
    "tests/kernels/quantization/test_int8_kernel.py",
    "tests/kernels/quantization/test_int8_quant.py",
    "tests/kernels/test_dsv41_int8_wo_a_bmm_interpreted.py",
    "tests/kernels/test_dsv41_mega_attn_layouts.py",
    "tests/kernels/moe/__init__.py",
    "tests/kernels/moe/conftest.py",
    "tests/kernels/moe/utils.py",
    "tests/kernels/moe/test_moe_kernel_oracle.py",
    "tests/kernels/moe/test_fused_topk.py",
    "tests/kernels/moe/test_grouped_topk.py",
    "tests/kernels/moe/test_count_expert_num_tokens.py",
    "tests/kernels/moe/test_fused_globalize_align_block_size.py",
    "tests/kernels/mhc/__init__.py",
    "tests/kernels/mhc/test_mhc_kernels.py",
    "tests/kernels/mhc/test_mhc_branch_stats.py",
    "tests/kernels/mhc/test_mhc_jit_warmup.py",
    "tests/kernels/mhc/test_mhc_tilelang_jit.py",
    "tests/kernels/mhc/test_mhc_flashinfer_mega.py",
    "tests/utils_/__init__.py",
    "tests/utils_/test_numa_utils.py",
    "tests/model_executor/__init__.py",
    "tests/model_executor/test_mhc_prenorm_gemm_warmup.py",
]

GROUPS = [
    ("quant_int8", "tests/kernels/quantization/test_int8_kernel.py tests/kernels/quantization/test_int8_quant.py"),
    ("dsv41_kernels", "tests/kernels/test_dsv41_int8_wo_a_bmm_interpreted.py tests/kernels/test_dsv41_mega_attn_layouts.py"),
    ("moe", "tests/kernels/moe/test_moe_kernel_oracle.py tests/kernels/moe/test_fused_topk.py tests/kernels/moe/test_grouped_topk.py tests/kernels/moe/test_count_expert_num_tokens.py tests/kernels/moe/test_fused_globalize_align_block_size.py"),
    ("mhc", "tests/kernels/mhc/"),
    ("mhc_warmup", "tests/model_executor/test_mhc_prenorm_gemm_warmup.py"),
    ("numa", "tests/utils_/test_numa_utils.py"),
]


def build_tar_b64() -> str:
    buf = io.BytesIO()
    # gzip: the raw tar b64 (~560 KB) pushed the Job/pod object past the cluster's
    # 512 KiB etcd-object-size policy (measured: int-gpu1 pod died silently under
    # PolicyViolation). Compressed payload keeps the object well under the limit —
    # the policy's own guidance is to move blobs out of etcd, not to oversize it.
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in FILES:
            src = WT / rel
            assert src.is_file(), f"missing {rel}"
            tar.add(src, arcname=rel)
        data = SHIM_CONFTEST.encode()
        ti = tarfile.TarInfo("tests/conftest.py")
        ti.size = len(data)
        tar.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def wrap_b64(s: str, width: int = 100) -> str:
    return "\n".join(s[i : i + width] for i in range(0, len(s), width))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--sha", default="3c66771cd6")
    ap.add_argument("--name", default="int-gpu1")
    ap.add_argument("--groups", default="", help="comma list; empty = all")
    args = ap.parse_args()

    b64 = build_tar_b64()
    kernel_src = WT / "vllm/v1/attention/ops/dsv41_int8_wo_a_bmm.py"
    import hashlib

    kernel_sha = hashlib.sha256(kernel_src.read_bytes()).hexdigest()
    groups = GROUPS
    if args.groups:
        want = set(args.groups.split(","))
        groups = [(n, p) for n, p in GROUPS if n in want]
        assert groups, f"no groups match {want}"
    runs = []
    for name, paths in groups:
        runs.append(
            f'echo; echo "===== GROUP {name} ====="\n'
            f"python3 -m pytest {paths} -v --no-header -p no:cacheprovider\n"
            f'rc_{name}=$?; echo "RC_{name}=$rc_{name}"'
        )
    summary = " ".join(f"{n}=$rc_{n}" for n, _ in groups)
    total = " + ".join(f"$rc_{n}" for n, _ in groups)
    script1 = f"""set -uo pipefail
cd /work
echo "=== device ==="
python3 -c 'import torch; p=torch.cuda.get_device_properties(0); print(p.name, getattr(p,"gcnArchName","?")); assert "gfx90a" in str(getattr(p,"gcnArchName",""))'
echo "=== installed vllm ==="
python3 -c 'import vllm; print("vllm", vllm.__version__); assert "{args.sha}" in vllm.__version__'
echo "=== mini tests tree (payload sha256) ==="
base64 -d > /work/mini.tar.gz <<'B64EOF'
{wrap_b64(b64)}
B64EOF
sha256sum /work/mini.tar.gz
mkdir -p /work/mini && tar -xzf /work/mini.tar.gz -C /work/mini
# HARNESS: the interpreted-kernel tests load the kernel SOURCE by repo-relative
# path (tests/kernels/../../vllm/...); the mini tree carries tests only. Copy the
# file from the INSTALLED wheel and prove it is byte-identical to the merged
# worktree's copy (the wheel was built from that archive).
mkdir -p /work/mini/vllm/v1/attention/ops
cp "$(python3 -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')/v1/attention/ops/dsv41_int8_wo_a_bmm.py" /work/mini/vllm/v1/attention/ops/
echo "{kernel_sha}  /work/mini/vllm/v1/attention/ops/dsv41_int8_wo_a_bmm.py" | sha256sum -c -
cd /work/mini
export PYTHONDONTWRITEBYTECODE=1
{chr(10).join(runs)}
echo
echo "===== SUMMARY ====="
echo "{summary}"
exit $(({total}))
"""
    toml1 = f'''# GPU validation gate 2+4 (merged branch {args.sha}): kernel/quant unit tests
# + mhc/numa suites, against the INSTALLED wheel of the merged-tree image.
# Mini tests tree = selected files from the merged worktree + a labeled conftest shim.
owner = "aviallon"
gpus = 1
lock_clocks = false
image = "{args.image}"
active_deadline_seconds = 7200
results = true
cpu = "8"
memory = "32Gi"

script = \'\'\'
{script1}\'\'\'
'''
    (HERE / f"{args.name}.toml").write_text(toml1)

    script2 = """set -uo pipefail
echo "=== devices ==="
python3 -c 'import torch; print("device_count", torch.cuda.device_count()); [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), torch.cuda.get_device_properties(i).total_memory/2**30, "GiB") for i in range(torch.cuda.device_count())]'
python3 -c 'import vllm; print("vllm", vllm.__version__)'
df -h /dev/shm | tail -1
ls /srv/models/Qwen4-35B-A3B/config.json
# far-coop lesson (2026-12-07): the nightly sets HSA_ENABLE_IPC_MODE_LEGACY=1, which
# breaks hipIpcGetMemHandle on ROCm 10 / gfx90a; TP=2 needs IPC.
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
cat > /work/qwen4_smoke.py <<'PYEOF'
import time

from vllm import LLM, SamplingParams


def main():
    t0 = time.time()
    llm = LLM(
        model="/srv/models/Qwen4-35B-A3B",
        tensor_parallel_size=2,
        gpu_memory_utilization=0.92,
        max_model_len=4096,
        max_num_seqs=8,
        enforce_eager=True,
        # the checkpoint ships a custom tokenizer (int-gpu2 attempt 1 failed here):
        trust_remote_code=True,
    )
    print("LOAD_SECONDS", round(time.time() - t0, 1))
    prompts = [
        "The capital of France is",
        "Compute 17*23 step by step:",
        "Write one sentence about the ocean:",
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=64))
    for p, o in zip(prompts, outs):
        print("PROMPT:", p)
        print("GENERATED:", o.outputs[0].text)
        print("---")
    assert all(o.outputs[0].text.strip() for o in outs), "empty generation"
    print("QWEN4_SMOKE_OK")


# spawn re-imports the main module in every child: the engine must only be
# constructed under the __main__ guard (int-gpu2 attempt 2 died without it).
if __name__ == "__main__":
    main()
PYEOF
python3 /work/qwen4_smoke.py
rc=$?
echo "QWEN4_RC=$rc"
exit $rc
"""
    toml2 = f'''# GPU validation gate 3 (merged branch {args.sha}): Qwen4-35B-A3B bf16 smoke-load,
# TP=2 (106 GB weights vs 2x64 GB MI210). REQUIRES the /srv/models hostPath mount
# added to the rendered manifest by render_patch.py (labeled harness adjustment).
owner = "aviallon"
gpus = 2
lock_clocks = false
image = "{args.image}"
active_deadline_seconds = 5400
results = true
cpu = "16"
memory = "128Gi"
shm_size = "16Gi"

script = \'\'\'
{script2}\'\'\'
'''
    (HERE / "int-gpu2.toml").write_text(toml2)
    print("wrote", HERE / f"{args.name}.toml", "and", HERE / "int-gpu2.toml")
    print("mini.tar b64 bytes:", len(b64))


if __name__ == "__main__":
    main()