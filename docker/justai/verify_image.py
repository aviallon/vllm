#!/usr/bin/env python3
"""The gates of the `justai` image, run against the INSTALLED package.

One file, three sets of assertions, four modes. The Dockerfile runs it once per
layer it adds (identity, then stub, then runtime, then all three together) and
`build.sh` runs **this copy from the checkout**, bind-mounted into a fresh
container, against the finished image -- so the gate that passes is not the
image's own copy, which a broken layer could have replaced.

  identity <version> <manifest>   the image is the release tree
  stub                            `import nixl` works and re-exports `nixl_rocm`
  rocr <expected-sha256>          both loaded runtimes are the patched one
  mooncake <expected-sha256>      the Mooncake HIP transport is our patched build
  all <version> <manifest> <rocr-sha> <mooncake-sha>
                                  the four above, in one process
  census                          what this image contains, as JSON on stdout

What `identity` proves, and why each item is there:

  1. `vllm.__version__` is the version string the build was asked for;
  2. every file of the manifest (written by `build.sh` from `git cat-file blob
     HEAD:<path>` in the release checkout) has exactly that hash -- the python
     surfaces of the integrated features, feature by feature, so a wheel that
     came from a compatible-looking neighbour fails here;
  3. the compiled extensions the release builds are registered with their
     schemas (the W4A8 MoE op, the dense-path-N trio);
  4. the path-N routing table is the measured one (eleven shapes, the three §6
     exclusions absent, band 6..8);
  5. the hc-ar fused seam's kernel and entry point exist, and the fused row-gate
     op exists with its switch defaulting ON;
  6. the qwen4 model is in the registry and the qwen4 tool parser imports;
  7. `envs._resolve_rust_cli_path()` resolves the rebuilt `vllm-rs` and that
     binary runs here (a glibc mismatch fails exactly at this step).

The GPU-less import stub is the campaign's own pattern: `vllm/platforms/rocm.py`
resolves _GCN_ARCH at import through `torch.cuda.get_device_properties`, which
raises when no device can be initialised even though `torch.cuda.is_available()`
is True. Only the properties query is patched, in this process.

`census` prints facts and asserts nothing: it is what `compare_census.py` diffs
between two images (this recipe's image and the one already in production).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

# The two copies of the runtime the image carries, and the literal the patch
# puts in it. `_rocm_sdk_devel` is what the workers map at run time
# (/proc/self/maps in this image); `_rocm_sdk_core` is what other tools load.
SITE = pathlib.Path("/usr/local/lib/python3.14/dist-packages")
ROCR_COPIES = {
    "devel": SITE / "_rocm_sdk_devel/lib/libhsa-runtime64.so.1.21.0",
    "core": SITE / "_rocm_sdk_core/lib/libhsa-runtime64.so.1",
}
NAMED_SOCKET = b"/dev/shm/xhsa%i\x00"
BUILD_ID = b'ROCR BUILD ID: "1.21.0-local-build-4baa067054-dirty"'
# The symbol NAME is a string in the .so; the version it is exported under
# (`ROCR_1`) lives in the version tables, so it is only visible to `nm`,
# not to a byte scan.
SIGNAL_NAME = b"hsa_amd_signal_create_v2\x00"
SIGNAL_EXPORTED = "hsa_amd_signal_create_v2@@ROCR_1"
EXPORTED_SYMBOLS = 283

# The Mooncake HIP transport the image ships instead of the PyPI wheel: the
# `engine.so` the two-pod run proved, the two strings the two patches add, and
# the marker that the package was built with HIP at all (`SUPPORT_HIP` is a
# compile-time constant of `mooncake.engine`, so reading it is a check on the
# binary, not on an environment variable).
MOONCAKE_DIR = SITE / "mooncake"
MOONCAKE_ENGINE_SO = MOONCAKE_DIR / "engine.so"
MOONCAKE_SHARED_SHM_MARKER = b"MC_HIP_SHARED_SHM_IPC"
MOONCAKE_REFUSAL_MARKER = b"refusing to register non-device memory"
MOONCAKE_ENGINE_SO_BYTES = 6102649

# The release's own routing table, as the dispatcher will read it.
PATH_N_SHAPES = {
    (272, 8192),
    (8192, 256),
    (256, 2048),
    (1, 2048),
    (512, 2048),
    (2048, 256),
    (6144, 2048),
    (32, 2048),
    (2048, 2048),
    (4608, 2048),
    (640, 2048),
}
PATH_N_EXCLUDED = ((124160, 2048), (10240, 2048), (256, 8192))


def _has(dist: str) -> bool:
    try:
        md.version(dist)
    except md.PackageNotFoundError:
        return False
    return True


def package_dir() -> pathlib.Path:
    spec = importlib.util.find_spec("vllm")
    assert spec is not None and spec.submodule_search_locations, "vllm not installed"
    return pathlib.Path(list(spec.submodule_search_locations)[0])


_GPU_LESS: list = []


def gpu_less_vllm():
    """`import vllm` with only the device-properties query faked.

    The patch stays active for the LIFE OF THE PROCESS, not just across the
    import: `vllm/platforms/__init__.py` resolves `_current_platform` lazily
    (`__getattr__`), so the query can happen on the first platform access, long
    after `import vllm` returned. Stopping the patcher at the import is how this
    gate passed and then died on `RuntimeError: No CUDA GPUs are available`.
    """
    import torch

    if not _GPU_LESS:
        props = SimpleNamespace(gcnArchName="gfx90a", name="fake", total_memory=1 << 30)
        patcher = mock.patch.object(
            torch.cuda, "get_device_properties", return_value=props, create=True
        )
        patcher.start()
        _GPU_LESS.append(patcher)
    import vllm

    return vllm


def surface_hashes(pkg: pathlib.Path, rels) -> dict[str, str]:
    """`pkg` is the package dir; the manifest's paths are repo-relative, so they
    resolve beside it (`dist-packages/vllm/envs.py`)."""
    out = {}
    for rel in rels:
        target = pkg.parent / rel
        out[rel] = (
            hashlib.sha256(target.read_bytes()).hexdigest()
            if target.is_file()
            else "ABSENT"
        )
    return out


def manifest_entries(manifest: pathlib.Path) -> dict[str, str]:
    entries = {}
    for line in manifest.read_text().splitlines():
        if line.strip():
            want, _, rel = line.partition("  ")
            entries[rel.strip()] = want
    return entries


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
def identity(version: str | None, manifest: pathlib.Path | None) -> dict:
    facts: dict = {}
    pkg = package_dir()
    vllm = gpu_less_vllm()
    facts["vllm_version"] = vllm.__version__
    if version is not None:
        assert vllm.__version__ == version, (vllm.__version__, version)
        print("vllm version OK:", vllm.__version__)

    if manifest is not None:
        want = manifest_entries(manifest)
        got = surface_hashes(pkg, want)
        bad = {rel: (got[rel], want[rel]) for rel in want if got[rel] != want[rel]}
        assert not bad, f"installed tree differs from the release tree: {bad}"
        facts["surfaces"] = got
        facts["surface_checked"] = len(want)
        print(
            f"tree identity OK: {len(want)} files match git cat-file blob HEAD:<path>"
        )

    # the extensions the release builds, on the installed .so
    import torch

    import vllm._rocm_C  # noqa: F401

    for name, tokens in (
        ("moe_w4a8_moe_gfx90a", ("weight_layout", "wpad")),
        ("dense_gemm_bf16_gfx90a", ("out", "x", "w")),
        ("dense_gemm_bf16_gfx90a_prewarm", ("w", "n")),
        ("dense_gemm_bf16_gfx90a_stats", ("->", "int[]")),
    ):
        schema = " ".join(
            str(s) for s in getattr(torch.ops._rocm_C, name)._schemas.values()
        )
        for token in tokens:
            assert token in schema, (name, token, schema)
    print("op schemas OK (W4A8 MoE + path N x3)")

    from vllm import envs
    from vllm.model_executor.layers import utils as layers_utils

    routed = layers_utils._PATH_N_SHAPES
    assert routed == PATH_N_SHAPES, (sorted(routed), sorted(PATH_N_SHAPES))
    for excluded in PATH_N_EXCLUDED:
        assert excluded not in routed, f"{excluded} must NOT be routed"
    band = (layers_utils._PATH_N_MIN_TOKENS, layers_utils._PATH_N_MAX_TOKENS)
    assert band == (6, 8), band
    print(f"routing table OK: {len(routed)} shapes, band 6..8, exclusions absent")

    from vllm.models.qwen4_exp.amd.ops import hc_ar

    assert hasattr(hc_ar, "_hc_combine_norm_ar_kernel"), "fused seam kernel absent"
    assert callable(hc_ar.hc_combine_norm_ar), "fused seam entry point absent"
    from vllm.model_executor.kernels.mhc import fused_seam  # noqa: F401

    print("hc-ar fused seam OK (Triton kernel + entry point + fused_seam module)")

    from vllm.kernels.triton.fused_sigmoid_gate_mul import (
        _fused_rowgate_sigmoid_mul_kernel,  # noqa: F401
        fused_rowgate_sigmoid_mul,
    )

    assert callable(fused_rowgate_sigmoid_mul)
    assert envs.VLLM_ROWGATE_FUSION is True, "the row-gate fusion must default ON"
    print("row-gate fusion OK (kernel + entry point, VLLM_ROWGATE_FUSION default 1)")

    from vllm.model_executor.models import registry

    assert "Qwen4MoeForConditionalGeneration" in registry.ModelRegistry.models
    from vllm.tool_parsers.qwen4_engine_tool_parser import (  # noqa: F401
        Qwen4EngineToolParser,
    )

    print("qwen4 OK (model in the registry, tool parser importable)")

    # A fact, not an assertion: the tree carries `utils/numa_wrapper.sh` and
    # `numa_utils.py` resolves it, but upstream's `package_data` does not ship
    # it, so `--numa-bind` would fail here. Nothing in the production flag set
    # asks for it.
    numa = pkg / "utils/numa_wrapper.sh"
    facts["numa_wrapper_packaged"] = numa.is_file()
    print(
        "numa_wrapper packaged:",
        "yes" if numa.is_file() else "NO (--numa-bind unusable)",
    )

    # the Rust frontend, resolved the way the server resolves it, in a child
    # process so `VLLM_USE_RUST_FRONTEND` is read as the server reads it
    env = dict(os.environ, VLLM_USE_RUST_FRONTEND="1")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from vllm import envs; print(envs._resolve_rust_cli_path())",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"envs._resolve_rust_cli_path failed:\n{proc.stderr}"
    rust = proc.stdout.strip().splitlines()[-1]
    assert rust == str(pkg / "vllm-rs"), (rust, str(pkg / "vllm-rs"))
    version_proc = subprocess.run([rust, "--version"], capture_output=True, text=True)
    assert version_proc.returncode == 0, (version_proc.returncode, version_proc.stderr)
    print(f"rust frontend OK: {rust} -> {version_proc.stdout.strip()}")
    facts["rust_frontend"] = version_proc.stdout.strip()
    return facts


# ---------------------------------------------------------------------------
# stub
# ---------------------------------------------------------------------------
def stub() -> dict:
    facts: dict = {}
    import nixl
    import nixl._api  # noqa: F401
    import nixl._bindings  # noqa: F401
    import nixl_rocm

    facts["nixl_file"] = nixl.__file__
    facts["nixl_rocm_file"] = nixl_rocm.__file__
    assert pathlib.Path(nixl.__file__).parent.parent == SITE, (
        nixl.__file__,
        "the stub must be the image's package, not a stray on sys.path",
    )
    facts["reexport_identity"] = nixl.nixl_agent is nixl_rocm.nixl_agent
    assert facts["reexport_identity"], "nixl.nixl_agent is not nixl_rocm.nixl_agent"
    # the alias must be the package's own submodule, not a second copy
    assert nixl._api is nixl_rocm._api, "nixl._api is not nixl_rocm._api"
    assert nixl._bindings is nixl_rocm._bindings, "nixl._bindings is not the package's"
    print(f"nixl stub OK: {nixl.__file__} -> {nixl_rocm.__file__}, re-exported, not copied")
    return facts


# ---------------------------------------------------------------------------
# runtime
# ---------------------------------------------------------------------------
def rocr(expected_sha256: str) -> dict:
    facts: dict = {"expected_sha256": expected_sha256}
    for name, path in ROCR_COPIES.items():
        assert path.is_file(), f"{name}: {path} is missing"
        data = path.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        facts[f"{name}_sha256"] = got
        assert got == expected_sha256, f"{name}: {got} != the pinned {expected_sha256}"
        assert NAMED_SOCKET in data, f"{name}: no `/dev/shm/xhsa%i`, the patch is absent"
        assert BUILD_ID in data, f"{name}: build id is not the pinned commit's"
        assert SIGNAL_NAME in data, f"{name}: hsa_amd_signal_create_v2 is not there"
        nm = subprocess.run(
            ["nm", "-D", "--defined-only", str(path)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert SIGNAL_EXPORTED in nm, f"{name}: not exported under ROCR_1"
        exported = nm.splitlines()
        facts[f"{name}_symbols"] = len(exported)
        assert len(exported) == EXPORTED_SYMBOLS, (
            name,
            len(exported),
            EXPORTED_SYMBOLS,
        )
        print(f"rocr runtime OK ({name}): sha256 {got[:12]}, named socket, 283 symbols")
    # the same file under both names, which is what "both copies" means
    assert facts["devel_sha256"] == facts["core_sha256"]
    return facts


# ---------------------------------------------------------------------------
# mooncake
# ---------------------------------------------------------------------------
def mooncake(expected_sha256: str) -> dict:
    facts: dict = {"expected_sha256": expected_sha256}

    # Exactly one `engine*.so`: the wheel we install has the SAME distribution
    # name and version as the PyPI one the base carries, so a pip that decided
    # the requirement was already satisfied leaves the stock library in place
    # and everything else here still reads plausible. One file, or nothing is
    # proven.
    engines = sorted(MOONCAKE_DIR.glob("engine*.so"))
    facts["engine_copies"] = [str(p) for p in engines]
    assert engines == [MOONCAKE_ENGINE_SO], (
        "expected exactly one mooncake/engine.so, found",
        [str(p) for p in engines],
    )

    data = MOONCAKE_ENGINE_SO.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    facts["engine_so_sha256"] = got
    facts["engine_so_bytes"] = len(data)
    assert len(data) == MOONCAKE_ENGINE_SO_BYTES, (len(data), MOONCAKE_ENGINE_SO_BYTES)
    assert got == expected_sha256, f"engine.so {got} != the pinned {expected_sha256}"
    assert MOONCAKE_SHARED_SHM_MARKER in data, (
        "no MC_HIP_SHARED_SHM_IPC: the shared-/dev/shm patch is absent, so a P/D "
        "pair in two pods falls back to TCP"
    )
    assert MOONCAKE_REFUSAL_MARKER in data, (
        "no 'refusing to register non-device memory': the allocation-base patch "
        "is absent, so a KV copy out of a sub-buffer lands at the wrong GPU "
        "address while reporting success"
    )

    # `SUPPORT_HIP` is a compile-time constant of the extension, so this reads
    # the binary that got imported -- not an environment variable, and not the
    # presence of a file. `SUPPORT_MULTI_PROTOCOL` is what makes the locality
    # gate exist at all (`multi_transport.cpp`'s transport selection only runs
    # on that path), so a wheel without it would make patch 2 a no-op.
    import mooncake as mooncake_pkg
    from mooncake import engine

    facts["mooncake_file"] = mooncake_pkg.__file__
    assert pathlib.Path(mooncake_pkg.__file__).parent == MOONCAKE_DIR, (
        mooncake_pkg.__file__,
        "the imported mooncake is not the image's package",
    )
    facts["support_hip"] = bool(getattr(engine, "SUPPORT_HIP", False))
    facts["support_multi_protocol"] = bool(
        getattr(engine, "SUPPORT_MULTI_PROTOCOL", False)
    )
    assert facts["support_hip"], "mooncake.engine reports SUPPORT_HIP=False"
    assert facts["support_multi_protocol"], (
        "mooncake.engine reports SUPPORT_MULTI_PROTOCOL=False: the transport "
        "selection the shared-/dev/shm opt-in lives in is not compiled in"
    )

    # The installed distribution is the ROCm variant at the pinned version, and
    # it is the distribution the file above belongs to: a stray `mooncake/`
    # directory on `sys.path` would satisfy the import while pip's copy stays
    # untouched.
    dist_version = md.version("mooncake-transfer-engine-rocm")
    facts["dist_version"] = dist_version
    assert dist_version == "0.3.14", dist_version
    assert not _has("mooncake-transfer-engine"), (
        "the CUDA `mooncake-transfer-engine` distribution is installed beside the "
        "ROCm one; both ship `mooncake/engine.so`"
    )

    print(
        f"mooncake HIP transport OK: sha256 {got[:12]}, 6102649 bytes, "
        "allocation-base + shared-/dev/shm patches present, SUPPORT_HIP=True"
    )
    return facts


# ---------------------------------------------------------------------------
# census
# ---------------------------------------------------------------------------
def census(manifest: pathlib.Path | None) -> dict:
    facts: dict = {
        "python": sys.version.split()[0],
        "vllm_dist_version": md.version("vllm"),
    }
    facts.update(identity(None, manifest))
    facts.update(stub())
    # the mooncake transport is recorded, not asserted here: the census has to
    # describe an image whose transport may differ from the pinned one (that is
    # what it is for), and `mooncake` above is the gate that refuses one.
    mooncake_present = MOONCAKE_ENGINE_SO.is_file()
    facts["mooncake_engine_so_present"] = mooncake_present
    facts["mooncake_engine_so_sha256"] = (
        hashlib.sha256(MOONCAKE_ENGINE_SO.read_bytes()).hexdigest()
        if mooncake_present
        else "ABSENT"
    )
    facts["mooncake_engines"] = sorted(
        str(p.name) for p in MOONCAKE_DIR.glob("engine*.so")
    )
    # the census cannot assert a sha, it records the ones it finds
    for name, path in ROCR_COPIES.items():
        data = path.read_bytes() if path.is_file() else b""
        facts[f"rocr_{name}_sha256"] = hashlib.sha256(data).hexdigest()
        facts[f"rocr_{name}_named_socket"] = NAMED_SOCKET in data
        facts[f"rocr_{name}_build_id"] = (
            next(
                (
                    line.decode(errors="replace").strip()
                    for line in data.split(b"\x00")
                    if line.startswith(b"ROCR BUILD ID")
                ),
                "ABSENT",
            )
        )
    dists = sorted(
        d.metadata["Name"].lower() for d in md.distributions() if d.metadata["Name"]
    )
    facts["dist_count"] = len(dists)
    # The names alone cannot see a wheel that resolved to another patch release
    # (`transformers>=5.16.1,<5.26.0` is a range, and pip takes the newest in it);
    # these are the ones the recipe pins or reasons about.
    facts["dist_versions"] = {}
    for name in (
        "vllm",
        "torch",
        "transformers",
        "orjson",
        "tilelang",
        "apache-tvm-ffi",
        "numpy",
        "triton",
        "nixl-rocm",
        "mooncake-transfer-engine-rocm",
    ):
        facts["dist_versions"][name] = md.version(name) if _has(name) else "ABSENT"
    facts["dist_hash"] = hashlib.sha256(("\n".join(dists)).encode()).hexdigest()
    for tool in ("ffmpeg", "numactl"):
        found = subprocess.run(["sh", "-c", f"command -v {tool}"], capture_output=True, text=True)
        facts[f"has_{tool}"] = found.returncode == 0
    return facts


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else ""
    if mode == "identity":
        version = argv[2] if len(argv) > 2 else None
        manifest = pathlib.Path(argv[3]) if len(argv) > 3 else None
        facts = identity(version, manifest)
        print("IDENTITY PASS:", facts["vllm_version"])
        return 0
    if mode == "stub":
        stub()
        print("STUB PASS")
        return 0
    if mode == "rocr":
        rocr(argv[2])
        print("ROCR PASS")
        return 0
    if mode == "mooncake":
        mooncake(argv[2])
        print("MOONCAKE PASS")
        return 0
    if mode == "all":
        identity(argv[2], pathlib.Path(argv[3]))
        stub()
        rocr(argv[4])
        mooncake(argv[5])
        print("IMAGE PASS:", argv[2])
        return 0
    if mode == "census":
        # stdout carries the JSON and nothing else: the probes below print their
        # own progress, and a census that mixes prose into its JSON is a file
        # `compare_census.py` cannot read (it did, until this redirect).
        manifest = pathlib.Path(argv[2]) if len(argv) > 2 else None
        with contextlib.redirect_stdout(sys.stderr):
            facts = census(manifest)
        print(json.dumps(facts, indent=1, sort_keys=True))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
