# SPDX-License-Identifier: Apache-2.0
"""`nixl`, for an image whose ROCm wheels install NIXL's python package as
`nixl_rocm`.

WHY THIS MODULE EXISTS
----------------------
The CUDA wheels of NIXL install `nixl`; the ROCm ones install `nixl_rocm`. vLLM
does not care — on ROCm it looks the name up itself
(`vllm/distributed/nixl_utils.py`, `_get_nixl_package_name()`), so a ROCm engine
runs NixlConnector fine with no top-level `nixl` on disk. Measured in
`v0.35.0-c35e338b18-justai5`: `import nixl_rocm` OK, `import nixl` →
ModuleNotFoundError.

Everything else in the cluster DOES care:

  * KServe's stock prefill and decode templates inject `--kv-transfer-config`
    only when `python -c "import nixl"` succeeds, and otherwise print exactly one
    line — "P/D KV transfer stays disabled" — and boot a pair that transfers
    nothing while answering HTTP 200 on every request.
  * a third-party connector written against the CUDA layout imports `nixl._api`
    / `nixl._bindings`.

This module is the whole fix: re-export the installed package under the name the
rest of the world expects. It carries no code of its own and cannot drift from
`nixl_rocm` — `__all__` and the submodule aliases are the package's own.
"""
from nixl_rocm import *  # noqa: F403
from nixl_rocm import __all__ as __all__  # noqa: F401

# `import nixl._api` / `nixl._bindings`, the names CUDA-layout code uses.
import sys as _sys

from nixl_rocm import _api as _api
from nixl_rocm import _bindings as _bindings

_sys.modules[__name__ + "._api"] = _api
_sys.modules[__name__ + "._bindings"] = _bindings
