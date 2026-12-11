"""Identity gate for a served path-N session (in-pod, real GPU).

Everything here is read from the INSTALLED package and the live extension, so a
wheel that carries the code without the op (or the op without the routing table)
fails here rather than in a perf number nobody can attribute.
"""

import importlib.metadata as m

import torch
import vllm
import vllm._rocm_C  # noqa: F401  (lazy upstream: this import registers ops)

from vllm import envs
from vllm.model_executor.layers import utils as layers_utils
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx90a

print("vllm", vllm.__version__)
print("dist: vllm", m.version("vllm"), "| orjson", m.version("orjson"))
print("platform", current_platform.device_name, "on_gfx90a", on_gfx90a())

for name in ("dense_gemm_bf16_gfx90a", "dense_gemm_bf16_gfx90a_prewarm"):
    print(name, torch.ops._rocm_C.__getattr__(name)._schemas)
print("stats", torch.ops._rocm_C.dense_gemm_bf16_gfx90a_stats._schemas)

print("routed shapes", len(layers_utils._PATH_N_SHAPES), sorted(layers_utils._PATH_N_SHAPES))
print(
    "band",
    layers_utils._PATH_N_MIN_TOKENS,
    "..",
    layers_utils._PATH_N_MAX_TOKENS,
)
print("switch default", envs.VLLM_ROCM_DENSE_GEMM_PATH_N)
print(
    "baseline flag",
    envs.VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION,
)
print("stats before any call", torch.ops._rocm_C.dense_gemm_bf16_gfx90a_stats())
