# The gfx90a plugin — where our specialisations live

`vllm-gfx90a-plugin` (module `vllm_gfx90a_plugin`) is an **out-of-tree** Python
package that registers our gfx90a code through mechanisms vLLM already has. It
is *not* in this tree: nothing here imports it, and with it absent every
behaviour below is unchanged.

Protocol: `~/Programing/INTEGRATION-PROTOCOL.md`, §4 (§4.4 for the decision
order this document applies). Repo (local, to be pushed): the package's own git
repository, next to this checkout.

## Group

`vllm.general_plugins` (`vllm/plugins/__init__.py:18`, entry point loaded by
`load_general_plugins()` at `:77`), not `vllm.platform_plugins`. A plugin only
registers classes here, and the general group is loaded before a model is built,
which is the whole requirement. The platform group would put a `Platform`
subclass in the resolution path for a concern that is not a platform, and
`Platform.get_moe_backends` is a classmethod on the in-tree class anyway.

## Candidates and the mechanism each one uses

| # | candidate | mechanism (file:line) | tree lines it needs |
|---|---|---|---|
| 1 | low-M fp32 router GEMV (`GateLinear`) | `PluggableLayer.register_oot`, `vllm/model_executor/custom_op.py:83` on `GateLinear`, `vllm/model_executor/layers/fused_moe/router/gate_linear.py:25` | **none** |
| 2 | W4A8 int8 MoE experts | `Platform.get_moe_backends` + the `register_oot_moe_backend` hook (`vllm/platforms/interface.py:45`) | the hook (merged on `gfx90a`); blocked by the quant method's weight contract |
| 5 | Inductor fusion kit | `inductor_passes` (`vllm/config/compilation.py:753`) | none for the files, but it cannot order or veto a pass |

## Candidate ① — what the plugin carries, and what the tree still carries

`Gfx90aGateLinear` subclasses `GateLinear`, overrides `forward` only, and calls
`super().forward(x)` whenever our kernel does not apply. Its eligibility reads
upstream attributes only (`has_bias`, `is_unquantized`, `out_dtype`,
`input_size`, `output_size`, `weight`), never a gfx90a attribute of this tree,
so the tree's own low-M hunks can be deleted without touching the plugin.

Still in the tree today (the deletion is the next milestone, not this one):
`rocm_fp32_router_gemm.py`'s gfx90a tuning and `gate_linear.py`'s tier 4b
(`+122/−13` and part of `+122` in `git diff upstream/main...HEAD` on the router
directory).

## Verified on MI210, 2026-12-14

Kueue session on `aragorn`, one GPU on NUMA 1, image
`brio/vllm-gfx90a:v0.31.1rc0-d1e03a04e5-justai150@sha256:0904e22ba0…`
(vLLM `0.31.1rc0+6842863e69`, which already carries the tree's tier 4b).

* **numerics** — plugin vs the tree's path: bit-identical in **18/18** cells
  (2 shapes × M ∈ {1..8, 16}); vs an exact fp32 reference, `rel`
  **1.49e-7 – 3.69e-7** at M≤8 and **1.17e-6 – 1.24e-6** at M=16; top-k expert
  set equal in **18/18**. The M=16 cell is the one that would fail if the
  token cap were a Python branch in `forward` instead of a guard inside the op.
* **census** — plugin arm launches `_gfx90a_router_gemv_kernel.kd`, the tree's
  `_rocm_fp32_router_gemm_kernel` is absent; neutral arm the reverse.
* **neutrality** — neutral arm instantiates `GateLinear`, launches the tree's
  kernel, and its per-`(shape, M)` output SHA-256 equals the plugin arm's.

A plugin whose class silently stops matching an upstream refactor is not an
error in vLLM (the parent would just be instantiated again), so the package
keeps a **canary test** on the upstream surface it relies on: it fails there
instead of going quiet here.

One divergence found and not resolved here: this file's docstring says
`VLLM_BATCH_INVARIANT` disables tiers 1-5, but tier 4b's eligibility
(`_rocm_fp32_gemv_weight_eligible`) does not read the flag while tiers 1, 3, 4
and 5 do. The plugin matches the code rather than the docstring, because "same
served path" was the requirement; the tree has not been changed.
