# The gfx90a plugin — where our specialisations live

`vllm-gfx90a-plugin` (module `vllm_gfx90a_plugin`) is an **out-of-tree** Python
package that registers our gfx90a code through mechanisms vLLM already has. It
is *not* in this tree: nothing here imports it, and with it absent every
behaviour below is unchanged — except the one contract change in §3.

Protocol: `~/Programing/INTEGRATION-PROTOCOL.md`, §4 (§4.4 for the decision
order this document applies). Package repository:
`https://git.justai.co/Antoine-VIALLON/vllm-gfx90a-plugin`.

## 1. Group

`vllm.general_plugins` (`vllm/plugins/__init__.py:18`, entry point loaded by
`load_general_plugins()` at `:77`), not `vllm.platform_plugins`. A plugin only
registers classes here, and the general group is loaded before a model is built,
which is the whole requirement. The platform group would put a `Platform`
subclass in the resolution path for a concern that is not a platform, and
`Platform.get_moe_backends` is a classmethod on the in-tree class anyway.

## 2. Candidates and the mechanism each one uses

| # | candidate | mechanism (file:line) | tree lines it needs |
|---|---|---|---|
| 1 | low-M fp32 router GEMV (`GateLinear`) | `PluggableLayer.register_oot`, `vllm/model_executor/custom_op.py:83` on `GateLinear`, `vllm/model_executor/layers/fused_moe/router/gate_linear.py:25` | **none** — deleted |
| 1b | AITER's routing top-k, kept off on gfx90a | `register_oot_aiter_gate` (`vllm/_aiter_ops.py:2559`), read by `rocm_aiter_ops.is_topk_routing_enabled` | the hook (~20 lines, no device named) |
| 2 | W4A8 int8 MoE experts | `Platform.get_moe_backends` + the `register_oot_moe_backend` hook (`vllm/platforms/interface.py:45`) | the hook (merged on `gfx90a`); blocked by the quant method's weight contract |
| 5 | Inductor fusion kit | `inductor_passes` (`vllm/config/compilation.py:753`) | none for the files, but it cannot order or veto a pass |

## 3. Candidate ① has left the tree

`gate_linear.py` and `rocm_fp32_router_gemm.py` are byte-identical to
`upstream/main` (`git diff --stat upstream/main -- <those two files>` is empty),
and the probe that registered the custom op
(`rocm_fp32_gemv_router_dispatch`), its tests and their gfx90a cases went with
them (+37/−682 over four files). The next merge has nothing to resolve there.

What that costs, said plainly: **the plugin is now required for the gfx90a
router fast path.** Without it, `GateLinear` serves the router through its own
`torch.mm` tier — same logits, one GEMM where our kernel was. Correctness does
not depend on the plugin; the decode router's kernel does.

The plugin's `Gfx90aGateLinear` reads upstream attributes only (`has_bias`,
`is_unquantized`, `out_dtype`, `input_size`, `output_size`, `weight`), never an
attribute this tree used to add, which is what made the deletion possible
without touching the package. Its eligibility holds **no batch-dependent
condition**: vLLM's `torch.compile` integration drops Dynamo guards, so a
Python branch on `x.shape[0]` would freeze at the first trace and a prefill
trace would leave the kernel unreachable for decode, silently. The token cap
lives inside the custom op, where Dynamo cannot see it.

## 3b. Candidate ①b has left the tree too

The two **other** router files that pinned gfx90a to vLLM's own `topk_softmax`
instead of AITER's — `fused_topk_router.py` and
`aiter_shared_routed_fused_moe_router.py` — name no device any more. The choice
is function-level, which `register_oot` (a class mechanism) cannot carry, so the
tree grew one gate: `register_oot_aiter_gate` collects them, and
`rocm_aiter_ops.is_topk_routing_enabled` composes the gate with the existing
fused-MoE check. Both router files ask that one predicate; the plugin closes it
for gfx90a and for nothing else. No gate registered, every launch unchanged.

What that costs, said plainly: **without the plugin, gfx90a routing follows
`upstream/main` — AITER takes the launch.** That is a behaviour change against
this branch before ①b: `csrc/moe/topk_softmax_kernels.cu`'s `selectTopkRow` port
(W3: −32 % router time, +3.2 % at c = 1, bit-identical) would stop running
without a message.

## 4. Measured on MI210, 2026-12-14

`vllm-gfx90a-plugin/evidence/` holds the sessions and their raw logs.

* **numerics** — the plugin reproduces the digests the in-tree path produced
  (18/18 cells, 2 shapes × M ∈ {1..8, 16}), and the top-k expert set is equal in
  all 18. The plugin's kernel is bit-identical to the removed in-tree kernel on
  both tuned shapes at M=1..8.
* **census** (`rocprofv3 --kernel-trace`, layer-level, M=4, no batching):
  image tree without the plugin names `_rocm_fp32_router_gemm_kernel` (2 launches,
  0 of ours); plugin-only tree with the plugin names `_gfx90a_router_gemv_kernel`
  (2 launches, 0 of the in-tree one); plugin-only tree *without* the plugin names
  neither — it runs `torch.mm`.
* **router path cost** — plugin vs the `torch.mm` fallback: **−62 % to −70 %** at
  M≥2, −3 % at M=1, on the tuned shapes.
* **served A/B** (`aiperf`, c=1, c=8, c=64 and prefill 16k, 2 passes per cell,
  TP1): every cell within **2 %** of the image tree's own path — c=1 +0.28 %,
  c=8 +0.43 %, c=64 −1.30 %, prefill steady +0.96 %. That is a non-regression
  of the **rest of the step**: §5 explains why it cannot be more than that.

## 5. Two findings this milestone did not fix

1. **The router fast path does not run on the deployed model.** `Qwen4-35B-A3B`
   is `(hidden 2048, 256 experts)`; the tuned pairs are `(3072,256)`, `(4096,8)`,
   `(4096,192)`, `(5120,384)`, `(6144,128)`, `(6144,256)`. Measured:
   `dispatch_calls_delta=0` there, in both arms. Any served A/B on that model
   measures the rest of the step, not the router.
2. **Tier 4b never read `VLLM_BATCH_INVARIANT`**, while `GateLinear`'s docstring
   (upstream's, correct before 4b existed) says the flag disables tiers 1-5. The
   plugin follows the code — the code primes — and says so in
   `vllm_gfx90a_plugin/gate_linear.py`. Nothing in this tree changed behaviour:
   the claim lived in our hunk and left with it.
3. **The plugin's INFO line is not a load indicator.** The first
   `load_general_plugins()` runs inside `EngineArgs.add_cli_args`, before logging
   is configured, so a plugin can be loaded and silent. Check
   `op_registry_oot` instead.
4. **A dedicated CPU cpuset needs a Guaranteed pod.** Every harness session that
   pinned clocks (the clock-lock sidecar asks 50m/500m) is `Burstable`, and with
   `cpuManagerPolicy=static` that means shared CPUs — measured on this node.

A plugin whose class silently stops matching an upstream refactor is not an
error in vLLM (the parent would just be instantiated again), so the package
keeps a **canary test** on the upstream surface it relies on: it fails there
instead of going quiet here.
