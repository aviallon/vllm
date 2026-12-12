"""In-pod overrides for the small-M diagnosis (LABELED instruments, not fixes).

Imported automatically by every Python process in the pod through PYTHONPATH —
the only way to reach the SPAWNED worker processes, which is where the model
runs. Nothing is imported here; a meta-path hook patches a module *when vLLM
itself imports it*, so no cycle can form and a pod with the file on its
PYTHONPATH and no switch set behaves exactly like the stock image.

VLLM_DBG_MOE_CHUNK4=1
    The W4A8 seam runs its GEMV band only for M <= 4 rows, so a decode step of
    5..8 sequences replaces BOTH GEMMs with a different pipeline. This slices
    the routed-expert call into <= 4-row chunks — exact, because the rows of
    this op are independent (each token routes on its own and accumulates into
    its own output row) — so the seam computes the same arithmetic in the band
    that is known good, at the cost of more launches.

VLLM_DBG_QSA_ROWLOOP=1
    The Qwen4 sparse attention picks its split-K degree from
    `base_programs = rows * kv_heads`: 64 splits while that stays <= 8 (i.e.
    rows <= 4), 32 above. This calls it one row at a time past 4 rows, which
    pins the split count at 64 for every row count. Rows are independent
    sequences, so the slicing is exact.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

MOE_MODULE = "vllm.model_executor.layers.fused_moe.experts.w4a8_hip_gfx90a_moe"
QSA_MODULE = "vllm.models.qwen4_exp.amd.ops.qsa"


def _patch_moe_chunk4(module) -> None:
    cls = getattr(module, "Gfx90aW4A8Int8Experts", None)
    if cls is None:
        print("[degen-dbg] moe chunk4: class not found", flush=True)
        return
    orig = cls.apply
    if getattr(orig, "_degen_chunk4", False):
        return
    state = {"chunked": 0}

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, *a, **kw):
        m = hidden_states.shape[0]
        if m <= 4:
            return orig(
                self, output, hidden_states, w1, w2, topk_weights, topk_ids, *a, **kw
            )
        state["chunked"] += 1
        if state["chunked"] == 1:
            print(f"[degen-dbg] moe chunk4 ACTIVE: first chunked call at M={m}", flush=True)
        for s in range(0, m, 4):
            e = min(s + 4, m)
            orig(
                self,
                output[s:e],
                hidden_states[s:e],
                w1,
                w2,
                topk_weights[s:e],
                topk_ids[s:e],
                *a,
                **kw,
            )
        return None

    apply._degen_chunk4 = True  # type: ignore[attr-defined]
    cls.apply = apply
    print("[degen-dbg] moe chunk4 armed", flush=True)


def _patch_qsa_rowloop(module) -> None:
    orig = getattr(module, "qsa_sparse_paged_attention", None)
    if orig is None:
        print("[degen-dbg] qsa rowloop: function not found", flush=True)
        return
    if getattr(orig, "_degen_rowloop", False):
        return
    state = {"calls": 0}

    def patched(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None):
        rows = q.shape[0]
        if rows <= 4:
            return orig(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)
        import torch

        if out is None:
            out = torch.empty_like(q)
        state["calls"] += 1
        if state["calls"] == 1:
            print(f"[degen-dbg] qsa rowloop ACTIVE: first looped call at rows={rows}", flush=True)
        for i in range(rows):
            orig(
                q[i : i + 1],
                k_cache,
                v_cache,
                logical_indices[i : i + 1],
                block_table,
                token_to_req[i : i + 1],
                out[i : i + 1],
            )
        return out

    patched._degen_rowloop = True  # type: ignore[attr-defined]
    module.qsa_sparse_paged_attention = patched
    print("[degen-dbg] qsa rowloop armed", flush=True)


_SWITCHES = {
    "VLLM_DBG_MOE_CHUNK4": (MOE_MODULE, _patch_moe_chunk4),
    "VLLM_DBG_QSA_ROWLOOP": (QSA_MODULE, _patch_qsa_rowloop),
}
_ARMED = {n: v for n, v in _SWITCHES.items() if os.environ.get(n, "0") == "1"}
_TARGETS = {target for _, (target, _) in _ARMED.items()}


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Patch a module right after vLLM imports it, without importing it here."""

    def find_spec(self, name, path=None, target=None):
        if name not in _TARGETS:
            return None
        sys.meta_path.remove(self)  # no recursion while resolving the real spec
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            print(f"[degen-dbg] {name} not resolvable", flush=True)
            return None
        real_exec = spec.loader.exec_module

        def exec_module(mod):
            real_exec(mod)
            for var, (target_name, fn) in _ARMED.items():
                if target_name != name:
                    continue
                try:
                    fn(mod)
                except Exception as e:  # noqa: BLE001 -- a silent instrument is worse
                    print(f"[degen-dbg] {var} FAILED: {type(e).__name__}: {e}", flush=True)

        spec.loader.exec_module = exec_module
        return spec


if _ARMED:
    sys.meta_path.insert(0, _PatchOnImport())
    print(f"[degen-dbg] armed: {sorted(_ARMED)}", flush=True)
