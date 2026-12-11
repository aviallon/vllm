"""In-pod overrides for the small-M diagnosis (LABELED instrument, not a fix).

Imported automatically by every Python process in the pod through PYTHONPATH —
the only way to reach the SPAWNED worker processes, which is where the model
runs. Nothing is imported here; a meta-path hook patches the module *when vLLM
itself imports it*, so no cycle can form and a pod with the file on its
PYTHONPATH and no switch set behaves exactly like the stock image.

VLLM_DBG_MOE_CHUNK4=1
    The W4A8 seam runs its GEMV band only for M <= 4 rows, so a decode step of
    5..8 sequences replaces BOTH GEMMs with a different pipeline. This slices
    the routed-expert call into <= 4-row chunks — exact, because the rows of
    this op are independent (each token routes on its own and accumulates into
    its own output row) — so the seam computes the same arithmetic in the band
    that is known good, at the cost of more launches. If the text heals, the
    band is the cause; if it does not, the seam is exonerated.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

TARGET = "vllm.model_executor.layers.fused_moe.experts.w4a8_hip_gfx90a_moe"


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


_SWITCHES = {"VLLM_DBG_MOE_CHUNK4": _patch_moe_chunk4}
_ARMED = {name: fn for name, fn in _SWITCHES.items() if os.environ.get(name, "0") == "1"}


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Patch one module right after vLLM imports it, without importing it here."""

    def find_spec(self, name, path=None, target=None):
        if name != TARGET or not _ARMED:
            return None
        sys.meta_path.remove(self)  # no recursion while resolving the real spec
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            print(f"[degen-dbg] {TARGET} not resolvable", flush=True)
            return None
        real_exec = spec.loader.exec_module

        def exec_module(mod):
            real_exec(mod)
            for var, fn in _ARMED.items():
                try:
                    fn(mod)
                except Exception as e:  # noqa: BLE001 -- a silent instrument is worse
                    print(f"[degen-dbg] {var} FAILED: {type(e).__name__}: {e}", flush=True)

        spec.loader.exec_module = exec_module
        return spec


if _ARMED:
    sys.meta_path.insert(0, _PatchOnImport())
    print(f"[degen-dbg] armed: {sorted(_ARMED)}", flush=True)
