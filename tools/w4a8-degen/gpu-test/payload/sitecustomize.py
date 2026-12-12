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
QSA_PREPARE_MODULE = "vllm.models.qwen4_exp.amd.ops.qsa_prepare"
CUSTOM_OPS_MODULE = "vllm._custom_ops"


def _patch_pathn(module) -> None:
    """Measure or relocate path-N's error, without changing its GEMM inputs.

    The reference is the dispatcher itself with its path-N flag temporarily
    cleared, so it includes the exact tgemm/unit-output fallback of this image.
    ``measure`` returns path N and records real router top-8 flips. The other
    modes return either the reference, path N at selected shapes, or the
    reference plus path N's exact bf16 bit deltas rolled/negated. The latter
    preserve the observed delta population, which may include race corruption;
    the synthetic modes are the controlled 1-ULP-only perturbation.
    """
    import json
    from collections import defaultdict

    import torch

    mode = os.environ.get("VLLM_DBG_PATHN_MODE", "measure")
    original = module.dense_gemm_bf16_gfx90a
    if getattr(original, "_degen_pathn_wrapped", False):
        return
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    out_dir = os.environ.get("VLLM_DBG_PATHN_OUT", "/results")
    stats: defaultdict[tuple[int, int], dict[str, float | int]] = defaultdict(
        lambda: defaultdict(int)
    )
    margins: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    seen = set()

    def reference(x, w):
        from vllm import envs
        from vllm.model_executor.layers import utils

        old = envs.VLLM_ROCM_DENSE_GEMM_PATH_N
        envs.VLLM_ROCM_DENSE_GEMM_PATH_N = False
        try:
            return utils.rocm_unquantized_gemm_impl(x, w, None)
        finally:
            envs.VLLM_ROCM_DENSE_GEMM_PATH_N = old

    def selected(shape):
        if mode == "onlyrouter":
            return shape == (256, 2048)
        if mode == "norouter":
            return shape != (256, 2048)
        if mode == "onlyshared":
            return shape in ((1, 2048), (512, 2048), (2048, 256))
        if mode == "noshared":
            return shape not in ((1, 2048), (512, 2048), (2048, 256))
        return True

    def wrapped(x, w):
        nonlocal rank
        rank = torch.accelerator.current_device_index()
        shape = (w.shape[0], w.shape[1])
        synthetic = mode in ("synth", "synthrouter", "synthshared")
        path = None if synthetic else original(x, w)
        ref = reference(x, w)
        use_path = mode not in ("ref", "roll1", "roll17", "neg") and selected(shape)
        if synthetic:
            rb = ref.view(torch.int16).to(torch.int32)
            idx = torch.arange(ref.numel(), device=ref.device, dtype=torch.int32)
            hashed = idx * 1103515245 + 12345
            perturb = (hashed & 8191) == 0
            if mode == "synthrouter":
                perturb &= shape == (256, 2048)
            elif mode == "synthshared":
                perturb &= shape in ((1, 2048), (512, 2048), (2048, 256))
            delta = torch.where(perturb, ((hashed >> 13) & 1) * 2 - 1, 0)
            result = (rb + delta.reshape(rb.shape)).to(torch.int16).view(torch.bfloat16)
        elif mode in ("roll1", "roll17", "neg"):
            assert path is not None
            pb = path.view(torch.int16).to(torch.int32)
            rb = ref.view(torch.int16).to(torch.int32)
            delta = pb - rb
            if mode == "neg":
                delta = -delta
            else:
                offset = 1 if mode == "roll1" else 17
                delta = delta.reshape(-1).roll(offset).reshape(delta.shape)
            result = (rb + delta).to(torch.int16).view(torch.bfloat16)
        else:
            result = path if use_path else ref
        if shape not in seen:
            seen.add(shape)
            stream = torch.cuda.current_stream().cuda_stream
            print(
                f"[degen-dbg] pathn {mode} ACTIVE rank={rank} shape={shape} "
                f"n={x.shape[0]} stream=0x{stream:x}",
                flush=True,
            )
        if mode not in ("measure", "measure_race"):
            return result
        if mode == "measure_race" and shape != (256, 2048):
            # Leave every non-router call unthrottled so auxiliary and main
            # path-N launches can overlap; only the router is synchronized.
            return result

        # Host aggregation is deliberately restricted to the eager measurement
        # arm. The controlled graph arms never synchronize or read the CPU.
        rb = ref.view(torch.int16).to(torch.int32)
        ob = result.view(torch.int16).to(torch.int32)
        different = rb != ob
        s = stats[shape]
        s["calls"] += 1
        s["elements"] += ref.numel()
        s["diff_elements"] += int(different.sum().item())
        s["max_ulp"] = max(s["max_ulp"], int((rb - ob).abs().max().item()))
        absdiff = (ref.float() - result.float()).abs()
        s["max_abs"] = max(s["max_abs"], float(absdiff.max().item()))
        s["abs_gt_1e-6"] += int((absdiff > 1e-6).sum().item())
        s["abs_gt_1e-4"] += int((absdiff > 1e-4).sum().item())
        s["abs_gt_1e-2"] += int((absdiff > 1e-2).sum().item())
        if shape == (256, 2048):
            k = 8
            top_ref = torch.topk(ref, k, dim=-1).indices
            top_out = torch.topk(result, k, dim=-1).indices
            flipped = torch.tensor(
                [set(a.tolist()) != set(b.tolist()) for a, b in zip(top_ref, top_out)],
                device=ref.device,
            )
            vals = torch.sort(ref, dim=-1, descending=True).values
            margin = vals[:, 7] - vals[:, 8]
            margins[shape].extend(margin.float().cpu().tolist())
            s["router_rows"] += ref.shape[0]
            s["router_flip_rows"] += int(flipped.sum().item())
            if s["calls"] % 40 == 0:
                ms = margins[shape]
                rec = {
                    "mode": mode,
                    "rank": rank,
                    "shape": shape,
                    **dict(s),
                    "router_flip_rate": (
                        s["router_flip_rows"] / max(1, s["router_rows"])
                    ),
                    "margin_mean": sum(ms) / len(ms),
                    "margin_min": min(ms),
                    "margin_le_0.001": sum(v <= 0.001 for v in ms),
                    "margin_le_0.004": sum(v <= 0.004 for v in ms),
                    "margin_le_0.016": sum(v <= 0.016 for v in ms),
                    "margin_le_0.0625": sum(v <= 0.0625 for v in ms),
                    "margin_le_0.25": sum(v <= 0.25 for v in ms),
                    "margin_samples": len(ms),
                }
                tmp = os.path.join(out_dir, f"pathn-measure-rank{rank}.tmp")
                final = os.path.join(out_dir, f"pathn-measure-rank{rank}.json")
                with open(tmp, "w") as f:
                    payload = {str(k): dict(v) for k, v in stats.items()}
                    json.dump(payload | {"router": rec}, f, indent=1)
                os.replace(tmp, final)
                print(
                    f"[degen-dbg] ROUTER rank={rank} calls={s['calls']} "
                    f"rows={s['router_rows']} flips={s['router_flip_rows']} "
                    f"rate={rec['router_flip_rate']:.6g} "
                    f"margin_mean={rec['margin_mean']:.5g} "
                    f"margin_min={rec['margin_min']:.5g}",
                    flush=True,
                )
        return result

    wrapped._degen_pathn_wrapped = True  # type: ignore[attr-defined]
    module.dense_gemm_bf16_gfx90a = wrapped
    print(f"[degen-dbg] pathn mode={mode} armed rank={rank}", flush=True)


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


def _patch_qsa_unfused(module) -> None:
    """Force the UNFUSED QSA pre-indexer.

    `supports_fused_pre_indexer` accepts the fused kernel only if
    `num_kv_heads == 1`, and that is the PER-RANK count: 2 kv heads at TP=1,
    1 at TP=2. So the fused prepare (`qwen4_exp_qsa_prepare_with_output`, a
    fork-only fused norm/rope/gate/indexer-state kernel) runs ONLY when the
    engine is tensor-parallel, which is the one structural difference between
    the served TP=1 engine (clean at n = 8) and the served TP=2 engine (0/16
    there). `QSAIndexer` does `from .qsa_prepare import ... supports_fused_pre_indexer`
    at import time, so patching the function on the module it is imported FROM,
    before qsa_indexer is imported, is what reaches it.
    """
    state = {"calls": 0}
    module.supports_fused_pre_indexer = lambda *a, **k: False
    print("[degen-dbg] qsa unfused ARMED: supports_fused_pre_indexer -> False",
          flush=True)


_SWITCHES = {
    "VLLM_DBG_MOE_CHUNK4": (MOE_MODULE, _patch_moe_chunk4),
    "VLLM_DBG_QSA_ROWLOOP": (QSA_MODULE, _patch_qsa_rowloop),
    "VLLM_DBG_QSA_UNFUSED": (QSA_PREPARE_MODULE, _patch_qsa_unfused),
    "VLLM_DBG_PATHN": (CUSTOM_OPS_MODULE, _patch_pathn),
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

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


if _ARMED:
    sys.meta_path.insert(0, _PatchOnImport())
    print(f"[degen-dbg] armed: {sorted(_ARMED)}", flush=True)
