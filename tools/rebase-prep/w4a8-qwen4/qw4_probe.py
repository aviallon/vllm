#!/usr/bin/env python3
"""The W4A8 runtime probes, in their own module.

Runs inside each vLLM worker via collective_rpc (the session sets
PYTHONPATH=/work so this module is importable there: a callable pickled from
__main__ cannot be unpickled in a spawned worker whose __main__ is vLLM's own
entrypoint).

Two things are read from the constructed model, both being what the KERNEL
consumes rather than what the checkpoint said:

* `experts.w1_scale` / `w2_scale` — the fp32 group scales the CT method
  installed. The w13 ones are the SCALE-INSTALL landmine: they must be the
  checkpoint scales permuted into the kernel's interleaved physical row order.
* raw bytes of `w13_weight_packed` / `w2_weight_packed` — the packed uint8 the
  HIP kernel decodes as `(nib ^ 8) - 8`, in the same row order. A few bytes are
  enough to prove the nibble convention and the permutation on the live tensor.

The experts object is not an nn.Module (it hangs off the layer's MoE kernel),
so accessor paths are tried and reported instead of assumed.
"""

from __future__ import annotations

GROUP = 128
SRC_ROWS = [0, 1, 2, 3, 6, 7]  # physical rows sampled (gate 0..3, up 0..3)
PROBE_EXPERTS = [0, 17]
PROBE_BYTES = 8  # packed bytes sampled per row (16 codes)


def _kernel_of(mod):
    """(label, moe_kernel) for the layer, first path that resolves."""
    for label, qm in (("layer.quant_method", getattr(mod, "quant_method", None)),):
        kernel = getattr(qm, "moe_kernel", None)
        if kernel is not None:
            return label, kernel
    kernel = getattr(mod, "moe_kernel", None)
    return ("layer", kernel) if kernel is not None else (None, None)


def probe_worker(self):  # noqa: ANN001 - `self` is the vLLM worker
    """Inspect the constructed MoE layers in THIS worker process."""
    out = {
        "rank": getattr(self, "rank", None),
        "tp_rank": getattr(self, "tp_rank", None),
        "tp_size": getattr(self, "tp_size", None),
        "n_moe_layers": 0,
        "entry": None,
        "errors": [],
    }
    try:
        model = getattr(getattr(self, "model_runner", None), "model", None)
        if model is None:
            model = getattr(self, "model", None)
        from vllm.model_executor.layers.fused_moe.routed_experts import (
            RoutedExperts,
        )

        for name, mod in model.named_modules():
            if not isinstance(mod, RoutedExperts):
                continue
            out["n_moe_layers"] += 1
            if out["entry"] is None:
                out["entry"] = _inspect(name, mod)
    except Exception as exc:  # noqa: BLE001 - a probe must never die
        out["errors"].append(f"{type(exc).__name__}: {exc}")
    return out


def _inspect(name, mod):
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        W4A8Int8MoeBackend,
    )

    entry = {
        "module": name,
        "layer_cls": type(mod).__name__,
        "quant_method_cls": type(getattr(mod, "quant_method", None)).__name__,
    }
    qm = getattr(mod, "quant_method", None)
    entry["backend_platform"] = str(getattr(qm, "_platform_backend", None))
    entry["backend"] = str(getattr(qm, "backend", None))
    entry["group_size"] = getattr(qm, "group_size", None)
    entry["is_gfx90a_hip"] = entry["backend_platform"] == str(
        W4A8Int8MoeBackend.GFX90A_HIP
    ) or entry["backend"] == str(W4A8Int8MoeBackend.GFX90A_HIP)
    label, kernel = _kernel_of(mod)
    entry["kernel_path"] = label
    experts = getattr(kernel, "fused_experts", None)
    if experts is None:
        entry["error"] = "no fused_experts on the layer's moe_kernel"
        return entry
    entry["experts_cls"] = type(experts).__name__
    for attr in ("w1_scale", "w2_scale"):
        try:
            s = getattr(experts, attr)
        except Exception as exc:  # noqa: BLE001
            entry[f"{attr}_error"] = f"{type(exc).__name__}: {exc}"
            continue
        if s is None:
            entry[f"{attr}_error"] = "None"
            continue
        entry[f"{attr}_dtype"] = str(s.dtype)
        entry[f"{attr}_shape"] = list(s.shape)
        entry[f"{attr}_device"] = str(s.device)
        for e in PROBE_EXPERTS:
            if e < s.shape[0]:
                entry[f"{attr}_e{e}"] = s[e].detach().float().cpu()[SRC_ROWS].tolist()
    # raw packed bytes: the kernel decodes these as (nib ^ 8) - 8
    for attr in ("w13_weight_packed", "w2_weight_packed"):
        p = getattr(mod, attr, None)
        if p is None or p.numel() == 0:
            entry[f"{attr}_error"] = "absent"
            continue
        entry[f"{attr}_dtype"] = str(p.dtype)
        entry[f"{attr}_shape"] = list(p.shape)
        rows = min(SRC_ROWS) + len(SRC_ROWS)
        if p.shape[1] < rows or p.shape[2] < PROBE_BYTES:
            entry[f"{attr}_error"] = f"shape {list(p.shape)} too small"
            continue
        sel = p[PROBE_EXPERTS[0], SRC_ROWS, :PROBE_BYTES].detach().cpu().numpy()
        entry[f"{attr}_bytes_e{PROBE_EXPERTS[0]}"] = sel.astype("u1").tobytes().hex()
    return entry
