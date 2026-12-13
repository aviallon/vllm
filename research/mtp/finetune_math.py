#!/usr/bin/env python3
"""Break-even acceptance and training cost for a Qwen4-35B-A3B MTP head.

Every input is either read from the checkpoint's config (hf_mtp_census) or is a
measured number quoted with its source in REPORT-FINETUNE.md. Runs with plain
python3, no deps: `python3 research/mtp/finetune_math.py`.
"""

from __future__ import annotations

import json

# ---- target (Qwen4-35B-A3B / Qwen3.5-35B-A3B), text_config ----------------
H = 2048          # hidden_size
HC = 4            # hc_count (multi-stream branches the drafter consumes)
E = 256           # num_experts
TOPK = 8
MOE_I = 512       # moe_intermediate_size
SH_I = 512        # shared_expert_intermediate_size
QH, KVH, HD = 16, 2, 256
VOCAB = 248320
LAYERS = 40
ACTIVE_BACKBONE = 3.0e9

# ---- measured serving numbers (research/mtp/REPORT.md, brief) --------------
T_STEP_C1 = 10.17e-3   # s per decode step at c=1 (ITL), the brief's figure
T_C1_REPORT = 9.78e-3  # the same step from REPORT.md §3.2 (102.3 tok/s/user)
T_DRAFT = 7.0e-3       # s per MTP draft step (REPORT.md §3.2, §8)
CTRL_TPS = {1: 102.3, 2: 63.1, 4: 48.4, 8: 52.8, 16: 32.4}   # tok/s/user
ACC_T1 = {1: 0.285, 2: 0.255, 4: 0.285, 8: 0.279, 16: 0.278}
ACC_T0 = {1: 0.410, 8: 0.339}


def head_census() -> dict:
    fc_embed = H * H
    fc_hidden = H * H                      # shared weights, applied to HC branches
    attn = QH * HD * H + 2 * KVH * HD * H + H * QH * HD
    indexer = 4 * 128 * H + 2 * 128 * H    # indexer q + k/v (approx, see report)
    gate = E * H
    shared = 2 * SH_I * H + MOE_I * H
    per_expert = 2 * MOE_I * H + H * MOE_I
    experts = E * per_expert
    hc_mixer = 2 * HC * H * 256            # hc_lowrank = 256, down + up, per branch
    packed = fc_embed + fc_hidden + attn + indexer + gate + shared + experts + hc_mixer
    active = (fc_embed + fc_hidden + attn + indexer + gate + shared + hc_mixer
              + TOPK * per_expert)
    lm_head = VOCAB * H
    # FLOPs per trained token (frozen shared LM head: no weight gradient)
    fwd = 2 * active + 2 * lm_head
    bwd = 4 * active + 2 * lm_head          # 2x fwd for head params, 1x for dlogits
    return {
        "packed_params": packed,
        "active_params": active,
        "lm_head_params": lm_head,
        "flop_per_token_head_train": fwd + bwd,
        "flop_per_token_head_forward": 2 * active,
    }


def breakeven() -> list[dict]:
    """alpha_min = T_draft / T_step, from (1+alpha)/(T+2*Td) >= 1/T
    with verify(2 rows) == T (verify is memory-bound at these shapes)."""
    rows = []
    for c, tps in CTRL_TPS.items():
        t = 1.0 / tps
        a_min = (t + 2 * T_DRAFT) / t - 1      # = 2*T_draft/t if verify(2)==verify(1)
        # the report's own framing: draft only, verify(2) ~= T -> a_min = T_draft/T
        a_min_simple = T_DRAFT / t
        rows.append({
            "c": c,
            "T_step_ms": round(t * 1e3, 2),
            "alpha_min_draft_only": round(a_min_simple, 3),
            "T_step_ms_verify2": round(t * 1e3, 2),
            "alpha_min_2xdraft": round(a_min, 3),
            "alpha_measured_T1": ACC_T1[c],
            "ratio_need_over_have": round(a_min_simple / ACC_T1[c], 2),
            "tps_with_measured_alpha": round((1 + ACC_T1[c]) / (t + T_DRAFT), 1),
        })
    return rows


def draft_cost_sensitivity() -> list[dict]:
    """alpha_min at c=1/4/8 for a range of draft-step costs, on the brief's
    T_STEP_C1 basis (98.3 tok/s/user at c=1) so that the whole table shares one
    basis; the c>=4 steps are the grid's own measured ones."""
    step = {c: 1.0 / tps for c, tps in CTRL_TPS.items()}
    step[1] = T_STEP_C1
    rows = []
    for td_ms in (7.0, 4.0, 3.0, 2.5, 2.0, 1.0):
        rows.append({
            "T_draft_ms": td_ms,
            **{f"a_min_c{c}": round(td_ms * 1e-3 / step[c], 3) for c in (1, 4, 8)},
            **{f"tps_c{c}_at_0.43": round(1.43 / (step[c] + td_ms * 1e-3), 1)
               for c in (1, 4, 8)},
        })
    for row in rows:
        row["pct_c1_at_0.43"] = round(
            100 * (row["tps_c1_at_0.43"] / (1.0 / T_STEP_C1) - 1), 1)
    return rows


def budget(n_tokens: float, epochs: int) -> dict:
    """(a): cache then train; (b): forward every epoch."""
    c = costs()
    cache_build = c["a_cache_build_MI210"] * n_tokens / 1e9
    head = c["a_head_only_per_epoch_MI210"] * n_tokens / 1e9
    b = c["b_frozen_no_cache_per_epoch_MI210"] * n_tokens / 1e9
    return {
        "tokens": n_tokens,
        "epochs": epochs,
        "cache_TB": round(n_tokens * HC * H * 2 / 1e12, 2),
        "a_MI210_gpu_h": round(cache_build + epochs * head, 1),
        "b_MI210_gpu_h": round(epochs * b, 1),
        "a_wall_h_on_2xMI210": round((cache_build + epochs * head) / 2, 1),
        "a_wall_h_on_8xMI210": round((cache_build + epochs * head) / 8, 1),
    }


def cost(flop_per_token_fwd: float, flop_per_token_bwd: float,
         mfu: float, peak: float, calib: float) -> float:
    """GPU-hours per 1e9 trained tokens."""
    eff = peak * mfu
    return (flop_per_token_fwd + flop_per_token_bwd) * 1e9 / eff / 3600 * calib


def costs() -> dict:
    hc = head_census()
    h100, mi210 = 989e12, 181e12
    mfu, calib = 0.25, 3.0
    backbone_fwd = 2 * ACTIVE_BACKBONE
    backbone_bwd = 4 * ACTIVE_BACKBONE
    out = {}
    out["a_head_only_per_epoch_H100"] = cost(0, hc["flop_per_token_head_train"], mfu, h100, calib)
    out["a_cache_build_H100"] = cost(backbone_fwd, 0, mfu, h100, calib)
    out["b_frozen_no_cache_per_epoch_H100"] = cost(
        backbone_fwd + hc["flop_per_token_head_forward"],
        hc["flop_per_token_head_train"] - hc["flop_per_token_head_forward"],
        mfu, h100, calib)
    out["c_joint_per_epoch_H100"] = cost(
        backbone_fwd + hc["flop_per_token_head_forward"],
        backbone_bwd + hc["flop_per_token_head_train"] - hc["flop_per_token_head_forward"],
        mfu, h100, calib)
    for k, v in list(out.items()):
        out[k.replace("_H100", "_MI210")] = v * h100 / mi210
    return out


if __name__ == "__main__":
    hc = head_census()
    print(json.dumps({
        "head_params_M": {k: round(v / 1e6, 1) for k, v in hc.items()},
        "cache_bytes_per_token": HC * H * 2,
        "breakeven_grid_basis": breakeven(),
        "alpha_min_at_c1_brief_step": round(T_DRAFT / T_STEP_C1, 3),
        "alpha_min_at_c1_report_step": round(T_DRAFT / T_C1_REPORT, 3),
        "T_draft_max_for_measured_alpha_c1_ms": round(0.285 * T_STEP_C1 * 1e3, 2),
        "draft_cost_sensitivity": draft_cost_sensitivity(),
        "gpu_hours_per_1B_token_passes": {k: round(v, 1) for k, v in costs().items()},
        "budgets": [budget(n, e) for n, e in
                    ((1e8, 3), (3e8, 3), (1e9, 3), (2e10, 1), (2e10, 3))],
    }, indent=1))
