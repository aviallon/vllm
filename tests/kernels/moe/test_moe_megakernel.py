# SPDX-License-Identifier: Apache-2.0
"""Tests GPU du Qwen3MoEMegakernel (campagne MoE int8 2026-10-27).

Exécution réelle MI210 exigée (les tests numériques tournent sur GPU).
Auto-portant : `python3 test_moe_megakernel.py` (runner __main__) ou pytest.

Contrat testé (écarts NOMMÉS du module — pas bit-exact, la cohérence par
tâche est jugée par les gates aval) :
* stratégie `pair`   : sortie ≈ chaîne livrée (silu fp32 vs bf16 arrondi) ;
* stratégie `atomic` : idem + échelle par (rangée, chunk) + somme atomique ;
* repli : toute condition non éligible → `moe_megakernel_eligible` renvoie
  une raison et `_maybe_moe_megakernel` ne modifie rien.
* INC-A (mandat MFMA) : le codegen de CHAQUE kernel contient v_mfma et
  AUCUN v_dot4 (test ASM — sans lui, le mandat MFMA n'est pas prouvé).
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

from vllm.model_executor.layers.fused_moe.moe_megakernel import (
    MK_BM,
    MK_BN2,
    MK_CI,
    fused_moe_megakernel,
    moe_megakernel_eligible,
    moe_megakernel_enabled,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonExperts,
)

torch.manual_seed(20261027)


def make_problem(M: int, top_k: int, E: int, I: int, K: int, device="cuda"):
    """Problème int8 w8a8 per-token : poids per-channel, x bf16."""
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
    w1 = torch.randint(-127, 128, (E, 2 * I, K), device=device,
                       dtype=torch.int8)
    w2 = torch.randint(-127, 128, (E, K, I), device=device, dtype=torch.int8)
    w1_scale = (torch.rand(E, 2 * I, device=device) * 0.02 + 0.001)
    w2_scale = (torch.rand(E, K, device=device) * 0.02 + 0.001)
    topk_ids = torch.randint(0, E, (M, top_k), device=device, dtype=torch.int32)
    topk_weights = torch.rand(M, top_k, device=device, dtype=torch.float32)
    return x, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights


def reference_chain(x, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights,
                    naive: bool):
    """Chaîne livrée de référence (sémantique du chemin prod int8)."""
    from vllm.model_executor.layers.quantization.utils.int8_utils import (
        per_token_quant_int8,
        silu_and_mul_per_token_quant_int8,
    )
    M, K = x.shape
    top_k = topk_ids.size(1)
    E, _, I = w2.size(0), w2.size(1), w2.size(2)

    xq, xs = per_token_quant_int8(x)
    cache3 = torch.zeros(M, top_k, K, device=x.device, dtype=torch.bfloat16)

    pairs = [(t, s) for t in range(M) for s in range(top_k)]
    if naive:
        groups = {(t, s): [(t, s)] for (t, s) in pairs}
    else:
        groups = {}
        for p in pairs:
            e = int(topk_ids[p])
            groups.setdefault(e, []).append(p)

    def run_group(rows, e):
        # gemm1 (acc fp32 -> bf16 cache1 -> silu_q -> gemm2), contrat livré
        idx = torch.tensor([r[0] * top_k + r[1] for r in rows], device=x.device)
        t_idx = torch.tensor([r[0] for r in rows], device=x.device)
        xq_r = xq[t_idx]                       # [n, K] int8
        xs_r = xs[t_idx]                       # [n, 1]
        acc = (xq_r.float() @ w1[e].float().T) * xs_r * w1_scale[e][None, :]
        cache1 = acc.to(torch.bfloat16)        # arrondi bf16 du livré
        q2, s2 = silu_and_mul_per_token_quant_int8(cache1)
        acc2 = (q2.float() @ w2[e].float().T) * s2 * w2_scale[e][None, :]
        for j, (t, s) in enumerate(rows):
            cache3[t, s] = (acc2[j].float()
                            * float(topk_weights[t, s])).to(torch.bfloat16)

    if naive:
        for (t, s) in pairs:
            run_group([(t, s)], int(topk_ids[t, s]))
    else:
        for e, rows in groups.items():
            run_group(rows, e)

    from vllm import _custom_ops as ops
    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    ops.moe_sum(cache3, out)
    return out


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float()
    b = b.float()
    denom = b.abs().max().clamp_min(1e-6)
    return float((a - b).abs().max() / denom)


@pytest.mark.parametrize("strategy", ["pair", "atomic", "tree"])
@pytest.mark.parametrize("M,top_k,E,I,K", [
    (1, 8, 256, 256, 2048),    # c1 réel TP=2
    (4, 8, 64, 64, 512),       # synthétique couverture
    (8, 4, 32, 32, 256),
])
def test_contract_vs_shipped(strategy, M, top_k, E, I, K):
    os.environ["VLLM_MOE_MEGAKERNEL"] = "1"
    os.environ["VLLM_MOE_MEGAKERNEL_STRATEGY"] = strategy
    os.environ["VLLM_MOE_MEGAKERNEL_MAX_TOKENS"] = "64"
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = strategy
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64

    x, w1, w2, w1s, w2s, ids, wts = make_problem(M, top_k, E, I, K)
    naive = M * top_k * 4 <= E
    ref = reference_chain(x, w1, w2, w1s, w2s, ids, wts, naive)

    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    sorted_ids = expert_ids = None
    if not naive:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _prepare_expert_assignment,
        )
        sorted_ids, expert_ids, _ = _prepare_expert_assignment(
            ids, {"BLOCK_SIZE_M": 16}, M, top_k, E, None)

    cache3 = None
    if strategy == "pair":
        cache3 = torch.empty(M, top_k, K, device=x.device,
                             dtype=torch.bfloat16)
    fused_moe_megakernel(
        out, x, w1, w2, wts, ids, None, w1s, w2s,
        naive=naive, sorted_token_ids=sorted_ids, expert_ids=expert_ids,
        cache3=cache3,
    )
    torch.cuda.synchronize()

    err = _rel_err(out, ref)
    # écarts nommés : silu fp32 vs bf16 (pair) ; + échelle chunk + atomiques
    # (atomic). Tolérance = 3 % relative max (relevée = écart de contrat).
    assert err < 0.03, f"strategy={strategy} rel_err={err:.4f}"
    # non-trivialité (garde-fou anti-test-vide : la référence n'est pas nulle)
    assert ref.abs().max() > 0


@pytest.mark.parametrize("strategy", ["pair", "atomic", "tree"])
def test_determinism_run_to_run(strategy):
    """L'atomique fp32 est non-associative : deux runs ne doivent pas
    diverger au-delà du dernier ULP bf16 (gate de déterminisme).

    ⚠ mimo C2 : les DEUX canaux doivent être posés — avec l'attribut `envs`
    seul, `os.environ` (prioritaire) gardait la stratégie d'un test
    précédent et les 3 paramétrisations exécutaient le MÊME bras (gate
    structurellement muette)."""
    os.environ["VLLM_MOE_MEGAKERNEL"] = "1"
    os.environ["VLLM_MOE_MEGAKERNEL_STRATEGY"] = strategy
    os.environ["VLLM_MOE_MEGAKERNEL_MAX_TOKENS"] = "64"
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = strategy
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64

    M, top_k, E, I, K = 4, 8, 64, 64, 512
    x, w1, w2, w1s, w2s, ids, wts = make_problem(M, top_k, E, I, K)
    naive = M * top_k * 4 <= E
    sorted_ids = expert_ids = None
    if not naive:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _prepare_expert_assignment,
        )
        sorted_ids, expert_ids, _ = _prepare_expert_assignment(
            ids, {"BLOCK_SIZE_M": 16}, M, top_k, E, None)
    outs = []
    for _ in range(2):
        out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
        cache3 = (torch.empty(M, top_k, K, device=x.device,
                              dtype=torch.bfloat16)
                  if strategy == "pair" else None)
        fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sorted_ids, expert_ids=expert_ids,
            cache3=cache3)
        torch.cuda.synchronize()
        outs.append(out)
    # bit-identique ou écart de sommation atomique (1 ulp bf16 max)
    diff = (outs[0].float() - outs[1].float()).abs().max()
    scale = outs[0].float().abs().max().clamp_min(1e-6)
    assert float(diff / scale) < 2e-3, f"run-to-run drift {diff}"


def test_fallback_reasons(monkeypatch, clean_megakernel_env):
    """Chaque condition d'inéligibilité renvoie une raison (repli explicite).
    ⚠ Contexte épinglé (revue deepseek M5, 2026-10-30) : ce test juge les
    raisons GÉNÉRIQUES ; la stratégie fuieuse d'un test précédent (classe
    « fuites d'env ») activait la règle de couverture tree (forme hors
    référence) — qui juge une autre couche et avait changé la raison
    d'échec de ce test sans que le classcheck ne le voie."""
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_STRATEGY", "atomic")
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    M, top_k, E, I, K = 2, 8, 16, 32, 512
    x, w1, w2, w1s, w2s, ids, _ = make_problem(M, top_k, E, I, K)
    xq = x.to(torch.int8)

    def elig(**over):
        base = dict(
            hidden_states=xq, w1=w1, w2=w2, topk_ids=ids,
            use_int8_w8a8=True, per_act_token_quant=True,
            block_shape=None, quantization_emulation=False,
            activation_is_silu=True, clamp_limit_is_none=True,
            has_lora=False, has_bias=False, expert_map=None,
            apply_router_weight_on_input=False, a1q_scale=torch.ones(
                M, 1, device=x.device),
        )
        base.update(over)
        return moe_megakernel_eligible(**base)

    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 8
    assert elig() is None
    assert elig(activation_is_silu=False) is not None
    assert elig(has_lora=True) is not None
    assert elig(expert_map=object()) is not None
    assert elig(block_shape=[128, 128]) is not None
    assert elig(apply_router_weight_on_input=True) is not None
    assert elig(a1q_scale=None) is not None
    assert elig(hidden_states=x) is None          # bf16 accepté (prologue)
    assert elig(hidden_states=xq, a1q_scale=None) is not None
    big = torch.zeros(9, K, device=x.device, dtype=torch.int8)
    assert elig(hidden_states=big) is not None   # M > seuil
    envs.VLLM_MOE_MEGAKERNEL = False
    assert elig() is not None                    # gate off


def test_grouped_mode():
    """Mode grouped (M·topk·4 > E) : tri par expert préservé."""
    os.environ["VLLM_MOE_MEGAKERNEL"] = "1"
    os.environ["VLLM_MOE_MEGAKERNEL_STRATEGY"] = "pair"
    os.environ["VLLM_MOE_MEGAKERNEL_MAX_TOKENS"] = "64"
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "pair"
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64

    M, top_k, E, I, K = 8, 4, 8, 32, 256   # M*topk*4 = 128 > 8 -> grouped
    x, w1, w2, w1s, w2s, ids, wts = make_problem(M, top_k, E, I, K)
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
    )
    sorted_ids, expert_ids, _ = _prepare_expert_assignment(
        ids, {"BLOCK_SIZE_M": 16}, M, top_k, E, None)
    ref = reference_chain(x, w1, w2, w1s, w2s, ids, wts, naive=False)

    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    cache3 = torch.empty(M, top_k, K, device=x.device, dtype=torch.bfloat16)
    fused_moe_megakernel(
        out, x, w1, w2, wts, ids, None, w1s, w2s,
        naive=False, sorted_token_ids=sorted_ids, expert_ids=expert_ids,
        cache3=cache3)
    torch.cuda.synchronize()
    assert _rel_err(out, ref) < 0.03


@pytest.mark.parametrize("strategy", ["pair", "atomic", "tree"])
@pytest.mark.parametrize("M", [32, 128])
def test_grouped_contract_real_shapes(M, strategy, monkeypatch):
    """Extension c32/c128 (mandat 2026-10-29) : régime grouped aux shapes
    locaux RÉELS TP=2 (E=256, I=256, K=2048, topk=8) — M=32 et M=128 tokens.

    C'est la zone d'éligibilité étendue (le plafond `MAX_TOKENS` était 8) :
    le launcher grouped (blocs de 16 paires d'un même expert) doit router
    (dispatch externe) / gemm / sommer à ces M avec le contrat livré.
    """
    os.environ["VLLM_MOE_MEGAKERNEL"] = "1"
    os.environ["VLLM_MOE_MEGAKERNEL_STRATEGY"] = strategy
    os.environ["VLLM_MOE_MEGAKERNEL_MAX_TOKENS"] = "128"
    # knob-off : la table LIVRÉE dispatche M=128 (chain=standard) depuis r14
    # — ce test vise les KERNELS à ces M (config r10, garde launcher).
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = strategy
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 128

    top_k, E, I, K = 8, 256, 256, 2048   # shapes locaux réels TP=2
    x, w1, w2, w1s, w2s, ids, wts = make_problem(M, top_k, E, I, K)
    naive = M * top_k * 4 <= E
    assert not naive, "c32/c128 = régime grouped — l'objet de ce test"
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
    )
    # BM = celui de la SÉLECTION (revue mimo N9 : un 16 en dur casserait en
    # faux positif le jour où une entrée de table porterait BM≠16)
    from vllm.model_executor.layers.fused_moe.moe_megakernel import (
        moe_megakernel_align_block_m,
    )
    sorted_ids, expert_ids, _ = _prepare_expert_assignment(
        ids, {"BLOCK_SIZE_M": moe_megakernel_align_block_m(
            M, naive, E, I, K)}, M, top_k, E, None)
    ref = reference_chain(x, w1, w2, w1s, w2s, ids, wts, naive=False)

    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    cache3 = None
    if strategy == "pair":
        cache3 = torch.empty(M, top_k, K, device=x.device,
                             dtype=torch.bfloat16)
    fused_moe_megakernel(
        out, x, w1, w2, wts, ids, None, w1s, w2s,
        naive=False, sorted_token_ids=sorted_ids, expert_ids=expert_ids,
        cache3=cache3)
    torch.cuda.synchronize()
    err = _rel_err(out, ref)
    assert err < 0.03, f"M={M} strategy={strategy} rel_err={err:.4f}"
    assert ref.abs().max() > 0


def test_eligibility_max_tokens_env(monkeypatch):
    """Le plafond M est lisible depuis l'ENV (chemin moteur réel : l'attribut
    `envs` n'est JAMAIS assigné, le getter lit `os.getenv`) : la campagne
    c32/c128 l'élève à 128 PAR L'ENV, sans rebuild.

    Ce test est le canari du branchement des runs c32/c128 : si la variable
    n'était pas enregistrée dans `environment_variables`, `getattr(envs, …)`
    la lirait comme toujours 8 et le bras resterait inéligible SILENCIEUSEMENT
    (leçon de la gate muette, 2026-10-28).  `monkeypatch.delattr` simule
    exactement l'état du processus moteur (aucune assignation d'attribut).
    """
    M, top_k, E, I, K = 128, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, _ = make_problem(M, top_k, E, I, K)

    def elig():
        return moe_megakernel_eligible(
            hidden_states=x, w1=w1, w2=w2, topk_ids=ids,
            use_int8_w8a8=True, per_act_token_quant=True,
            block_shape=None, quantization_emulation=False,
            activation_is_silu=True, clamp_limit_is_none=True,
            has_lora=False, has_bias=False, expert_map=None,
            apply_router_weight_on_input=False,
            a1q_scale=torch.ones(M, 1, device=x.device),
        )

    from vllm import envs
    envs.disable_envs_cache()   # sinon la valeur est figée après init
    envs.VLLM_MOE_MEGAKERNEL = True
    # retire l'ombre d'éventuels tests précédents (assignation d'attribut) :
    # le processus moteur, lui, n'assigne jamais — il lit via le getter.
    # (pop direct : monkeypatch.delattr lève AttributeError quand la valeur
    # vient du getter paresseux du module — mesuré 2026-10-31)
    envs.__dict__.pop("VLLM_MOE_MEGAKERNEL_MAX_TOKENS", None)
    monkeypatch.delenv("VLLM_MOE_MEGAKERNEL_MAX_TOKENS", raising=False)
    # knob-off : la table LIVRÉE dispatche M=128 (chain=standard) depuis
    # r14 — ce canari vise la lecture de l'ENV MAX_TOKENS, pas la table
    # (sinon la raison observable serait le dispatch).
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    # plafond historique 8 (défaut getter) : M=128 refusé
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_MAX_TOKENS", "8")
    assert elig() is not None
    # extension campagne : env 128 -> M=128 éligible (getter os.environ)
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_MAX_TOKENS", "128")
    assert elig() is None
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_MAX_TOKENS", "8")


def test_scale_layout_3d_contract(monkeypatch, clean_megakernel_env):
    """Layout réel du checkpoint quark int8 MoE : échelles per-channel en
    3-D [E, N, 1] (« 2D -> 3D for the int8 MoE kernel », quark_moe.py).

    ⚠ Leçon 2026-10-29 (gate muette n°2) : le bras entier repliait
    silencieusement sur ce décalage — les tests utilisaient des échelles
    2-D synthétiques et le checkpoint réel n'avait JAMAIS été exercé.  Ce
    test exige que la normalisation ne change pas la VALEUR.

    ⚠ Leçon 2026-10-31 (flaky 2/3 rouge mesuré) : la stratégie `atomic`
    accumule par CAS — l'ordre est NON DÉTERMINISTE run-to-run, donc un
    « bit-identique entre deux runs » est inexécutable par construction
    (deux runs du MÊME layout divergent déjà d'1 ULP).  Le contrat se juge
    donc contre le BRUIT run-to-run du même layout (borné ici), pas bit à
    bit entre deux runs non déterministes — la mutation (normalisation qui
    change la valeur) sort du bruit et reste rouge.
    """
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL", "1")
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_STRATEGY", "atomic")
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "atomic"
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64

    M, top_k, E, I, K = 8, 8, 256, 256, 2048   # shapes réels TP=2
    x, w1, w2, w1s, w2s, ids, wts = make_problem(M, top_k, E, I, K)
    naive = M * top_k * 4 <= E
    sorted_ids = expert_ids = None
    if not naive:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _prepare_expert_assignment,
        )
        sorted_ids, expert_ids, _ = _prepare_expert_assignment(
            ids, {"BLOCK_SIZE_M": 16}, M, top_k, E, None)

    outs = []
    noise = {}
    for scales3d in (False, True):
        w1s_i = w1s.unsqueeze(-1).contiguous() if scales3d else w1s
        w2s_i = w2s.unsqueeze(-1).contiguous() if scales3d else w2s
        assert (w1s_i.dim() == 3) == scales3d
        runs = []
        for _ in range(3):   # 3 runs/layout = le bruit run-to-run (CAS)
            out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
            fused_moe_megakernel(
                out, x, w1, w2, wts, ids, None, w1s_i, w2s_i,
                naive=naive, sorted_token_ids=sorted_ids,
                expert_ids=expert_ids)
            torch.cuda.synchronize()
            runs.append(out)
        noise[scales3d] = float(
            (runs[0].float() - runs[1].float()).abs().max())
        outs.append(runs[0])
    # normalisation = vue, pas valeur : l'écart layout doit rester DANS le
    # bruit run-to-run du même layout (stratégie atomic non déterministe)
    layout = float((outs[0].float() - outs[1].float()).abs().max())
    bound = max(noise[False], noise[True])
    assert layout <= bound, (
        f"3-D layout diverge AU-DELÀ du bruit run-to-run : layout={layout} "
        f"bruit 2-D={noise[False]} 3-D={noise[True]} — la normalisation "
        "changerait la VALEUR, pas seulement la vue")
    assert outs[0].abs().max() > 0


def test_scales_ok_predicate():
    """Le prédicat du site moteur accepte [E, N] et [E, N, 1], refuse le
    reste (fail loud) — y compris les 3-D non unitaires."""
    from vllm.model_executor.layers.fused_moe.moe_megakernel import (
        moe_megakernel_scales_ok,
        normalize_w_scale,
    )
    M, top_k, E, I, K = 2, 8, 32, 32, 256
    x, w1, w2, w1s, w2s, ids, _ = make_problem(M, top_k, E, I, K)
    assert moe_megakernel_scales_ok(w1, w2, w1s, w2s)            # 2-D
    assert moe_megakernel_scales_ok(w1, w2, w1s.unsqueeze(-1),
                                    w2s.unsqueeze(-1))            # 3-D [.,.,1]
    assert not moe_megakernel_scales_ok(w1, w2, None, w2s)        # None
    assert not moe_megakernel_scales_ok(w1, w2, w1s, None)
    bad3d = w1s.unsqueeze(-1).expand(E, 2 * I, 7).contiguous()   # non unitaire
    assert not moe_megakernel_scales_ok(w1, w2, bad3d, w2s)
    assert not moe_megakernel_scales_ok(w1, w2, w1s[:, :2], w2s)  # taille
    assert not moe_megakernel_scales_ok(w1, w2, w1s, w2s[:, :2])
    # normalize_w_scale : vue contiguë conservée (le kernel indexe [E, N])
    n = normalize_w_scale(w1s.unsqueeze(-1).contiguous())
    assert n.shape == w1s.shape and n.is_contiguous()


def test_fallback_is_shipped_path(monkeypatch, clean_megakernel_env):
    """Gate OFF : TritonExperts.apply ne doit PAS toucher le megakernel."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = False
    called = {"n": 0}
    import vllm.model_executor.layers.fused_moe.moe_megakernel as mkm
    monkeypatch.setattr(
        mkm, "fused_moe_megakernel",
        lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    exp = object.__new__(TritonExperts)
    assert exp._maybe_moe_megakernel(
        None, None, None, None, None, None, None, None, False, None
    ) is False
    assert called["n"] == 0


def test_fallback_with_gate_on_does_not_raise(monkeypatch):
    """Gate ON + inéligible : le repli doit S'EXÉCUTER (y compris sa ligne
    de log) sans lever.  LEÇON 2026-10-25 : une ligne de log avec `logger`
    non défini a crash-loopé un pod prod — la ligne de repli n'avait jamais
    tourné avant expédition.  Ce test exécute exactement cette ligne."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 8

    exp = object.__new__(TritonExperts)
    exp._lora_context = None
    exp.quant_config = type("Q", (), {"use_int8_w8a8": True})()
    # per_act_token_quant est une propriété du parent (pas de setter) :
    # monkeypatch de la classe.
    monkeypatch.setattr(TritonExperts, "per_act_token_quant", True,
                        raising=False)
    monkeypatch.setattr(TritonExperts, "block_shape", None, raising=False)
    # w1_bias/w2_bias sont aussi des propriétés du parent.
    monkeypatch.setattr(TritonExperts, "w1_bias", None, raising=False)
    monkeypatch.setattr(TritonExperts, "w2_bias", None, raising=False)
    exp.quantization_emulation = False
    exp.activation_config = type("A", (), {"clamp_limit": None})()

    M, top_k, E, I, K = 9, 8, 256, 32, 256   # M=9 > seuil -> repli
    x = torch.zeros(M, K, device="cuda", dtype=torch.int8)
    w1 = torch.zeros(E, 2 * I, K, device="cuda", dtype=torch.int8)
    w2 = torch.zeros(E, K, I, device="cuda", dtype=torch.int8)
    ids = torch.zeros(M, top_k, device="cuda", dtype=torch.int32)
    # ne doit PAS lever (le chemin de repli s'exécute, log compris)
    assert exp._maybe_moe_megakernel(
        None, x, w1, w2, None, ids, torch.ones(M, 1, device="cuda"),
        None, False, None,
    ) is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--no-header", "-x"]))


# ---------------------------------------------------------------------------
# INCREMENT 1 (tour 2) — routing in-kernel
# ---------------------------------------------------------------------------
def _torch_routing(x_bf16, router_w, top_k, renormalize=True):
    """Référence du routing livré : logits bf16 -> topk_softmax (le VRAI
    kernel) — la comparaison d'ids est implicite : des experts différents
    donneraient une sortie hors tolérance."""
    from vllm import _custom_ops as ops
    M = x_bf16.size(0)
    E = router_w.size(0)
    logits = (x_bf16.float() @ router_w.float().T)
    topk_weights = torch.empty(M, top_k, device=x_bf16.device,
                               dtype=torch.float32)
    topk_ids = torch.empty(M, top_k, device=x_bf16.device, dtype=torch.int32)
    tei = torch.empty(M, top_k, device=x_bf16.device, dtype=torch.int32)
    ops.topk_softmax(topk_weights, topk_ids, tei, logits, renormalize)
    return topk_weights, topk_ids


def _torch_softmax_topk(x_bf16, router_w, top_k):
    """Mêmes expressions que le prologue du kernel (softmax fp32 + argmax
    itératif + renormalize) — pour isoler un écart de sélection."""
    M = x_bf16.size(0)
    E = router_w.size(0)
    logits = (x_bf16.float() @ router_w.float().T)
    p = torch.exp(logits - logits.max(dim=1, keepdim=True).values)
    p = p / p.sum(dim=1, keepdim=True)
    ids = torch.zeros(M, top_k, device=x_bf16.device, dtype=torch.int64)
    wts = torch.zeros(M, top_k, device=x_bf16.device)
    pwork = p.clone()
    for s in range(top_k):
        e = pwork.argmax(dim=1)
        ids[:, s] = e
        wts[:, s] = p.gather(1, e[:, None])[:, 0]
        pwork.scatter_(1, e[:, None], -1.0)
    wts = wts / wts.sum(dim=1, keepdim=True)
    return wts, ids.to(torch.int32)


@pytest.mark.parametrize("M,top_k,E,I,K", [
    (1, 8, 256, 256, 2048),   # c1 réel TP=2
    (4, 8, 64, 64, 512),
])
def test_increment1_routing_vs_shipped(M, top_k, E, I, K,
                                       clean_megakernel_env):
    """Incrément 1 : le kernel calcule router+topk lui-même.

    Deux contrats vérifiés séparément (pour ne pas confondre un basculement
    de frontière topk avec une erreur du travail d'expert) :
    1. ROUTING : la sélection du kernel == topk_softmax du livré, sauf
       frontières d'égalité (marge 8e/9e faible — documentée) ;
    2. TRAVAIL D'EXPERT : la sortie ≈ la chaîne de référence construite avec
       la sélection DU KERNEL (tolérance serrée)."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64

    x, w1, w2, w1s, w2s, ids, wts = make_problem(M, top_k, E, I, K)
    router_w = torch.randn(E, K, device=x.device,
                           dtype=torch.bfloat16) * 0.02

    r_wts, r_ids = _torch_routing(x, router_w, top_k)

    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    dbg_ids = torch.zeros(M, top_k, device=x.device, dtype=torch.int32)
    dbg_w = torch.zeros(M, top_k, device=x.device)
    fused_moe_megakernel(
        out, x, w1, w2, None, None, None, w1s, w2s,
        naive=True, cache3=None, router_w=router_w, top_k_override=top_k,
        dbg_ids=dbg_ids, dbg_w=dbg_w,
    )
    torch.cuda.synchronize()

    # 1. contrat ROUTING (ids), marge de frontière tolérée
    logits = x.float() @ router_w.float().T
    srt = logits.sort(dim=1, descending=True).values
    margin = srt[:, top_k - 1] - srt[:, top_k]
    ids_match = (dbg_ids.to(torch.int64) == r_ids.to(torch.int64)).all(dim=1)
    for t in range(M):
        if not bool(ids_match[t]):
            assert float(margin[t]) < 1e-2, (
                f"topk flip hors frontière (marge {float(margin[t]):.4f}): "
                f"kernel={dbg_ids[t].tolist()} ref={r_ids[t].tolist()}")
    # poids du kernel ≈ poids livrés (même sélection)
    w_err = float((dbg_w - r_wts).abs().max() / r_wts.abs().max())
    assert w_err < 2e-2, f"poids topk kernel err={w_err:.4f}"

    # 2. contrat TRAVAIL D'EXPERT : référence avec la sélection DU KERNEL
    ref = reference_chain(x, w1, w2, w1s, w2s, dbg_ids, dbg_w, naive=True)
    err = _rel_err(out, ref)
    assert err < 0.03, f"expert-work rel_err={err:.4f}"
    assert ref.abs().max() > 0


def test_increment1_topk_math_matches():
    """Le softmax+argmax DU PROLOGUE DU KERNEL reproduit topk_softmax —
    vérifié sur la sortie publiée du kernel (canary : dbg_ids écrits), pas
    seulement entre deux références torch (revue mimo M1 : un test qui passe
    dans les deux cas ne prouve rien).  La comparaison
    référence-vs-référence est conservée en sous-contrat."""
    from vllm import envs

    os.environ["VLLM_MOE_MEGAKERNEL"] = "1"
    os.environ["VLLM_MOE_MEGAKERNEL_STRATEGY"] = "routing"
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64

    M, top_k, E, I, K = 8, 8, 64, 64, 256
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    router_w = torch.randn(E, K, device="cuda", dtype=torch.bfloat16) * 0.02
    w_a, i_a = _torch_routing(x, router_w, top_k)
    w_b, i_b = _torch_softmax_topk(x, router_w, top_k)
    # sous-contrat : les deux références torch concordent (pas de tirage)
    assert (i_a.to(torch.int64) == i_b).all(), (
        f"topk ids divergent: {i_a} vs {i_b}")
    assert (w_a - w_b).abs().max() < 2e-3, "poids topk divergents"

    # contrat réel : le prologue DU KERNEL doit publier la même sélection.
    # Poids experts nuls : seul le routage nous intéresse ici.
    w1 = torch.zeros(E, 2 * I, K, device="cuda", dtype=torch.int8)
    w2 = torch.zeros(E, K, I, device="cuda", dtype=torch.int8)
    out = torch.zeros(M, K, device="cuda", dtype=torch.bfloat16)
    dbg_ids = torch.full((M, top_k), -1, device="cuda", dtype=torch.int32)
    dbg_w = torch.full((M, top_k), float("nan"), device="cuda")
    fused_moe_megakernel(
        out, x, w1, w2, None, None, None,
        torch.ones(E, 2 * I, device="cuda"),
        torch.ones(E, K, device="cuda"),
        naive=True, router_w=router_w, top_k_override=top_k,
        dbg_ids=dbg_ids, dbg_w=dbg_w)
    torch.cuda.synchronize()
    # canary (fail loud) : le kernel a ÉCRIT la sélection — sinon ce test
    # passerait aussi en repli silencieux (c'est exactement le trou M1).
    assert bool((dbg_ids >= 0).all()), (
        "dbg_ids non écrits — le prologue routing n'a pas tourné")
    assert bool(torch.isfinite(dbg_w).all()), "dbg_w non écrits"
    # ids exacts (données sans frontière d'égalité tirée au sort) ; poids
    # ≈ (renormalize du kernel vs topk_softmax, même écart que le contrat
    # routing, marge 2 %)
    assert (dbg_ids.to(torch.int64) == i_b).all(), (
        f"ids kernel {dbg_ids.tolist()} vs ref {i_b.tolist()}")
    w_err = float((dbg_w - w_b).abs().max() / w_b.abs().max())
    assert w_err < 2e-2, f"poids topk kernel err={w_err:.4f}"


def test_increment1_fallbacks():
    """Inéligibilités du mode routing : grouped, x int8, router absent."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64
    M, top_k, E, I, K = 8, 8, 8, 32, 256   # grouped (M*topk*4 > E)
    x, w1, w2, w1s, w2s, ids, wts = make_problem(M, top_k, E, I, K)
    router_w = torch.randn(E, K, device=x.device, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        fused_moe_megakernel(
            torch.zeros(M, K, device=x.device, dtype=torch.bfloat16),
            x, w1, w2, wts, ids, None, w1s, w2s,
            naive=False, router_w=router_w, top_k_override=top_k,
        )
    # router absent
    M2 = 2
    x2, w12, w22, w1s2, w2s2, ids2, wts2 = make_problem(M2, top_k, 256, I, K)
    with pytest.raises(AssertionError):
        fused_moe_megakernel(
            torch.zeros(M2, K, device=x2.device, dtype=torch.bfloat16),
            x2, w12, w22, wts2, ids2, None, w1s2, w2s2,
            naive=True, router_w=None, top_k_override=top_k,
        )


# ===========================================================================
# INCRÉMENTS 2+3 (tour 2) — norm+quant v2 + AR in-kernel
# Spec verbatim : research/moe-megakernel-campaign-2026-10-27/TOUR2-DESIGN.md
# §6 ; contrat numérique = natif v2 (store ar-rms-quant-v2-spec §3.2) —
# nearbyint half-EVEN (PAS le `round` half-away du chemin livré), scale =
# amax/127 SANS clamp.
# ===========================================================================
import statistics
import time
import types

import triton
import triton.language as tl

from vllm.model_executor.layers.fused_moe.moe_megakernel import (
    AR_MAX_CTAS,
    FLAG_ELEMS,
    MoeMegakernelComm,
    _ar_max_ctas,
    _rint_clamp_i8,
    _round_i8,
    moe_megakernel_flags,
)


def reference_norm_chain(x, res, w, eps, peer=None):
    """Contrat v2 §3.2 VERBATIM (torch) — retourne
    (q int8 [M,K], scale fp32 [M,1], res_out bf16 [M,K], y_bf16 [M,K]).
    `torch.round` = half-to-even = `nearbyint` (la bonne primitive)."""
    if peer is None:
        xf = x
    else:
        xf = (x.to(torch.float32) + peer.to(torch.float32)).to(
            torch.bfloat16)
    s = xf.to(torch.float32) + res.to(torch.float32)
    res_out = s.to(torch.bfloat16)
    var = (s * s).mean(dim=-1, keepdim=True)
    y = s * torch.rsqrt(var + eps)
    yb = (y * w.to(torch.float32)).to(torch.bfloat16)
    amax = yb.to(torch.float32).abs().amax(dim=-1, keepdim=True)
    scale = amax / 127.0
    inv_s = torch.where(amax == 0, torch.zeros_like(amax), 127.0 / amax)
    q = torch.round(yb.to(torch.float32) * inv_s).clamp(-128, 127)
    return q.to(torch.int8), scale, res_out, yb


def reference_experts_from_q(q, scale, w1, w2, w1_scale, w2_scale,
                            sel_ids, sel_w):
    """Travail d'expert depuis (q, scale) avec la sélection DU KERNEL
    (sépare la sélection du calcul — méthode incrément 1).  Accumulation
    fp32 comme le chemin `atomic` (finalize = cast bf16)."""
    from vllm.model_executor.layers.quantization.utils.int8_utils import (
        silu_and_mul_per_token_quant_int8,
    )
    M, K = q.shape
    top_k = sel_ids.size(1)
    out_acc = torch.zeros(M, K, device=q.device, dtype=torch.float32)
    for t in range(M):
        for slot in range(top_k):
            e = int(sel_ids[t, slot])
            wt = float(sel_w[t, slot])
            acc = ((q[t].to(torch.float32) @ w1[e].to(torch.float32).T)
                   * scale[t] * w1_scale[e])           # [2I]
            cache1 = acc.to(torch.bfloat16)[None]      # [1, 2I]
            q2, s2 = silu_and_mul_per_token_quant_int8(cache1)
            acc2 = ((q2.to(torch.float32) @ w2[e].to(torch.float32).T)
                    * s2 * w2_scale[e][None, :])       # [1, K]
            out_acc[t] += acc2[0].to(torch.float32) * wt
    return out_acc


def _requant_roundtrip(out_acc):
    """Miroir du chemin de sortie du mode ROUTING (v2' : requant per-token
    puis déquant pour le contrat bf16 aval)."""
    amax = out_acc.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    s = amax / 127.0
    q = (torch.round(out_acc / s) * s).to(torch.bfloat16)
    return q


@triton.jit
def _test_rint_kernel(in_ptr, near_ptr, away_ptr, n, BLOCK: tl.constexpr):
    """Contraste le primitive v2 (`_rint_clamp_i8`, half-even) avec celui du
    chemin livré (`_round_i8`, half-away) — MUTATION lisible : si le kernel
    utilisait `round` au lieu de `nearbyint`, ce test échoue."""
    offs = tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(in_ptr + offs, mask=m, other=0.0)
    tl.store(near_ptr + offs, _rint_clamp_i8(v), mask=m)
    tl.store(away_ptr + offs, _round_i8(v), mask=m)


def test_rint_half_even_primitive():
    """Le prologue NORM arrondit half-even (`nearbyint`) — écart NOMMÉ vs le
    `round` half-away du chemin livré (TOUR2-DESIGN §6.1)."""
    vals = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, -0.25, 0.25, 7.5,
            300.0, -300.0, 1000.0, -1000.0, 0.0]
    inp = torch.tensor(vals, device="cuda", dtype=torch.float32)
    n = inp.numel()
    near = torch.empty(n, device="cuda", dtype=torch.int8)
    away = torch.empty(n, device="cuda", dtype=torch.int8)
    _test_rint_kernel[((1,))](inp, near, away, n, BLOCK=16)
    torch.cuda.synchronize()
    # half-even (nearbyint) : 0.5->0, -0.5->0, 2.5->2, -2.5->-2, 3.5->4
    assert near.tolist()[:10] == [-2, -2, 0, 0, 2, 2, 4, 0, 0, 8], (
        f"nearbyint half-even violé: {near.tolist()[:10]}")
    # half-away (round, chemin livré) : 0.5->1, -0.5->-1, 2.5->3, -2.5->-3
    assert away.tolist()[:10] == [-3, -2, -1, 1, 2, 3, 4, 0, 0, 8], (
        f"contrôle round half-away inattendu: {away.tolist()[:10]}")
    # les deux primitives DIFFÈRENT aux frontières (garde anti-test-vide)
    assert (near[:10].int() != away[:10].int()).any()
    # saturation v2 [-128, 127]
    assert near.tolist()[10:] == [127, -128, 127, -128, 0]


def _run_increment23(M, top_k, E, I, K, *, norm, ar_comm=None,
                     eps=1e-6, seed=20261027, peer_x=None):
    """Exécute le megakernel ROUTING(+NORM)(+AR) et retourne tous les
    artefacts de contrat."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_ROUTING = True
    envs.VLLM_MOE_MEGAKERNEL_NORM = bool(norm)
    envs.VLLM_MOE_MEGAKERNEL_AR = ar_comm is not None
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64
    os.environ["VLLM_MOE_MEGAKERNEL"] = "1"
    os.environ["VLLM_MOE_MEGAKERNEL_NORM"] = "1" if norm else "0"
    os.environ["VLLM_MOE_MEGAKERNEL_AR"] = "1" if ar_comm is not None else "0"

    torch.manual_seed(seed)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    res = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.2
    norm_w = torch.randn(K, device="cuda").float() * 0.5 + 1.0
    w1 = torch.randint(-127, 128, (E, 2 * I, K), device="cuda",
                       dtype=torch.int8)
    w2 = torch.randint(-127, 128, (E, K, I), device="cuda", dtype=torch.int8)
    w1s = (torch.rand(E, 2 * I, device="cuda") * 0.02 + 0.001)
    w2s = (torch.rand(E, K, device="cuda") * 0.02 + 0.001)
    router_w = torch.randn(E, K, device="cuda",
                           dtype=torch.bfloat16) * 0.02

    out = torch.zeros(M, K, device="cuda", dtype=torch.bfloat16)
    res_out = torch.empty(M, K, device="cuda", dtype=torch.bfloat16)
    dbg_q = torch.empty(M, K, device="cuda", dtype=torch.int8)
    dbg_scale = torch.zeros(M, device="cuda")
    dbg_ids = torch.zeros(M, top_k, device="cuda", dtype=torch.int32)
    dbg_w = torch.zeros(M, top_k, device="cuda")
    fused_moe_megakernel(
        out, x, w1, w2, None, None, None, w1s, w2s,
        naive=True, router_w=router_w, top_k_override=top_k,
        res=res, norm_w=norm_w, eps=eps, res_out=res_out,
        dbg_scale=dbg_scale, dbg_q=dbg_q, dbg_ids=dbg_ids, dbg_w=dbg_w,
        ar_comm=ar_comm,
    )
    torch.cuda.synchronize()
    return types.SimpleNamespace(
        x=x, res=res, norm_w=norm_w, w1=w1, w2=w2, w1s=w1s, w2s=w2s,
        router_w=router_w, out=out, res_out=res_out, dbg_q=dbg_q,
        dbg_scale=dbg_scale, dbg_ids=dbg_ids, dbg_w=dbg_w)


@pytest.mark.parametrize("M,top_k,E,I,K", [
    (1, 8, 256, 256, 2048),    # c1 réel TP=2
    (4, 8, 128, 64, 512),      # synthétique couverture
])
def test_increment2_norm_quant_contract(M, top_k, E, I, K):
    """INC 2 : contrat v2 VERBATIM vs référence torch.

    Sépare (comme l'incrément 1) la sélection du calcul : le travail
    d'expert est comparé à une référence construite avec la sélection DU
    KERNEL, et le prologue (norm+quant) est comparé DIRECTEMENT via les
    surfaces dbg_q/dbg_scale/res_out."""
    r = _run_increment23(M, top_k, E, I, K, norm=True)
    q_ref, scale_ref, res_ref, _ = reference_norm_chain(
        r.x, r.res, r.norm_w, 1e-6)

    # 1. res_out = bf16(s) — BIT-EXACT (ne dépend pas de var)
    assert torch.equal(r.res_out, res_ref), "res_out != bf16(fp32(xf)+fp32(res))"

    # 2. scale = amax(y_bf16)/127 SANS clamp — classe-3 (ordre de var)
    assert torch.allclose(r.dbg_scale, scale_ref[:, 0],
                          rtol=1e-4, atol=1e-8), (
        f"scale hors contrat: {(r.dbg_scale - scale_ref[:, 0]).abs().max()}")

    # 3. q = clamp(nearbyint(y_bf16·inv_s)) — exact JUSQU'À LA REQUANT
    #    FINALE (±1 LSB aux frontières d'arrondi, classe-3 via var)
    flips = (r.dbg_q.int() - q_ref.int()).abs()
    assert (flips <= 1).all(), f"q diverge de >1 LSB: {flips.max()}"
    nflips = int((flips > 0).sum())
    print(f"q +/-1 LSB flips: {nflips}/{flips.numel()}")
    assert nflips <= flips.numel() // 100, f"trop de flips: {nflips}"

    # 4. le cas zéro est couvert par test_rint / une rangée nulle dédiée
    # 5. travail d'expert vs référence construite avec la sélection DU KERNEL
    ref_acc = reference_experts_from_q(
        q_ref, scale_ref, r.w1, r.w2, r.w1s, r.w2s, r.dbg_ids, r.dbg_w)
    ref_out = _requant_roundtrip(ref_acc)
    err = _rel_err(r.out, ref_out)
    assert err < 0.03, f"expert-work rel_err={err:.4f}"
    assert ref_out.abs().max() > 0  # garde anti-test-vide

    # 6. sélection : ids cohérents (frontières d'égalité tolérées, inc 1)
    #    — comparaison par ENSEMBLE (l'ordre de sélection du topk itératif
    #    peut différer de argsort sans que la sélection diffère)
    logits = (reference_norm_chain(r.x, r.res, r.norm_w, 1e-6)[3].float()
              @ r.router_w.float().T)
    srt = logits.sort(dim=1, descending=True).values
    margin = srt[:, top_k - 1] - srt[:, top_k]
    ids_ref = logits.argsort(dim=1, descending=True)[:, :top_k]
    sets_match = (
        r.dbg_ids.to(torch.int64).sort(dim=1).values
        == ids_ref.sort(dim=1).values).all(dim=1)
    for t in range(M):
        if not bool(sets_match[t]):
            assert float(margin[t]) < 1e-2, (
                f"topk flip hors frontière (marge {float(margin[t]):.4f})")


def test_increment2_zero_row():
    """Cas zéro : amax==0 -> inv_s=0, q=0, scale=0 (contrat v2, SANS clamp
    FLT_EPSILON — la « mauvaise référence » de v1 donnerait scale=1e-10/127)."""
    M, top_k, E, I, K = 1, 8, 256, 256, 2048
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_ROUTING = True
    envs.VLLM_MOE_MEGAKERNEL_NORM = True
    envs.VLLM_MOE_MEGAKERNEL_AR = False
    x = torch.zeros(1, K, device="cuda", dtype=torch.bfloat16)
    res = torch.zeros(1, K, device="cuda", dtype=torch.bfloat16)
    norm_w = torch.ones(K, device="cuda")
    w1 = torch.randint(-127, 128, (E, 2 * I, K), device="cuda",
                       dtype=torch.int8)
    w2 = torch.randint(-127, 128, (E, K, I), device="cuda", dtype=torch.int8)
    w1s = (torch.rand(E, 2 * I, device="cuda") * 0.02 + 0.001)
    w2s = (torch.rand(E, K, device="cuda") * 0.02 + 0.001)
    router_w = torch.randn(E, K, device="cuda",
                           dtype=torch.bfloat16) * 0.02
    out = torch.zeros(1, K, device="cuda", dtype=torch.bfloat16)
    res_out = torch.empty(1, K, device="cuda", dtype=torch.bfloat16)
    dbg_scale = torch.full((1,), 7.0, device="cuda")  # sentinelle
    dbg_q = torch.full((1, K), 9, device="cuda", dtype=torch.int8)
    fused_moe_megakernel(
        out, x, w1, w2, None, None, None, w1s, w2s,
        naive=True, router_w=router_w, top_k_override=top_k,
        res=res, norm_w=norm_w, eps=1e-6, res_out=res_out,
        dbg_scale=dbg_scale, dbg_q=dbg_q,
    )
    torch.cuda.synchronize()
    assert torch.all(dbg_scale == 0), f"scale zéro non nul: {dbg_scale}"
    assert torch.all(dbg_q == 0), "q zéro non nul"
    assert torch.all(res_out == 0)
    assert torch.all(out == 0)


def test_increment2_res_out_must_not_alias():
    """res_out aliasant res = corruption croisée entre CTAs (la grille
    chunked relit res pendant que d'autres CTAs écrivent) — fail loud."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_ROUTING = True
    envs.VLLM_MOE_MEGAKERNEL_NORM = True
    envs.VLLM_MOE_MEGAKERNEL_AR = False
    M, top_k, E, I, K = 1, 8, 256, 256, 512
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w1 = torch.zeros(E, 2 * I, K, device="cuda", dtype=torch.int8)
    w2 = torch.zeros(E, K, I, device="cuda", dtype=torch.int8)
    w1s = torch.ones(E, 2 * I, device="cuda")
    w2s = torch.ones(E, K, device="cuda")
    router_w = torch.zeros(E, K, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        fused_moe_megakernel(
            torch.zeros(M, K, device="cuda", dtype=torch.bfloat16),
            x, w1, w2, None, None, None, w1s, w2s,
            naive=True, router_w=router_w, top_k_override=top_k,
            res=res, norm_w=torch.ones(K, device="cuda"), res_out=res,
        )


def test_gate_stacking_requires_routing_and_norm(clean_megakernel_env):
    """Empilement des gates (spec §6.2 : ROUTING → NORM → AR) — fail loud."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    M, top_k, E, I, K = 1, 8, 256, 256, 512
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w1 = torch.zeros(E, 2 * I, K, device="cuda", dtype=torch.int8)
    w2 = torch.zeros(E, K, I, device="cuda", dtype=torch.int8)
    w1s = torch.ones(E, 2 * I, device="cuda")
    w2s = torch.ones(E, K, device="cuda")
    rw = torch.zeros(E, K, device="cuda", dtype=torch.bfloat16)
    common = dict(res=res, norm_w=torch.ones(K, device="cuda"),
                  res_out=torch.empty_like(res))

    # NORM sans ROUTING
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "pair"
    envs.VLLM_MOE_MEGAKERNEL_ROUTING = False
    envs.VLLM_MOE_MEGAKERNEL_NORM = True
    envs.VLLM_MOE_MEGAKERNEL_AR = False
    with pytest.raises(AssertionError, match="ROUTING"):
        fused_moe_megakernel(
            torch.zeros(M, K, device="cuda", dtype=torch.bfloat16),
            x, w1, w2, None, None, None, w1s, w2s,
            naive=True, router_w=rw, top_k_override=top_k, **common)

    # AR sans NORM
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_ROUTING = True
    envs.VLLM_MOE_MEGAKERNEL_NORM = False
    envs.VLLM_MOE_MEGAKERNEL_AR = True
    with pytest.raises(AssertionError, match="NORM"):
        fused_moe_megakernel(
            torch.zeros(M, K, device="cuda", dtype=torch.bfloat16),
            x, w1, w2, None, None, None, w1s, w2s,
            naive=True, router_w=rw, top_k_override=top_k, **common)


def test_increment3_grid_bound_fails_loud(clean_megakernel_env):
    """Plafond de co-résidence AR : au-delà de AR_MAX_CTAS le spin peut
    deadlock entre rangs (scheduling) — fail loud, l'appelant replie."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_ROUTING = True
    envs.VLLM_MOE_MEGAKERNEL_NORM = True
    envs.VLLM_MOE_MEGAKERNEL_AR = True
    M, top_k, E, I, K = 13, 8, 256, 256, 512   # 13 × 8 = 104 CTAs > 96
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w1 = torch.zeros(E, 2 * I, K, device="cuda", dtype=torch.int8)
    w2 = torch.zeros(E, K, I, device="cuda", dtype=torch.int8)
    fake_comm = types.SimpleNamespace(
        rows=256, hidden=K, n_chunks=-(-I // MK_CI),
        data_ptr=0, peer_data_ptr=0, flag_ptr=0, peer_flag_ptr=0)
    with pytest.raises(AssertionError, match="co-résidence"):
        fused_moe_megakernel(
            torch.zeros(M, K, device="cuda", dtype=torch.bfloat16),
            x, w1, w2, None, None, None,
            torch.ones(E, 2 * I, device="cuda"),
            torch.ones(E, K, device="cuda"),
            naive=True, router_w=torch.zeros(E, K, device="cuda",
                                             dtype=torch.bfloat16),
            top_k_override=top_k,
            res=res, norm_w=torch.ones(K, device="cuda"),
            res_out=torch.empty_like(res), ar_comm=fake_comm)
    assert M * (-(-I // MK_CI)) > _ar_max_ctas()  # précondition du test
    assert _ar_max_ctas() <= 104  # résidence mesurée (borne dure)


def test_engine_site_fallback_without_prologue_inputs(
        monkeypatch, clean_megakernel_env):
    """Le site d'appel moteur (TritonExperts.apply) n'a ni residual, ni
    poids de norm, ni poids de router, ni handles IPC : gates NORM/AR/
    ROUTING demandées => repli sur la chaîne livrée, ligne de log INCLUSE
    (chaque ligne expédiée exécutée — leçon 2026-10-25)."""
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64
    # m4 (revue GLM) : la ligne de log de repli est ASSERTÉE, pas seulement
    # supposée — la leçon 2026-10-25 est qu'une ligne jamais exécutée ne
    # prouve rien.
    import vllm.model_executor.layers.fused_moe.experts.triton_moe as tm
    seen: list[str] = []
    monkeypatch.setattr(
        tm.logger, "warning_once",
        lambda msg, *a: seen.append(msg % a if a else msg))
    exp = object.__new__(TritonExperts)
    exp._lora_context = None
    exp.quant_config = type("Q", (), {"use_int8_w8a8": True})()
    monkeypatch.setattr(TritonExperts, "per_act_token_quant", True,
                        raising=False)
    monkeypatch.setattr(TritonExperts, "block_shape", None, raising=False)
    monkeypatch.setattr(TritonExperts, "w1_bias", None, raising=False)
    monkeypatch.setattr(TritonExperts, "w2_bias", None, raising=False)
    exp.quantization_emulation = False
    exp.activation_config = type("A", (), {"clamp_limit": None})()
    M, top_k, E, I, K = 2, 8, 256, 32, 256
    x = torch.zeros(M, K, device="cuda", dtype=torch.int8)
    w1 = torch.zeros(E, 2 * I, K, device="cuda", dtype=torch.int8)
    w2 = torch.zeros(E, K, I, device="cuda", dtype=torch.int8)
    ids = torch.zeros(M, top_k, device="cuda", dtype=torch.int32)

    def call():
        return exp._maybe_moe_megakernel(
            None, x, w1, w2, None, ids, torch.ones(M, 1, device="cuda"),
            None, False, None)

    # NORM demandé, non câblé au site -> repli + log
    # (raising=False : `vllm.envs` résout paresseusement — les gates sont
    # posées comme attributs de module par ce test)
    monkeypatch.setattr(envs, "VLLM_MOE_MEGAKERNEL_NORM", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_MOE_MEGAKERNEL_AR", False, raising=False)
    monkeypatch.setattr(envs, "VLLM_MOE_MEGAKERNEL_STRATEGY", "pair",
                        raising=False)
    monkeypatch.setattr(envs, "VLLM_MOE_MEGAKERNEL_ROUTING", False,
                        raising=False)
    assert call() is False
    assert any("NORM/AR" in s for s in seen), (
        f"ligne de repli NORM/AR non exécutée: {seen}")
    # ROUTING demandé (pas de router_w au site) -> repli + log
    monkeypatch.setattr(envs, "VLLM_MOE_MEGAKERNEL_NORM", False,
                        raising=False)
    monkeypatch.setattr(envs, "VLLM_MOE_MEGAKERNEL_ROUTING", True,
                        raising=False)
    assert call() is False
    assert any("routage in-kernel" in s for s in seen), (
        f"ligne de repli ROUTING non exécutée: {seen}")
    assert moe_megakernel_flags() == (True, False, False)


@triton.jit
def _copy_flags_kernel(ptr, out_ptr, n, BLOCK: tl.constexpr):
    p = tl.cast(ptr.to(tl.int64), tl.pointer_type(tl.int32))
    offs = tl.arange(0, BLOCK)
    for base in range(0, n, BLOCK):
        o = base + offs
        tl.store(out_ptr + o, tl.load(p + o, mask=o < n, other=0),
                 mask=o < n)


def _mk_two_rank_worker(rank, world, port, outdir, n_timed, n_burst):
    """Module-level pour spawn (picklable) ; résultats en FICHIERS (pas de
    mp.Queue — mesuré 2026-10-22 : EOFError sur le resource_sharer).

    Deux phases : (A) `n_timed` appels chronométrés (sync par appel) ;
    (B) `n_burst` appels ENCHAÎNÉS sans sync, x RE-TIRÉ à chaque appel.
    La phase B est ce qui peut falsifier la course de réutilisation du slot
    entre appels (revue GLM 2026-10-27 M1 : avec x constant + syncs, la
    batterie ne pouvait pas échouer sur B1 — la propriété qui tue en
    production était précisément celle que le test ne pouvait pas manquer).
    """
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = "routing"
    envs.VLLM_MOE_MEGAKERNEL_ROUTING = True
    envs.VLLM_MOE_MEGAKERNEL_NORM = True
    envs.VLLM_MOE_MEGAKERNEL_AR = True
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = 64

    M, top_k, E, I, K = 1, 8, 256, 256, 2048   # c1 réel TP=2
    torch.manual_seed(7)  # poids/residual/router IDENTIQUES des deux côtés
    w1 = torch.randint(-127, 128, (E, 2 * I, K), device=dev,
                       dtype=torch.int8)
    w2 = torch.randint(-127, 128, (E, K, I), device=dev, dtype=torch.int8)
    w1s = (torch.rand(E, 2 * I, device=dev) * 0.02 + 0.001)
    w2s = (torch.rand(E, K, device=dev) * 0.02 + 0.001)
    res = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.2
    norm_w = torch.randn(K, device=dev).float() * 0.5 + 1.0
    router_w = torch.randn(E, K, device=dev, dtype=torch.bfloat16) * 0.02

    n_chunks = -(-I // MK_CI)
    comm = MoeMegakernelComm(dist.group.WORLD, M, K, n_chunks)
    out = torch.zeros(M, K, device=dev, dtype=torch.bfloat16)
    res_out = torch.empty(M, K, device=dev, dtype=torch.bfloat16)
    dbg_q = torch.empty(M, K, device=dev, dtype=torch.int8)
    dbg_scale = torch.zeros(M, device=dev)
    dbg_ids = torch.zeros(M, top_k, device=dev, dtype=torch.int32)
    dbg_w = torch.zeros(M, top_k, device=dev)

    total = n_timed + n_burst
    times, recs = [], []
    for k in range(total):
        # x RE-TIRÉ à chaque appel (shard propre au rang) : une lecture
        # déchirée du slot entre appels mélange deux x différents et est
        # alors DÉTECTABLE bit-exact sur res_out.
        torch.manual_seed(1000 + 100 * rank + k)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
        timed = k < n_timed
        if timed:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        fused_moe_megakernel(
            out, x, w1, w2, None, None, None, w1s, w2s,
            naive=True, router_w=router_w, top_k_override=top_k,
            res=res, norm_w=norm_w, eps=1e-6, res_out=res_out,
            dbg_scale=dbg_scale, dbg_q=dbg_q,
            dbg_ids=dbg_ids, dbg_w=dbg_w, ar_comm=comm)
        if timed:
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e6)
        # clones ASYNCHRONES sur le flux (aucun sync dans la rafale B)
        recs.append((x, res_out.clone(), dbg_q.clone(), dbg_scale.clone(),
                     dbg_ids.clone(), dbg_w.clone(), out.clone()))
    torch.cuda.synchronize()

    n_flags = M * n_chunks * FLAG_ELEMS
    flags = torch.empty(n_flags, device=dev, dtype=torch.int32)
    _copy_flags_kernel[((n_flags + 1023) // 1024,)](
        comm.flag_ptr, flags, n_flags, BLOCK=1024)
    torch.cuda.synchronize()
    save = {
        "rank": rank,
        "res": res.cpu(),
        "norm_w": norm_w.cpu(),
        "flags": flags.cpu(),
        "times": times,
        "recs": [tuple(t.cpu() for t in r) for r in recs],
    }
    if rank == 0:
        # poids (identiques des deux côtés, seed 7) pour la référence
        # d'experts côté parent (revue GLM M2 : sous AR, `out` doit avoir
        # une RÉFÉRENCE, pas seulement l'accord inter-rangs)
        save["w1"] = w1.cpu()
        save["w2"] = w2.cpu()
        save["w1s"] = w1s.cpu()
        save["w2s"] = w2s.cpu()
    torch.save(save, f"{outdir}/rank{rank}.pt")
    dist.destroy_process_group()


class TestIncrement3TwoRank:
    """INC 3 : AR 2 rangs in-kernel, méthode 2b — exact JUSQU'À la requant
    finale vs la somme fp32 exacte, accord inter-rangs, flags par slot
    (publication ET consommation), et réutilisation du slot entre appels
    falsifiée (x varié + rafale sans sync).

    Opt-in (env `MOEMK_2GPU_TEST=1`) : exige une paire XGMI (sur une paire
    PCIe les atomiques entiers cross-device du spin ne sont pas garantis —
    le test pendrait)."""

    @pytest.mark.skipif(
        os.environ.get("MOEMK_2GPU_TEST") != "1",
        reason="set MOEMK_2GPU_TEST=1 on an XGMI pair",
    )
    def test_increment3_two_ranks(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            pytest.skip("needs 2 GPUs")
        try:
            import vllm._custom_ops as _ops
            if not hasattr(_ops, "allocate_shared_buffer_and_handle"):
                pytest.skip("vllm._C lacks the shared-buffer IPC ops")
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"vllm._custom_ops unavailable: {exc}")
        import torch.multiprocessing as mp

        n_timed, n_burst = 8, 16
        total = n_timed + n_burst
        ctx = mp.get_context("spawn")
        outdir = os.environ.get("MOEMK_TEST_OUT", "/tmp/moemk-2rank")
        os.makedirs(outdir, exist_ok=True)
        procs = [
            ctx.Process(target=_mk_two_rank_worker,
                        args=(r, 2, 29531, outdir, n_timed, n_burst))
            for r in (0, 1)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=300)
        hung = [p for p in procs if p.is_alive()]
        for p in hung:
            p.kill()
        assert not hung, (
            "worker(s) en SPIN (deadlock de rendezvous ?) — kill après 300s")
        assert all(p.exitcode == 0 for p in procs), (
            f"worker exit codes: {[p.exitcode for p in procs]}")
        got = {r: torch.load(f"{outdir}/rank{r}.pt", weights_only=False)
               for r in (0, 1)}

        # --- flags par (rangée, chunk) : moitié PUBLICATION du handshake ---
        # élément 0 = flag de publication (séquence dérivée par slot —
        # exactement UN xchg par slot par appel : total, ni plus ni moins) ;
        # éléments 1+ = padding 256 B (vierge).  La moitié CONSOMMATION est
        # le double-tampon ping-pong (pas de compteur ici) — falsifiée par
        # la rafale à x varié ci-dessous.
        # Un flag par rangée ferait xchg la séquence n_chunks× (corruption).
        for rank in (0, 1):
            fl = got[rank]["flags"]
            slots = fl.view(-1, FLAG_ELEMS)
            assert (slots[:, 0] == total).all(), (
                f"rank {rank}: flag publication != {total}: "
                f"{slots[:, 0].tolist()}")
            assert (slots[:, 1:] == 0).all(), (
                f"rank {rank}: padding de flag non nul")

        res0, w0 = got[0]["res"], got[0]["norm_w"]
        # référence d'experts (M2) : poids sauvegardés par le rang 0, sur
        # GPU pour les ops de quant (même régime que les tests inc 2)
        w1 = got[0]["w1"].cuda()
        w2 = got[0]["w2"].cuda()
        w1s = got[0]["w1s"].cuda()
        w2s = got[0]["w2s"].cuda()

        flips_total = 0
        for k in range(total):
            for rank in (0, 1):
                x_self = got[rank]["recs"][k][0]
                x_peer = got[1 - rank]["recs"][k][0]
                q_ref, scale_ref, res_ref, _ = reference_norm_chain(
                    x_self, res0, w0, 1e-6, peer=x_peer)
                (_x, res_out_k, dbg_q_k, dbg_scale_k,
                 dbg_ids_k, dbg_w_k, out_k) = got[rank]["recs"][k]
                # 1. res_out BIT-EXACT — un slot déchiré entre appels
                #    (x_k mélangé à x_{k+1}) casse CETTE égalité
                assert torch.equal(res_out_k, res_ref), (
                    f"rank {rank} call {k}: res_out != contrat "
                    f"(slot déchiré entre appels ?)")
                # 2. scale : classe-3 (ordre de réduction de var)
                assert torch.allclose(dbg_scale_k, scale_ref[:, 0],
                                      rtol=1e-4, atol=1e-8), (
                    f"rank {rank} call {k}: scale hors contrat")
                # 3. méthode 2b : q EXACT jusqu'à la requant finale (±1 LSB)
                flips = (dbg_q_k.int() - q_ref.int()).abs()
                assert (flips <= 1).all(), (
                    f"rank {rank} call {k}: q diverge de >1 LSB: {flips.max()}")
                flips_total += int((flips > 0).sum())
                # 4. M2 : le travail d'expert a une RÉFÉRENCE sous AR
                ref_acc = reference_experts_from_q(
                    q_ref.cuda(), scale_ref.cuda(), w1, w2, w1s, w2s,
                    dbg_ids_k.cuda(), dbg_w_k.cuda())
                ref_out = _requant_roundtrip(ref_acc)
                err = _rel_err(out_k.cuda(), ref_out)
                assert err < 0.03, (
                    f"rank {rank} call {k}: expert-work rel_err={err:.4f}")
            # 5. ACCORD INTER-RANGS par appel
            out0 = got[0]["recs"][k][6].float()
            out1 = got[1]["recs"][k][6].float()
            diff = (out0 - out1).abs().max()
            scale = out0.abs().max().clamp_min(1e-6)
            assert float(diff / scale) < 2e-3, (
                f"call {k}: les rangs divergent: {float(diff / scale):.4f}")
            assert torch.equal(got[0]["recs"][k][2], got[1]["recs"][k][2]), (
                f"call {k}: les rangs divergent sur q")
        print(f"q +/-1 LSB flips (total {total} appels x 2 rangs) : "
              f"{flips_total}")
        # plafond de flips (revue mimo : « 0/2048 » est une OBSERVATION, le
        # gate doit être un plafond — une régression à des centaines de
        # flips ±1 LSB ne doit pas passer) : ≤ 1 % des éléments.
        n_elems = total * 2 * got[0]["recs"][0][2].numel()
        assert flips_total <= n_elems // 100, (
            f"trop de flips requant: {flips_total}/{n_elems}")

        # 6. timing (rapporté — borne, pas un gate).  Le wall d'un appel
        #    inclut le SKEW d'amorçage entre les processus rangs (le spin
        #    absorbe le skew en temps d'attente) : min sur N appels = le
        #    meilleur couplage observé, médiane = le régime courant.
        tmin = max(min(got[r]["times"]) for r in (0, 1))
        tmed = max(statistics.median(got[r]["times"]) for r in (0, 1))
        print(f"AR in-kernel (M=1 c1) : min {tmin:.1f} µs / méd {tmed:.1f} µs "
              f"(max des rangs, {n_timed} appels chronométrés)")
        for r in (0, 1):
            print(f"  rank {r} times: "
                  f"{[round(t, 1) for t in got[r]['times']]}")
        assert got[0]["flags"].numel() == got[1]["flags"].numel()


# ---------------------------------------------------------------------------
# INC-A (tour 3, mandat MFMA — TOUR3-FULL-FORWARD-DESIGN.md §3.4)
# ---------------------------------------------------------------------------
_MK_SIG = {
    "x_ptr": "*bf16", "x_scale_ptr": "*fp32",
    "w1_ptr": "*i8", "w1_scale_ptr": "*fp32",
    "w2_ptr": "*i8", "w2_scale_ptr": "*fp32",
    "topk_w_ptr": "*fp32", "topk_ids_ptr": "*i32",
    "sorted_token_ids_ptr": "*i32", "expert_ids_ptr": "*i32",
    "out_acc_ptr": "*fp32", "num_valid": "i32",
    "router_w_ptr": "*bf16", "dbg_ids_ptr": "*i32", "dbg_w_ptr": "*fp32",
    "stride_xm": "i32", "stride_w1e": "i32", "stride_w1n": "i32",
    "stride_w2e": "i32", "stride_w2k": "i32",
    "res_ptr": "*bf16", "res_out_ptr": "*bf16", "norm_w_ptr": "*fp32",
    "eps": "fp32", "dbg_scale_ptr": "*fp32", "dbg_q_ptr": "*i8",
    "slot_ptr": "i64", "peer_x_ptr": "i64",
    "flag_ptr": "i64", "peer_flag_ptr": "i64",
}


def _compile_asm(fn, sig, constexprs, num_warps, num_stages):
    """Compile pour gfx90a et retourne l'asm — méthode du smoke
    `moe_megakernel_smoke.py` (ASTSource + triton_compile ; compile-only,
    pas de GPU requis).  Piège tour 2 : ASTSource n'applique PAS les défauts
    des constexprs — tout est explicite."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    names = list(fn.arg_names)
    sig = {k: v for k, v in sig.items() if k in names}
    src = ASTSource(fn=fn, signature=sig, constexprs=constexprs)
    c = triton_compile(src, target=GPUTarget("hip", "gfx90a", 32),
                       options={"num_warps": num_warps,
                                "num_stages": num_stages})
    return c.asm.get("amdgcn", "") or ""


def test_asm_mfma_no_vdot4():
    """Mandat opérateur (2026-10-27) : les dots des kernels du megakernel
    sont en v_mfma **K>=16 par instruction** — AUCUN v_dot4.  Sans ce test la
    revendication MFMA n'est pas prouvée : les dots tombent silencieusement
    en v_dot4 quand BM<16 ou contraction <16 (mesuré tour 1 : 6-19x plus
    lent ; smoke campagne : BM=1/CI=8 = 68-544 v_dot4, BM=16/CI=32 = 288-560
    v_mfma et 0 v_dot4)."""
    import re

    from vllm.model_executor.layers.fused_moe import moe_megakernel as mk

    base = {"top_k": 8, "K": 2048, "I": 256}
    cases = []

    # 1. routing + norm + ar (le kernel phare des incréments 1-3), config
    #    de lancement réelle (launcher : BM=MK_BM, CI=MK_CI, BN2=MK_BN2,
    #    num_warps=4, num_stages=1).
    cases.append((
        "routing+norm+ar", mk.qwen3_moe_megakernel, dict(_MK_SIG),
        {**base, "BM": MK_BM, "BKO": 128, "CI": MK_CI, "BN2": MK_BN2,
         "NAIVE": True, "ROUTING": True, "RENORM": True, "E": 256,
         "NORM": True, "AR": True, "FLAG_ELEMS_C": 64}, 4, 1))
    # 2. atomic tour 1 (chemin non-routing, x int8) — config du launcher.
    sig = dict(_MK_SIG)
    sig["x_ptr"] = "*i8"
    cases.append((
        "atomic-tour1", mk.qwen3_moe_megakernel, sig,
        {**base, "BM": MK_BM, "BKO": 128, "CI": MK_CI, "BN2": MK_BN2,
         "NAIVE": True, "ROUTING": False, "RENORM": True, "E": 256,
         "NORM": False, "AR": False, "FLAG_ELEMS_C": 64}, 4, 2))
    # 3. pair (v1) — config du launcher (BM=16, BN2=64, nw=8, ns=1).
    sig = dict(_MK_SIG)
    sig["x_ptr"] = "*i8"
    sig["c3_ptr"] = "*bf16"
    sig.pop("out_acc_ptr")
    sig["stride_c3m"] = "i32"
    cases.append((
        "pair-v1", mk.qwen3_moe_pair_fusion_kernel, sig,
        {**base, "BM": MK_BM, "BKO": 128, "BN2": MK_BN2, "NAIVE": True},
        8, 1))

    for name, fn, sig, cst, nw, ns in cases:
        asm = _compile_asm(fn, sig, cst, nw, ns)
        mnems = sorted(set(re.findall(r"v_mfma_[a-z0-9_]+", asm)))
        n_dot4 = asm.count("v_dot4")
        print(f"asm {name}: mfma={mnems} v_dot4 x{n_dot4}")
        assert mnems, (
            f"{name}: AUCUN v_mfma dans le codegen — les dots sont tombés "
            f"en micro-dots (BM<16 ou contraction <16 ?)")
        assert n_dot4 == 0, (
            f"{name}: v_dot4 présent {n_dot4}x — mandat MFMA violé")
        # K>=16 par instruction : le 3e nombre du mnémonique
        # (v_mfma_i32_16x16x16i8 -> K=16 ; v_mfma_i32_32x32x8i8 -> K=8).
        for m in mnems:
            mt = re.search(r"_(\d+)x(\d+)x(\d+)", m)
            assert mt, f"{name}: mnémonique MFMA illisible: {m}"
            assert int(mt.group(3)) >= 16, (
                f"{name}: {m} a K={mt.group(3)} < 16 par instruction — "
                f"mandat « v_mfma K>=16 » violé")

    # MUTATION (revue mimo M3) : le test doit pouvoir DISCORDER — la
    # configuration tour-1 BM=1/CI=8 doit être vue en v_dot4 (mesuré au
    # smoke : 68-544 v_dot4, 0 v_mfma).  Sans cette branche négative, un
    # test ASM qui passe dans les deux cas ne prouverait rien.
    sig = dict(_MK_SIG)
    sig["x_ptr"] = "*i8"
    asm_bad = _compile_asm(
        mk.qwen3_moe_megakernel, sig,
        {**base, "BM": 1, "BKO": 128, "CI": 8, "BN2": MK_BN2,
         "NAIVE": True, "ROUTING": False, "RENORM": True, "E": 256,
         "NORM": False, "AR": False, "FLAG_ELEMS_C": 64}, 4, 2)
    n_mfma_bad = asm_bad.count("v_mfma")
    n_dot4_bad = asm_bad.count("v_dot4")
    print(f"asm mutation BM=1/CI=8 (attendu v_dot4) : mfma x{n_mfma_bad} "
          f"v_dot4 x{n_dot4_bad}")
    assert n_dot4_bad > 0, (
        "mutation: BM=1/CI=8 n'émet plus de v_dot4 — le test ASM perd sa "
        "capacité à discorder (ou le codegen a changé : re-évaluer le mandat)")


# ===========================================================================
# stratégie `tree` (v3 — ANTIATOM-DESIGN.md) : zéro atomic.
# Contrat aux shapes RÉELLES avec les échelles au LAYOUT RÉEL du checkpoint
# quark [E, N, 1] 3-D (leçon de la gate muette n°2, commit 06d240d67e) ;
# déterminisme bit-exact ; mutations FALSIFIABLES isolées (chaque passe
# prouvée consommée) ; gate codegen « aucun atomic dans le codegen tree »
# avec contrôle NÉGATIF (le kernel `atomic` doit EN contenir — sinon le test
# ne peut pas discorder).
# ===========================================================================
from vllm.model_executor.layers.fused_moe.moe_megakernel import (
    MK_TREE_BKO,
    MK_TREE_CI,
    _w2_load_k0,
    moe_megakernel_call_stats,
    moe_megakernel_record_call,
    moe_megakernel_reset_call_stats,
    moe_megakernel_reduce_kernel,
    normalize_w_scale,
    qwen3_moe_mk_tree_pass1_kernel,
    qwen3_moe_mk_tree_pass2_kernel,
)
from vllm.model_executor.layers.fused_moe import moe_megakernel as mkmod


def _tree_set_gates(strategy="tree", max_tokens="128"):
    # auto-portant : ÉCRASE les deux canaux (os.environ d'abord — il gagne)
    # y compris les gates de prologue qui fuient depuis les tests INC 1-3
    # (ROUTING/NORM/AR laissées à 1 par un test précédent = le site entre en
    # mode routing et demande router_w — pollution d'ordre de suite).
    # ⚠ TREE_TABLE est épinglé à 1 : les tests tournent DANS le pod, dont
    # l'environnement de processus porte l'ENV DU BRAS (mesuré 2026-10-30 :
    # le bras B4r porte TREE_TABLE=0, qui faisait tout le suite basculer en
    # repli:knob-off — classe « fuites d'env » à l'envers).  Contexte de
    # test = table activée ; les tests de knob posent 0 explicitement.
    os.environ["VLLM_MOE_MEGAKERNEL"] = "1"
    os.environ["VLLM_MOE_MEGAKERNEL_STRATEGY"] = strategy
    os.environ["VLLM_MOE_MEGAKERNEL_MAX_TOKENS"] = max_tokens
    os.environ["VLLM_MOE_MEGAKERNEL_TREE_TABLE"] = "1"
    for name in ("VLLM_MOE_MEGAKERNEL_ROUTING", "VLLM_MOE_MEGAKERNEL_NORM",
                 "VLLM_MOE_MEGAKERNEL_AR"):
        os.environ[name] = "0"
    from vllm import envs
    envs.VLLM_MOE_MEGAKERNEL = True
    envs.VLLM_MOE_MEGAKERNEL_STRATEGY = strategy
    envs.VLLM_MOE_MEGAKERNEL_MAX_TOKENS = int(max_tokens)
    envs.VLLM_MOE_MEGAKERNEL_TREE_TABLE = True
    envs.VLLM_MOE_MEGAKERNEL_ROUTING = False
    envs.VLLM_MOE_MEGAKERNEL_NORM = False
    envs.VLLM_MOE_MEGAKERNEL_AR = False


@pytest.fixture()
def clean_megakernel_env(monkeypatch):
    """HERMÉTISME AU POD (leçon mesurée 2026-10-31, suite c128) :
    `_env_flag/_env_str/_env_int` lisent ``os.environ`` EN PREMIER, et
    l'env du processus du POD porte l'ENV DU BRAS
    (``VLLM_MOE_MEGAKERNEL_STRATEGY=tree``, ``MAX_TOKENS=256`` — mesuré sur
    le pod pdtesta).  Les tests qui posent les gates dans le canal de test
    (``envs``) ne sont donc JAMAIS lus tant que ces clés existent dans
    os.environ — 8 tests basculaient de chemin sans le savoir (classe
    « fuites d'env », déjà rencontrée à l'envers le 2026-10-30).

    Ce fixture RETIRE les clés du bras (monkeypatch = revertible) pour que
    le canal ``envs`` de chaque test soit effectivement lu.  Les tests qui
    pilotent os.environ explicitement (``_tree_set_gates``) n'ont pas besoin
    de ce fixture et restent inchangés."""
    for k in ("VLLM_MOE_MEGAKERNEL", "VLLM_MOE_MEGAKERNEL_STRATEGY",
              "VLLM_MOE_MEGAKERNEL_MAX_TOKENS",
              "VLLM_MOE_MEGAKERNEL_TREE_TABLE",
              "VLLM_MOE_MEGAKERNEL_ROUTING", "VLLM_MOE_MEGAKERNEL_NORM",
              "VLLM_MOE_MEGAKERNEL_AR", "VLLM_MOE_MEGAKERNEL_INT8_OUT",
              "VLLM_MOE_MEGAKERNEL_AR_MAX_CTAS"):
        monkeypatch.delenv(k, raising=False)


def _tree_problem(M, top_k, E, I, K, scale_3d=True):
    """Échelles poids au layout RÉEL quark [E, N, 1] (scale_3d=True) — la
    forme que le loader produit réellement ; sinon [E, N] 2-D (contrôle)."""
    x, w1, w2, w1s, w2s, ids, wts = make_problem(M, top_k, E, I, K)
    if scale_3d:
        w1s = w1s.unsqueeze(-1).contiguous()
        w2s = w2s.unsqueeze(-1).contiguous()
    return x, w1, w2, w1s, w2s, ids, wts


def _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sorted_ids,
                   expert_ids, *, pass1_fn=None, pass2_fn=None,
                   reduce_fn=None, mid_bf16=False, local_tiles=None,
                   pass2_cfg=None, cfg=None, w2ck=None, w2pipe=None,
                   qstage=None, quant_fn=None, prefetch=None):
    """Les 3 passes `tree` avec kernels remplaçables (harnais de mutation).
    Reproduit EXACTEMENT le launcher — `test_tree_pipeline_matches_launcher`
    le prouve bit-exact ; sans cette preuve les mutants ne diraient rien.
    `mid_bf16` = canal MID_BF16 (stockage bf16 de l'intermédiaire) ;
    `cfg` = TreeTileConfig forcée (None = sélection table du launcher) ;
    `pass2_cfg` (None = sélection du launcher) force un régime de lancement
    pass2 ; `local_tiles` force le groupement de tuiles — la couverture
    (« au moins une fois » : tout trou de couverture = NaN) est jugée par
    le poison NaN.  `qstage` (None = la constante module MK_TREE_QSTAGE,
    comme le launcher) pilote l'arm staging propre (P1+P2+P3) :
    quant externalisé + tuiles w2 empaquetées ; `quant_fn` = kernel de
    quant remplaçable (harnais de mutation).  `prefetch` (None = la
    constante module MK_TREE_PREFETCH, comme le launcher) pilote l'arm
    préchargement inter-tuile (double-buffer ping-pong des dalles w2) —
    même résolution que le launcher : (BN2, nw2) effectifs via
    `tree_prefetch_config` (budget 2 dalles <= 32 Ko + 2 WG/CU), bras
    inerte si LOCAL_TILES=1, refus fail loud si W2CK<I (exclusif).
    """
    from vllm.model_executor.layers.quantization.utils.int8_utils import (
        per_token_quant_int8,
    )
    M, K = x.shape
    top_k = ids.size(1)
    I = w2.size(2)
    tcfg = (mkmod.tree_select_config(M, naive, w1.size(0), I, K)
            if cfg is None else cfg)
    CI, BM, BKO = min(tcfg.CI, I), tcfg.BM, tcfg.BKO
    n_chunks = triton.cdiv(I, CI)
    num_pairs = M * top_k
    w1s2 = normalize_w_scale(w1s)
    w2s2 = normalize_w_scale(w2s)
    xq, xs = per_token_quant_int8(x)
    s1 = sorted_ids if sorted_ids is not None else ids
    e1 = expert_ids if expert_ids is not None else ids
    n_blocks = num_pairs if naive else triton.cdiv(sorted_ids.size(0), BM)
    assert e1.numel() == n_blocks, (
        f"harnais: align/grille desynchronises ({e1.numel()} vs "
        f"{n_blocks}, BM={BM}) — cf. garde du launcher")
    mid_ws = torch.empty((num_pairs, I), device=x.device,
                         dtype=(torch.bfloat16 if mid_bf16
                                else torch.float32))
    ws = torch.empty((num_pairs, K), device=x.device, dtype=torch.bfloat16)
    p1 = pass1_fn or qwen3_moe_mk_tree_pass1_kernel
    p1[(n_blocks, n_chunks)](
        xq, xs, w1, w1s2, mid_ws, s1, e1, num_pairs,
        xq.stride(0), w1.stride(0), w1.stride(1),
        top_k=top_k, K=K, I=I, BM=BM, BKO=BKO, CI=CI,
        NAIVE=naive, MID_BF16=mid_bf16, num_warps=tcfg.nw1,
        num_stages=tcfg.ns1)
    if qstage is None:
        qstage = mkmod.MK_TREE_QSTAGE
    if qstage:
        q_ws = torch.empty((num_pairs, I), device=x.device, dtype=torch.int8)
        srow = torch.empty((num_pairs,), device=x.device)
        pq = quant_fn or mkmod.qwen3_moe_mk_tree_quant_kernel
        pq[(n_blocks,)](
            mid_ws, q_ws, srow, s1, e1, num_pairs,
            top_k=top_k, K=K, I=I, BM=BM,
            NAIVE=naive, MID_BF16=mid_bf16, num_warps=2, num_stages=1)
    else:
        q_ws, srow = mid_ws, wts
    p2 = pass2_fn or qwen3_moe_mk_tree_pass2_kernel
    bn2, _lt_cfg, nw2, ns2 = (pass2_cfg
                              or (tcfg.BN2, tcfg.LOCAL_TILES,
                                  tcfg.nw2, tcfg.ns2))
    w2ck_eff = (tcfg.W2CK if w2ck is None else w2ck) or I
    pf = mkmod.MK_TREE_PREFETCH if prefetch is None else prefetch
    # même garde que le launcher (exclusif chunking/préchargement)
    assert not (pf and w2ck_eff < I), (
        f"harnais: PREFETCH avec W2CK={w2ck_eff} < I={I} — exclusif "
        "(miroir de la garde fail loud du launcher)")
    # arm PREFETCH : (BN2, nw2) effectifs (budget 2 dalles <= 32 Ko +
    # 2 WG/CU) — même fonction ET même prédicat que le launcher (bras
    # inerte LT=1).
    lt_req = local_tiles if local_tiles is not None else _lt_cfg
    if pf and w2ck_eff == I and (lt_req is None or lt_req >= 2):
        bn2, nw2 = mkmod.tree_prefetch_config(bn2, nw2, I)
    n_tiles = triton.cdiv(K, bn2)
    # LOCAL_TILES consommé dans les DEUX régimes (None = n_tiles entier,
    # grille 1-D ; 1 = grille 2-D ; sinon groupes) — même résolution que le
    # launcher (garde anti-harnais-faux).
    if local_tiles is not None:
        # régime forcé (couverture de tuiles) : groupes de `local_tiles`
        assert n_tiles % local_tiles == 0, (
            f"local_tiles={local_tiles} doit diviser n_tiles={n_tiles}")
        lt = local_tiles
        grid2 = (n_blocks, triton.cdiv(n_tiles, lt))
    else:
        lt = n_tiles if _lt_cfg is None else _lt_cfg
        grid2 = ((n_blocks,) if lt == n_tiles
                 else (n_blocks, triton.cdiv(n_tiles, lt)))
    p2[grid2](
        mid_ws, w2, w2s2, wts, q_ws, srow, ws, s1, e1, num_pairs,
        w2.stride(0), w2.stride(1),
        top_k=top_k, K=K, I=I, BM=BM, BN2=bn2,
        LOCAL_TILES=lt, NAIVE=naive, MID_BF16=mid_bf16,
        # L1 : même normalisation que le launcher (W2CK 0 => I = r10).
        W2CK=w2ck_eff,
        W2PIPE=tcfg.W2PIPE if w2pipe is None else w2pipe,
        QSTAGE=qstage, PREFETCH=pf,
        num_warps=nw2, num_stages=ns2)
    rd = reduce_fn or moe_megakernel_reduce_kernel
    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    rd[(M, triton.cdiv(K, 64))](ws, out, top_k=top_k, K=K, BLOCK=64,
                                OUT_FP32=False, num_warps=4)
    torch.cuda.synchronize()
    return out


# --- mutants isolés (copies du kernel sain + UNE mutation nommée) ----------
@triton.jit
def _mut_pass1_drop_half_cols(
    x_ptr, x_scale_ptr, w1_ptr, w1_scale_ptr, mid_ws_ptr,
    sorted_token_ids_ptr, expert_ids_ptr, num_valid,
    stride_xm, stride_w1e, stride_w1n,
    top_k: tl.constexpr, K: tl.constexpr, I: tl.constexpr,
    BM: tl.constexpr, BKO: tl.constexpr, CI: tl.constexpr,
    NAIVE: tl.constexpr, MID_BF16: tl.constexpr,
):
    """MUTANT : la moitié haute des colonnes de CHAQUE chunk est annulée
    dans le store de pass1 — si la sortie ne bouge pas, le store de pass1
    n'est pas consommé (pass1 sans mutant = la passe non couverte, revue
    deepseek W2)."""
    pid = tl.program_id(0)
    chunk = tl.program_id(1)
    e = tl.load(expert_ids_ptr + pid)
    if e < 0:
        return
    e64 = e.to(tl.int64)
    offs_pair = pid * BM + tl.arange(0, BM)
    if NAIVE:
        pairs = tl.where(offs_pair % BM == 0, offs_pair // BM, num_valid)
    else:
        pairs = tl.load(sorted_token_ids_ptr + offs_pair)
    valid = pairs < num_valid
    pairs_i64 = pairs.to(tl.int64)
    tokens = pairs // top_k
    x_rows = x_ptr + tokens.to(tl.int64) * stride_xm
    sx = tl.load(x_scale_ptr + tokens.to(tl.int64), mask=valid, other=0.0)
    offs_i = chunk * CI + tl.arange(0, CI)
    offs_k = tl.arange(0, BKO)
    acc_g = tl.zeros((BM, CI), dtype=tl.float32)
    acc_u = tl.zeros((BM, CI), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BKO)):
        xk = tl.load(x_rows[:, None] + (k * BKO + offs_k)[None, :],
                     mask=valid[:, None], other=0)
        wg = tl.load(w1_ptr + e64 * stride_w1e
                     + offs_i[None, :] * stride_w1n
                     + (k * BKO + offs_k)[:, None])
        acc_g += tl.dot(xk, wg)
        wu = tl.load(w1_ptr + e64 * stride_w1e
                     + (I + offs_i)[None, :] * stride_w1n
                     + (k * BKO + offs_k)[:, None])
        acc_u += tl.dot(xk, wu)
    s1g = tl.load(w1_scale_ptr + e64 * (2 * I) + offs_i)
    s1u = tl.load(w1_scale_ptr + e64 * (2 * I) + I + offs_i)
    acc_g = acc_g * s1g * sx[:, None]
    acc_u = acc_u * s1u * sx[:, None]
    mid = (acc_g * tl.sigmoid(acc_g)) * acc_u
    mid = tl.where((offs_i % CI)[None, :] >= CI // 2, 0.0, mid)   # MUTATION
    if MID_BF16:
        tl.store(mid_ws_ptr + pairs_i64[:, None] * I + offs_i[None, :],
                 mid.to(tl.bfloat16), mask=valid[:, None])
    else:
        tl.store(mid_ws_ptr + pairs_i64[:, None] * I + offs_i[None, :], mid,
                 mask=valid[:, None])


@triton.jit
def _mut_pass2_drop_half_i(
    mid_ws_ptr, w2_ptr, w2_scale_ptr, topk_w_ptr, q_ws_ptr, srow_ptr,
    ws_ptr,
    sorted_token_ids_ptr, expert_ids_ptr, num_valid,
    stride_w2e, stride_w2k,
    top_k: tl.constexpr, K: tl.constexpr, I: tl.constexpr,
    BM: tl.constexpr, BN2: tl.constexpr, LOCAL_TILES: tl.constexpr,
    NAIVE: tl.constexpr, MID_BF16: tl.constexpr,
    # miroir de la signature du kernel sain (harnais passe W2CK/W2PIPE) —
    # le mutant ne mute que le chemin r10 plein-I (W2CK=I), ces args sont
    # donc inertes par construction.
    W2CK: tl.constexpr, W2PIPE: tl.constexpr, QSTAGE: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    """MUTANT : la moitié haute de l'intermédiaire (I/2:I) est annulée avant
    le quant — si la sortie ne bouge pas, le dot ne consomme pas tout I."""
    pid = tl.program_id(0)
    tile0 = tl.program_id(1) * LOCAL_TILES
    offs_pair = pid * BM + tl.arange(0, BM)
    if NAIVE:
        pairs = tl.where(offs_pair % BM == 0, offs_pair // BM, num_valid)
    else:
        pairs = tl.load(sorted_token_ids_ptr + offs_pair)
    valid = pairs < num_valid
    pairs_i64 = pairs.to(tl.int64)
    tokens = pairs // top_k
    wt = tl.load(topk_w_ptr + pairs_i64, mask=valid, other=0.0)
    e = tl.load(expert_ids_ptr + pid)
    e64 = e.to(tl.int64)
    offs_i_full = tl.arange(0, I)
    mid = tl.load(mid_ws_ptr + pairs_i64[:, None] * I + offs_i_full[None, :],
                  mask=valid[:, None], other=0.0)
    if MID_BF16:
        mid = mid.to(tl.float32)
    mid = tl.where(offs_i_full[None, :] >= I // 2, 0.0, mid)   # MUTATION
    amax = tl.maximum(tl.max(tl.abs(mid), axis=1), 1e-10)
    s_row = amax / 127.0
    q = _round_i8(mid * (127.0 / amax)[:, None])
    offs_t = tl.arange(0, BN2)
    for tt in range(0, LOCAL_TILES):
        o = (tile0 + tt) * BN2 + offs_t
        m_o = o < K
        s2 = tl.load(w2_scale_ptr + e64 * K + o, mask=m_o, other=0.0)
        w2t = tl.load(w2_ptr + e64 * stride_w2e
                      + offs_i_full[:, None]
                      + o[None, :] * stride_w2k)
        acc2 = tl.zeros((BM, BN2), dtype=tl.float32) + tl.dot(q, w2t)
        contrib = acc2 * (s_row * wt)[:, None] * s2[None, :]
        tl.store(ws_ptr + pairs_i64[:, None] * K + o[None, :], contrib,
                 mask=valid[:, None] & m_o[None, :])


@triton.jit
def _mut_pass2_scale_squared(
    mid_ws_ptr, w2_ptr, w2_scale_ptr, topk_w_ptr, q_ws_ptr, srow_ptr,
    ws_ptr,
    sorted_token_ids_ptr, expert_ids_ptr, num_valid,
    stride_w2e, stride_w2k,
    top_k: tl.constexpr, K: tl.constexpr, I: tl.constexpr,
    BM: tl.constexpr, BN2: tl.constexpr, LOCAL_TILES: tl.constexpr,
    NAIVE: tl.constexpr, MID_BF16: tl.constexpr,
    W2CK: tl.constexpr, W2PIPE: tl.constexpr, QSTAGE: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    """MUTANT : l'échelle per-token est MULTIPLIÉE PAR UN FACTEUR CONSTANT
    (2·s_row) — drift ≈ 1 par construction (revue deepseek W3 : le mutant
    s_row² a une sensibilité qui dépend des données : s_row → 0 rend la
    mutation invisible).  Si la sortie ne bouge pas, l'échelle n'est pas
    consommée."""
    pid = tl.program_id(0)
    tile0 = tl.program_id(1) * LOCAL_TILES
    offs_pair = pid * BM + tl.arange(0, BM)
    if NAIVE:
        pairs = tl.where(offs_pair % BM == 0, offs_pair // BM, num_valid)
    else:
        pairs = tl.load(sorted_token_ids_ptr + offs_pair)
    valid = pairs < num_valid
    pairs_i64 = pairs.to(tl.int64)
    tokens = pairs // top_k
    wt = tl.load(topk_w_ptr + pairs_i64, mask=valid, other=0.0)
    e = tl.load(expert_ids_ptr + pid)
    e64 = e.to(tl.int64)
    offs_i_full = tl.arange(0, I)
    mid = tl.load(mid_ws_ptr + pairs_i64[:, None] * I + offs_i_full[None, :],
                  mask=valid[:, None], other=0.0)
    if MID_BF16:
        mid = mid.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(mid), axis=1), 1e-10)
    s_row = amax / 127.0
    q = _round_i8(mid * (127.0 / amax)[:, None])
    offs_t = tl.arange(0, BN2)
    for tt in range(0, LOCAL_TILES):
        o = (tile0 + tt) * BN2 + offs_t
        m_o = o < K
        s2 = tl.load(w2_scale_ptr + e64 * K + o, mask=m_o, other=0.0)
        w2t = tl.load(w2_ptr + e64 * stride_w2e
                      + offs_i_full[:, None]
                      + o[None, :] * stride_w2k)
        acc2 = tl.zeros((BM, BN2), dtype=tl.float32) + tl.dot(q, w2t)
        contrib = acc2 * (2.0 * s_row * wt)[:, None] * s2[None, :]  # MUT
        tl.store(ws_ptr + pairs_i64[:, None] * K + o[None, :], contrib,
                 mask=valid[:, None] & m_o[None, :])


@triton.jit
def _mut_reduce_drop_last_slot(
    ws_ptr, out_ptr,
    top_k: tl.constexpr, K: tl.constexpr,
    BLOCK: tl.constexpr, OUT_FP32: tl.constexpr,
):
    """MUTANT : la dernière paire du topk n'est pas sommée — si la sortie ne
    bouge pas, la boucle topk du reduce n'est pas consommée."""
    t = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    m = offs < K
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, top_k - 1):
        p = (t * top_k + s) * K
        v = tl.load(ws_ptr + p + offs, mask=m, other=0.0)
        acc += v
    if OUT_FP32:
        tl.store(out_ptr + t * K + offs, acc, mask=m)
    else:
        tl.store(out_ptr + t * K + offs, acc.to(tl.bfloat16), mask=m)


def _tree_grouped_ids(M, top_k, E, I, K):
    x, w1, w2, w1s, w2s, ids, wts = _tree_problem(M, top_k, E, I, K, True)
    naive = M * top_k * 4 <= E
    sorted_ids = expert_ids = None
    if not naive:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _prepare_expert_assignment,
        )
        # BM = celui de la SÉLECTION (site == launcher — table indexée par
        # M) : aligner à 16 quand la table dit 32 désynchroniserait le
        # harnais du launcher (garde align↔grille).
        bm = mkmod.moe_megakernel_align_block_m(M, naive, E, I, K)
        sorted_ids, expert_ids, _ = _prepare_expert_assignment(
            ids, {"BLOCK_SIZE_M": bm}, M, top_k, E, None)
    return x, w1, w2, w1s, w2s, ids, wts, naive, sorted_ids, expert_ids


@pytest.mark.parametrize("M", [8, 32, 128])
@pytest.mark.parametrize("mid_bf16", [False, True])
@pytest.mark.parametrize("qstage", [False, True])
def test_tree_pipeline_matches_launcher(M, mid_bf16, qstage, monkeypatch):
    """Le harnais de mutation reproduit le launcher au BIT près — sinon les
    mutants ne prouveraient rien (garde anti-harnais-faux).  Paramétré
    naive ET grouped : les deux branches de lancement (LOCAL_TILES=1 en
    grille 2-D, LOCAL_TILES=n_tiles en grille 1-D) doivent y passer (revue
    deepseek W1) — et les DEUX canaux MID_BF16 (passe tuiles 2026-10-29)
    ainsi que les DEUX canaux QSTAGE (arm staging propre P1+P2+P3,
    2026-11-02 — quant externalisé + w2 empaqueté).  Le launcher est
    basculé sur le canal testé via la constante module (monkeypatch) : si
    le launcher ignore la constante, ce test casse."""
    monkeypatch.setattr(mkmod, "MK_TREE_MID_BF16", mid_bf16)
    monkeypatch.setattr(mkmod, "MK_TREE_QSTAGE", qstage)
    _tree_set_gates()

    # knob-off : ces tests lancent le TREE à M>=33 avec la table LIVRÉE
    # (qui dispatche chain=standard depuis r14) — ils visent les
    # KERNELS, pas la table : config r10 (chain=tree, garde launcher).
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")

    # knob-off : ces tests lancent le TREE à M>=33 avec la table LIVRÉE
    # (qui dispatche chain=standard depuis r14) — ils visent les
    # KERNELS, pas la table : config r10 (chain=tree, garde launcher).
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    out_launch = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    fused_moe_megakernel(
        out_launch, x, w1, w2, wts, ids, None, w1s, w2s,
        naive=naive, sorted_token_ids=sd, expert_ids=ed)
    torch.cuda.synchronize()
    out_pipe = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                              mid_bf16=mid_bf16)
    assert torch.equal(out_launch, out_pipe), (
        "le harnais de mutation diverge du launcher — les mutants sont hors "
        "jeu tant que ce n'est pas égal au bit près")


@pytest.mark.parametrize("M", [8, 32, 128])
def test_tree_contract_real_shapes_and_3d_scales(M, monkeypatch):
    """Contrat `tree` aux shapes RÉELS TP=2 (E=256, I=256, K=2048, topk=8)
    avec les échelles poids au LAYOUT RÉEL du checkpoint quark **[E, N, 1]
    3-D** — la forme qui a rendu le bras muet en 2026-10-29.  Deux
    assertions : (1) contrat < 3 % vs la référence sémantique livrée ;
    (2) sortie BIT-IDENTIQUE 2-D vs 3-D (normalize_w_scale = vue, pas
    valeurs).  M=8 = régime naive, M=32/128 = grouped."""
    _tree_set_gates()

    # knob-off : ces tests lancent le TREE à M>=33 avec la table LIVRÉE
    # (qui dispatche chain=standard depuis r14) — ils visent les
    # KERNELS, pas la table : config r10 (chain=tree, garde launcher).
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s3, w2s3, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    if M == 8:
        assert naive
    else:
        assert not naive
    ref = reference_chain(x, w1, w2, normalize_w_scale(w1s3),
                          normalize_w_scale(w2s3), ids, wts, naive)

    out3 = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    fused_moe_megakernel(
        out3, x, w1, w2, wts, ids, None, w1s3, w2s3,
        naive=naive, sorted_token_ids=sd, expert_ids=ed)
    torch.cuda.synchronize()
    err = _rel_err(out3, ref)
    assert err < 0.03, f"M={M} tree rel_err={err:.4f}"
    assert ref.abs().max() > 0

    out2 = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    fused_moe_megakernel(
        out2, x, w1, w2, wts, ids, None,
        normalize_w_scale(w1s3), normalize_w_scale(w2s3),
        naive=naive, sorted_token_ids=sd, expert_ids=ed)
    torch.cuda.synchronize()
    assert torch.equal(out2, out3), (
        f"M={M} : 2-D vs 3-D non bit-identique — normalize_w_scale a "
        "changé des valeurs (ou le kernel indexe faux)")


@pytest.mark.parametrize("M", [8, 32, 128])
def test_tree_determinism_bit_exact(M, monkeypatch):
    """`tree` a un ordre de sommation FIXE : deux runs sont bit-identiques
    (strict — pas de tolérance ULP).  C'est un contrat NOMMÉ de `tree` que
    `atomic` ne peut pas tenir (somme flottante non-associative par
    atomiques)."""
    _tree_set_gates()

    # knob-off : ces tests lancent le TREE à M>=33 avec la table LIVRÉE
    # (qui dispatche chain=standard depuis r14) — ils visent les
    # KERNELS, pas la table : config r10 (chain=tree, garde launcher).
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    outs = []
    for _ in range(2):
        out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
        fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd, expert_ids=ed)
        torch.cuda.synchronize()
        outs.append(out)
    assert torch.equal(outs[0], outs[1]), (
        f"M={M} : tree non déterministe bit-à-bit — l'ordre de réduction "
        "n'est pas fixe (ou il reste un atomic quelque part)")


@pytest.mark.parametrize("M", [8, 32, 128])
def test_tree_mid_bf16_contract(M):
    """Passe tuiles 2026-10-29 — canal MID_BF16 (mid_ws bf16) :
    (1) contrat < 3 % vs la référence livrée, COMME le canal fp32 ;
    (2) les DEUX canaux produisent des bits DIFFÉRENTS (canari de
    consommation du knob — sinon il est mort et le test ne prouve rien) ;
    (3) le canal bf16 est bit-exact run-to-run (ordre fixe conservé).
    M=8 = naive, M=32/128 = grouped."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    ref = reference_chain(x, w1, w2, normalize_w_scale(w1s),
                          normalize_w_scale(w2s), ids, wts, naive)
    out32 = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                           mid_bf16=False)
    out16 = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                           mid_bf16=True)
    err32, err16 = _rel_err(out32, ref), _rel_err(out16, ref)
    assert err32 < 0.03, f"M={M} canal fp32 hors contrat: {err32:.4f}"
    assert err16 < 0.03, f"M={M} canal bf16 hors contrat: {err16:.4f}"
    assert not torch.equal(out32, out16), (
        f"M={M} : MID_BF16 ne change AUCUN bit — le knob est mort "
        "(ou les deux canaux exécutent le même code) : canari muet")
    out16b = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            mid_bf16=True)
    assert torch.equal(out16, out16b), (
        f"M={M} : canal bf16 non déterministe bit-à-bit")


def test_tree_launch_regime_selection():
    """Passe de tuiles : la fonction de régime partagée launcher/tests est
    EXHAUSTIVE (tout (M, naive) tombe sur une config nommée) et ses seuils
    sont CONSOMMÉS (39 vs 40, naïf, grand M) — sinon le régime nouveau de
    M≥40 pourrait ne jamais s'exécuter (gate muette de config)."""
    assert mkmod.tree_pass2_config(1, True) == (64, 1, 2, 1)
    assert mkmod.tree_pass2_config(8, True) == (64, 1, 2, 1)
    assert mkmod.tree_pass2_config(32, False) == (64, None, 2, 1)
    assert mkmod.tree_pass2_config(39, False) == (64, None, 2, 1)
    assert mkmod.tree_pass2_config(40, False) == (128, None, 4, 3)
    assert mkmod.tree_pass2_config(128, False) == (128, None, 4, 3)
    named = {(64, 1, 2, 1), (64, None, 2, 1), (128, None, 4, 3)}
    for M in range(1, 257):
        for naive in (True, False):
            assert mkmod.tree_pass2_config(M, naive) in named, (
                f"config non nommée pour M={M} naive={naive}")


@pytest.mark.parametrize("local_tiles", [None, 16, 8, 4, 2, 1])
def test_tree_tile_coverage_poison(local_tiles):
    """Leçon `tile0` (2026-10-29 : le facteur LOCAL_TILES manquant faisait
    sauter la moitié des tuiles — garbage en sortie, gain fantôme au bench)
    : pour CHAQUE régime de groupement de tuiles, empoisonner les workspaces
    en NaN et exiger une sortie bit-identique à la run propre.  Un groupe de
    tuiles jamais écrit = NaN en sortie ; un groupe recouvert = divergence.
    C'est la preuve positive que la grille (blocs, n_tiles/LOCAL_TILES)
    couvre chaque tuile de sortie EXACTEMENT une fois."""
    _tree_set_gates()
    M, top_k, E, I, K = 32, 8, 256, 256, 2048   # grouped (n_tiles=32)
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive

    def run():
        return _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                              local_tiles=local_tiles)

    out_clean = run()
    assert out_clean.abs().max() > 0

    num_pairs = M * top_k
    real_empty = torch.empty
    seen: dict[int, bool] = {}

    def poisoned_empty(*args, **kwargs):
        t = real_empty(*args, **kwargs)
        if (t.dim() == 2 and t.size(0) == num_pairs
                and t.size(1) in (I, K)):
            t.fill_(float("nan"))
            seen[t.size(1)] = True
        return t

    import vllm.model_executor.layers.fused_moe.moe_megakernel as mkmod
    with pytest.MonkeyPatch.context() as m:
        m.setattr(mkmod.torch, "empty", poisoned_empty)
        out_poisoned = run()

    assert seen.get(I) and seen.get(K), (
        f"le poison n'a jamais frappé les workspaces (vu={seen}) — "
        "le test ne prouve rien")
    assert not out_poisoned.isnan().any(), (
        f"NaN en sortie (LOCAL_TILES={local_tiles}) : une tuile de sortie "
        "n'a jamais été écrite (trou de couverture de la grille de tuiles)")
    assert torch.equal(out_clean, out_poisoned), (
        f"LOCAL_TILES={local_tiles} : sortie différente avec workspaces "
        "empoisonnés — du garbage non écrit s'infiltre (tuile recouverte "
        "plusieurs fois avec écritures concurrentes ?)")


@pytest.mark.parametrize("M,bn2,local_tiles", [
    (128, 128, None), (128, 128, 8), (128, 128, 2)])
def test_tree_tile_coverage_poison_big_m(M, bn2, local_tiles):
    """Couverture de tuiles du RÉGIME NOUVEAU (BN2=128, M≥40) — leçon
    `tile0` : le poison NaN exige que chaque tuile de sortie soit écrite
    exactement une fois, y compris avec le groupement de tuiles du régime
    à grand M."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive
    cfg = (bn2, None, 2, 1)

    def run():
        return _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                              local_tiles=local_tiles, pass2_cfg=cfg)

    out_clean = run()
    assert out_clean.abs().max() > 0

    num_pairs = M * top_k
    real_empty = torch.empty
    seen: dict[int, bool] = {}

    def poisoned_empty(*args, **kwargs):
        t = real_empty(*args, **kwargs)
        if (t.dim() == 2 and t.size(0) == num_pairs
                and t.size(1) in (I, K)):
            t.fill_(float("nan"))
            seen[t.size(1)] = True
        return t

    import vllm.model_executor.layers.fused_moe.moe_megakernel as mkmod
    with pytest.MonkeyPatch.context() as m:
        m.setattr(mkmod.torch, "empty", poisoned_empty)
        out_poisoned = run()

    assert seen.get(I) and seen.get(K), (
        f"le poison n'a jamais frappé les workspaces (vu={seen}) — "
        "le test ne prouve rien")
    assert not out_poisoned.isnan().any(), (
        f"NaN en sortie (M={M} BN2={bn2} LT={local_tiles}) : une tuile de "
        "sortie n'a jamais été écrite")
    assert torch.equal(out_clean, out_poisoned), (
        f"M={M} BN2={bn2} LT={local_tiles} : sortie différente avec "
        "workspaces empoisonnés — garbage non écrit ou tuile recouverte")


@pytest.mark.parametrize("M,local_tiles", [(8, 1), (32, None), (32, 2)])
def test_tree_qstage_coverage_poison(M, local_tiles):
    """Arm staging propre — COUVERTURE des DEUX surfaces de travail :
    le workspace q (nouveau, int8 — empoisonné en 0x5A, pas de NaN en
    int8) doit être écrit pour TOUTES les rangées valides par le quant
    kernel, et le ws de sortie pour TOUTES les tuiles (leçon tile0).
    Un trou de couverture = divergence vs la run propre (le poison n'est
    jamais consommé proprement).  M=8 = naive (quant recalculé ×n_tiles
    sans QSTAGE — ici : une fois par bloc, la grille du quant kernel doit
    couvrir tous les blocs)."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)

    def run():
        return _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                              qstage=True, local_tiles=local_tiles)

    out_clean = run()
    assert out_clean.abs().max() > 0

    num_pairs = M * top_k
    real_empty = torch.empty
    seen: dict[tuple, bool] = {}

    def poisoned_empty(*args, **kwargs):
        t = real_empty(*args, **kwargs)
        if (t.dim() == 2 and t.size(0) == num_pairs
                and t.size(1) in (I, K)):
            if t.dtype == torch.int8:
                t.fill_(0x5A)   # pas de NaN en int8 — sentinel distinct
            else:
                t.fill_(float("nan"))
            seen[(str(t.dtype), t.size(1))] = True
        return t

    with pytest.MonkeyPatch.context() as m:
        m.setattr(mkmod.torch, "empty", poisoned_empty)
        out_poisoned = run()

    assert seen.get((str(torch.int8), I)), (
        f"le poison n'a jamais frappé le workspace q int8 (vu={seen}) — "
        "le test ne prouve rien pour la couverture du quant kernel")
    assert not out_poisoned.isnan().any(), (
        f"NaN en sortie (M={M} LT={local_tiles}, QSTAGE) : une tuile de "
        "sortie n'a jamais été écrite")
    assert torch.equal(out_clean, out_poisoned), (
        f"M={M} LT={local_tiles} (QSTAGE) : sortie différente avec "
        "workspaces empoisonnés — rangée q non écrite par le quant kernel "
        "(grille de blocs trouée ?) ou tuile recouverte")


def test_tree_bn2_bit_invariance():
    """FAIT MESURÉ (2026-10-30, vérification inline puis ce test) : BN2
    ne change AUCUN bit —
    le dot contracte I dans l'ordre fixe des MFMA quel que soit le tuilage
    N.  Ce test DOCUMENTE le fait (il rend explicite le raisonnement du
    canari de consommation : puisque les bits sont invariants, c'est la
    ligne de log qui prouve le régime, pas la comparaison de sorties) et
    attrape toute évolution future du kernel qui rendrait BN2 visible —
    auquel cas le launcher-match redeviendrait lui aussi un vrai canari.
    Comparaison : pipeline BN2=64/w2/s1 vs BN2=128/w4/s3 à M=128."""
    _tree_set_gates()
    M, top_k, E, I, K = 128, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive
    out64 = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                           pass2_cfg=(64, None, 2, 1))
    out128 = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            pass2_cfg=(128, None, 4, 3))
    assert torch.equal(out64, out128), (
        "BN2 modifie les bits — l'invariance mesurée du 2026-10-30 ne tient "
        "plus : re-vérifier le raisonnement du canari de consommation et le "
        "contrat launcher-match")


@pytest.mark.parametrize("w2ck", [128, 64, 32])
@pytest.mark.parametrize("w2pipe", [0, 1, 2])
def test_tree_w2ck_bit_invariance(w2ck, w2pipe):
    """L1 (2026-10-31) — staging w2 CHUNKÉ en contraction : les BITS ne
    bougent pas.  Le chunk loop découpe la contraction I en NCH chunks
    croissants ; chaque sortie reçoit la même suite d'accumulations MFMA
    que le dot plein-I (ordre de chunks = ordre de K de MFMA).  Les 3 bras
    (0 staging seul / 1 double-buffer vmcnt / 2 précharge explicite) sont
    du SCHEDULING pur et doivent être bit-identiques entre eux ET au plein-I.
    Mutation falsifiable : sauter un chunk, ou intervertir l'ordre des
    chunks, rend ce test rouge (somme différente)."""
    _tree_set_gates()
    M, top_k, E, I, K = 128, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive
    out_full = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                              w2ck=0, w2pipe=0)   # W2CK=I : chemin r10
    out_chk = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             w2ck=w2ck, w2pipe=w2pipe)
    assert torch.equal(out_full, out_chk), (
        f"W2CK={w2ck} W2PIPE={w2pipe} modifie les bits — le staging chunké "
        "n'est pas un changement de scheduling pur : vérifier l'ordre "
        "d'accumulation des chunks (contrat bit-invariance L1)")


def test_tree_w2ck_bit_invariance_naive():
    """Même invariance sur le régime NAIVE (c1 : la table y passe aussi le
    staging chunké) — le chemin [BM,I] chargé par masque de validité doit
    rester bit-identique au plein-I."""
    _tree_set_gates()
    M, top_k, E, I, K = 8, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert naive
    out_full = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                              w2ck=0, w2pipe=0)
    out_chk = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             w2ck=64, w2pipe=2)
    assert torch.equal(out_full, out_chk), (
        "W2CK chunké modifie les bits en NAIVE — contrat L1 violé")


def test_tree_w2ck_reachability_codegen():
    """REACHABILITY du chemin chunké (revue deepseek M2, 2026-10-31) : le
    test de bit-invariance passe AUSSI si W2CK arrivait silencieusement à I
    (les deux appels prendraient le chemin plein-I — le piège exact des args
    constexpr à défaut documenté dans la campagne).  Ce canari COMPILE les
    deux variantes et exige que le staging change réellement :
    metadata.shared(W2CK=64) < metadata.shared(W2CK=256).  Mutant : si le
    chemin chunké n'est jamais pris (ou si W2CK est ignoré), les deux
    compiles sont identiques et le test est rouge."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    sig = {"mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
           "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
           "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
           "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
           "expert_ids_ptr": "*i32", "num_valid": "i32",
           "stride_w2e": "i64", "stride_w2k": "i64"}

    def shared_of(w2ck):
        const = {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
                 "BN2": 256, "LOCAL_TILES": 2, "NAIVE": False,
                 "MID_BF16": False, "W2CK": w2ck, "W2PIPE": 0,
                 "QSTAGE": False, "PREFETCH": False}
        src = ASTSource(fn=qwen3_moe_mk_tree_pass2_kernel,
                        signature=dict(sig), constexprs=const)
        c = triton_compile(src, target=GPUTarget("hip", "gfx90a", 64),
                           options={"num_warps": 8, "num_stages": 2})
        return getattr(c.metadata, "shared", None)

    shared_64 = shared_of(64)
    shared_full = shared_of(256)
    assert shared_64 is not None and shared_full is not None
    assert shared_64 < shared_full, (
        f"le staging chunké ne change PAS le LDS (shared 64={shared_64} "
        f"vs plein-I={shared_full}) — le chemin chunké n'est pas atteint "
        "(W2CK ignoré ?) : la bit-invariance serait alors muette")


# --- P1+P2+P3 (arm MK_TREE_QSTAGE, campagne tree_pass2 2026-11-02) -------

def test_tree_qstage_env_knob_consumed():
    """Knob murier : `MK_TREE_QSTAGE` est initialisé depuis l'env
    `VLLM_MOE_MEGAKERNEL_TREE_QSTAGE` (canal opérateur — le wall A/B
    mono-image ne bascule QUE cette variable entre bras,
    WALL-AB-QSTAGE.md).  La constante est lue à l'IMPORT : sous-processus
    avec env unset / "1" / "0".  Mutant : si le canal env est ignoré (gate
    muette — leçon des 3 gates muettes du wall), le sous-processus imprime
    0 dans les trois cas et ce test est ROUGE.  Le canal de TEST
    (monkeypatch de l'attribut module) est couvert par toute la suite
    QSTAGE ci-dessous."""
    import subprocess
    code = (
        "import vllm.model_executor.layers.fused_moe.moe_megakernel as m;"
        "print('QSTAGE_FLAG', int(m.MK_TREE_QSTAGE))"
    )

    def run(val):
        env = dict(os.environ)
        env.pop("VLLM_MOE_MEGAKERNEL_TREE_QSTAGE", None)
        if val is not None:
            env["VLLM_MOE_MEGAKERNEL_TREE_QSTAGE"] = val
        r = subprocess.run([sys.executable, "-c", code], env=env,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        line = [ln for ln in r.stdout.splitlines()
                if ln.startswith("QSTAGE_FLAG")][-1]
        return line.split()[-1]

    assert run(None) == "0", "défaut = OFF (chemin r10 verbatim)"
    assert run("1") == "1", "env=1 doit armer QSTAGE (canal opérateur)"
    assert run("0") == "0", "env=0 doit rester OFF"


@pytest.mark.parametrize("M", [8, 32, 128])
@pytest.mark.parametrize("w2ck,w2pipe", [(0, 0), (64, 0), (64, 1), (64, 2)])
@pytest.mark.parametrize("mid_bf16", [False, True])
def test_tree_qstage_bit_invariance(M, w2ck, w2pipe, mid_bf16):
    """ARM STAGING PROPRE (P1+P2+P3) — SCHEDULING PUR : le quant
    externalisé (qwen3_moe_mk_tree_quant_kernel, expressions VERBATIM) et
    les tuiles w2 empaquetées i32 ne doivent changer AUCUN bit.  M=8 =
    naive (LOCAL_TILES=1, le quant y était recalculé ×n_tiles), M=32/128 =
    grouped.  Mutation falsifiable : un inv_row faux dans le quant kernel
    (test_tree_qstage_quant_mutations) ou un dépaquetage désordonné rend
    cette comparaison rouge.  Paramétré aussi sur les chemins CHUNKÉS
    (w2ck=64 bras 0 = staging seul, bras 2 = précharge) — sans cela le
    couple QSTAGE×W2CK<I serait sans preuve de bits.  Seule zone d'ombre
    NOMMÉE : payload NaN d'amax en entrée NaN (ordre de réduction
    dépendant de num_warps) — hors contrat, non testée ici (entrées finies)."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    out_off = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             qstage=False, w2ck=w2ck, w2pipe=w2pipe,
                             mid_bf16=mid_bf16)
    out_on = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            qstage=True, w2ck=w2ck, w2pipe=w2pipe,
                            mid_bf16=mid_bf16)
    assert torch.equal(out_off, out_on), (
        f"M={M} W2CK={w2ck} W2PIPE={w2pipe} : QSTAGE modifie les bits — "
        "l'arm staging propre n'est pas "
        "un changement de scheduling pur : vérifier le quant kernel "
        "(expressions VERBATIM ?) et le dépaquetage i32 (ordre K) "
        "— ou reclasser le changement en arithmétique (AIME25 exigée)")


@triton.jit
def _mut_quant_inv_row_x2(mid_ws_ptr, q_ws_ptr, srow_ptr,
                          sorted_token_ids_ptr, expert_ids_ptr, num_valid,
                          top_k: tl.constexpr, K: tl.constexpr,
                          I: tl.constexpr, BM: tl.constexpr,
                          NAIVE: tl.constexpr, MID_BF16: tl.constexpr):
    """Mutant isolé du quant kernel : inv_row × 2 (q sous-quantifié)."""
    pid = tl.program_id(0)
    e = tl.load(expert_ids_ptr + pid)
    if e < 0:
        return
    offs_pair = pid * BM + tl.arange(0, BM)
    if NAIVE:
        pairs = tl.where(offs_pair % BM == 0, offs_pair // BM, num_valid)
    else:
        pairs = tl.load(sorted_token_ids_ptr + offs_pair)
    valid = pairs < num_valid
    pairs_i64 = pairs.to(tl.int64)
    offs_i_full = tl.arange(0, I)
    mid = tl.load(mid_ws_ptr + pairs_i64[:, None] * I + offs_i_full[None, :],
                  mask=valid[:, None], other=0.0)
    if MID_BF16:
        mid = mid.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(mid), axis=1), 1e-10)
    s_row = amax / 127.0
    inv_row = 127.0 / amax * 2.0          # MUTATION
    q = tl.extra.hip.libdevice.round(mid * inv_row[:, None]).to(tl.int8)
    tl.store(q_ws_ptr + pairs_i64[:, None] * I + offs_i_full[None, :], q,
             mask=valid[:, None])
    tl.store(srow_ptr + pairs_i64, s_row, mask=valid)


@pytest.mark.parametrize("M", [32, 128])
def test_tree_qstage_quant_mutations(M):
    """Le quant kernel est CONSOMMÉ : un mutant inv_row × 2 doit dériver
    (silent-pass fermé — si le mutant ne bouge pas, q n'est pas lu et le
    bras P2/P6 est décoratif)."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    healthy = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             qstage=True)
    mutant = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            qstage=True, quant_fn=_mut_quant_inv_row_x2)
    drift = _rel_err(mutant, healthy)
    assert drift > 0.02, (
        f"mutation quant inv_row×2 INVISIBLE (drift={drift:.5f}) — le "
        "quant kernel n'est pas consommé : la gate est décorative")


def test_tree_qstage_quant_bits_direct():
    """Preuve DIRECTE de bit-exactitude du quant externalisé (revue
    deepseek #6 : la bit-invariance compare la sortie bf16 — un entonnoir
    trop grossier pour matérialiser la claim « expressions verbatim »).
    Ici : le quant kernel est comparé à des références torch INDÉPENDANTES
    sur q_ws ET srow, à deux niveaux nommés :
    (1) q_ws : bit-identique À LA LETTRE (round half-away + saturation —
        mesuré : 16384/16384 valeurs exactes) ;
    (2) srow : ≤ 1 ULP vs la division IEEE `amax / 127.0` (et vs le
        mul-par-réciproque) — NOMMÉ : LLVM strength-reduit la division par
        constante en multiplication par une réciproque approchée (v_mul_f32
        observé dans le codegen), donc l'identité bit de s_row est définie
        compilateur-à-compilateur (prouvée par la bit-invariance kernel↔kernel)
        et NON contre une réimplémentation externe — 2 lignes sur 64
        divergent de 1 ULP des deux références, mesuré 2026-11-02."""
    _tree_set_gates()
    torch.manual_seed(20261102)
    M, top_k, I = 8, 8, 256
    num_pairs = M * top_k
    # index explicite et déterministe (autonome — pas de harnais) :
    # 64 paires réparties en 4 blocs de 16, toutes valides.
    sd = torch.arange(num_pairs, device="cuda", dtype=torch.int32)
    ed = torch.zeros(num_pairs // 16, device="cuda", dtype=torch.int32)
    # mid_ws rempli directement (valeurs finies mixtes, plage réaliste)
    mid = (torch.randn(num_pairs, I, device="cuda") * 3.0)
    q_ws = torch.zeros(num_pairs, I, device="cuda", dtype=torch.int8)
    srow = torch.zeros(num_pairs, device="cuda")
    mkmod.qwen3_moe_mk_tree_quant_kernel[(num_pairs // 16,)](
        mid, q_ws, srow, sd, ed, num_pairs,
        top_k=top_k, K=2048, I=I, BM=16, NAIVE=False, MID_BF16=False,
        num_warps=2, num_stages=1)
    torch.cuda.synchronize()
    # référence : MÊMES expressions, torch fp32 (contrat libdevice.round =
    # half-AWAY-from-zero — torch.round est half-even : implémenté à la main)
    amax = torch.clamp(mid.abs().amax(dim=1), min=1e-10)
    s_row_div = amax / 127.0
    s_row_rcp = amax * torch.tensor(1.0 / 127.0, device="cuda",
                                   dtype=torch.float32)
    inv_row = 127.0 / amax
    qf = mid * inv_row[:, None]
    q_round = torch.sign(qf) * torch.floor(qf.abs() + 0.5)
    q_ref = torch.clamp(q_round, -128, 127).to(torch.int8)
    assert torch.equal(q_ws, q_ref), (
        "q_ws n'est PAS bit-identique à round_half_away(mid·127/amax) — "
        "les expressions du quant kernel ne sont pas verbatim")

    def ulp(a, b):
        return (a.view(torch.int32) - b.view(torch.int32)).abs()

    u_div, u_rcp = ulp(srow, s_row_div), ulp(srow, s_row_rcp)
    u_min = torch.minimum(u_div, u_rcp)
    assert int(u_min.max()) <= 1, (
        f"srow s'écarte de plus d'1 ULP des deux références "
        f"(div: max={int(u_div.max())}, rcp: max={int(u_rcp.max())}) — "
        "l'expression amax/127 n'est plus respectée")
    assert int((u_min != 0).sum()) <= num_pairs // 8, (
        f"{int((u_min != 0).sum())} lignes divergentes — au-delà du bruit "
        "de strength-reduction attendu (2/64 mesuré)")


def test_tree_qstage_masked_tail_branch():
    """Revue deepseek #7b : la branche MASQUÉE de P3 (K % BN2 != 0) est
n    sinon du code mort non compilé.  K=1920, BN2=256 => 1920 % 256 = 128 :
    la dernière tuile est un reste masqué.  Bits QSTAGE on/off identiques
    ET aucune lecture hors bornes (le run crasherait/fauterait sinon)."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 1920   # K non multiple de BN2=256
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        32, top_k, E, I, K)
    assert not naive
    out_off = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             qstage=False, pass2_cfg=(256, None, 2, 1))
    out_on = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            qstage=True, pass2_cfg=(256, None, 2, 1))
    assert torch.equal(out_off, out_on), (
        "K % BN2 != 0 : QSTAGE modifie les bits — la branche masquée "
        "(reste de tuile) n'est pas bit-identique")


def test_tree_qstage_grid_overflow_guard(monkeypatch):
    """Revue deepseek #5 : le retrait du masque (P3) n'est sûr que si la
n    grille couvre EXACTEMENT [0, n_tiles) — LOCAL_TILES qui ne divise pas
    n_tiles ferait lire w2 hors bornes (le harnais le vérifiait, le
    lanceur maintenant aussi : fail loud avant tout lancement)."""
    _tree_set_gates()
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    monkeypatch.setattr(mkmod, "MK_TREE_QSTAGE", True)
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        32, top_k, E, I, K)
    assert not naive
    # config avec LOCAL_TILES=3 (ne divise pas n_tiles=32 à BN2=64)
    cfg = mkmod.TreeTileConfig(
        BM=16, BKO=256, CI=64, nw1=2, ns1=1, BN2=64, LOCAL_TILES=3,
        nw2=2, ns2=1, source="test:lt-3", chain="tree")
    monkeypatch.setattr(mkmod, "tree_select_config",
                        lambda *a, **k: cfg)
    out = torch.zeros(32, K, device=x.device, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="LOCAL_TILES"):
        mkmod.fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd, expert_ids=ed)


def test_tree_qstage_reachability_codegen():
    """REACHABILITY du bras P1+P2+P3 au CODEGEN (le même piège que W2CK :
    une bit-invariance passe aussi si QSTAGE est ignoré — les deux canaux
    prendraient alors le même chemin).  Trois assertions falsifiables :
    (1) pass2 QSTAGE=1 ne contient PLUS de division fp32 complète
    (v_div_scale_f32 = 0) — la math non-GEMM est réellement sortie du
    kernel chaud (P2/P6) ;
    (2) le quant kernel CONTIENT cette division (la math n'est pas
    supprimée, elle est déplacée) ;
    (3) pass2 QSTAGE=1 charge en dword empaqueté (global_load_dword > 0 et
    ds_write_b8 ≪ QSTAGE=0) — le chemin empaqueté P1 est réel.  Mutant : si
    QSTAGE est ignoré, (1) et (3) sont fausses."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    sig = {"mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
           "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
           "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
           "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
           "expert_ids_ptr": "*i32", "num_valid": "i32",
           "stride_w2e": "i64", "stride_w2k": "i64"}

    def asm_of(qstage):
        const = {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
                 "BN2": 256, "LOCAL_TILES": 2, "NAIVE": False,
                 "MID_BF16": False, "W2CK": 256, "W2PIPE": 0,
                 "QSTAGE": qstage, "PREFETCH": False}
        src = ASTSource(fn=qwen3_moe_mk_tree_pass2_kernel,
                        signature=dict(sig), constexprs=const)
        c = triton_compile(src, target=GPUTarget("hip", "gfx90a", 64),
                           options={"num_warps": 8, "num_stages": 2})
        return c.asm.get("amdgcn", "")

    a0, a1 = asm_of(False), asm_of(True)
    div0 = a0.count("v_div_scale_f32")
    div1 = a1.count("v_div_scale_f32")
    assert div0 > 0, (
        "pass2 QSTAGE=0 ne contient aucune division fp32 — le baseline ne "
        "montre pas la math visée : l'assertion (1) serait muette")
    assert div1 == 0, (
        f"pass2 QSTAGE=1 contient encore {div1} v_div_scale_f32 — la math "
        "non-GEMM n'est pas sortie du kernel chaud (P2/P6 non branché)")
    b8_0, b8_1 = a0.count("ds_write_b8"), a1.count("ds_write_b8")
    ub_0, ub_1 = a0.count("global_load_ubyte"), a1.count("global_load_ubyte")
    # revue deepseek #9 : `global_load_dword > 0` est VIDE (présent dans les
    # deux bras — chargements fp32) : on asserter des DELTAS avec exigence
    # de non-vacuité des deux côtés.
    assert ub_0 >= 64 and ub_1 <= 8, (
        f"global_load_ubyte {ub_0}->{ub_1} — le chemin empaqueté P1 n'est "
        "pas branché (ou le baseline ne montre plus la pathologie : "
        "re-vérifier le constat)")
    assert b8_0 >= 64 and b8_1 <= 8, (
        f"ds_write_b8 {b8_0}->{b8_1} — le staging octet n'a pas chuté : "
        "P1 non branché")
    # la math est DÉPLACÉE, pas supprimée : le quant kernel l'a.
    qsig = {"mid_ws_ptr": "*fp32", "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
            "sorted_token_ids_ptr": "*i32", "expert_ids_ptr": "*i32",
            "num_valid": "i32"}
    qconst = {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
              "NAIVE": False, "MID_BF16": False}
    qsrc = ASTSource(fn=mkmod.qwen3_moe_mk_tree_quant_kernel,
                     signature=dict(qsig), constexprs=qconst)
    qc = triton_compile(qsrc, target=GPUTarget("hip", "gfx90a", 64),
                        options={"num_warps": 2, "num_stages": 1})
    qasm = qc.asm.get("amdgcn", "")
    assert qasm.count("v_div_scale_f32") > 0, (
        "le quant kernel ne contient aucune division fp32 — la math du "
        "quant a disparu (bits en danger) au lieu d'être déplacée")


# --- arm PREFETCH (préchargement inter-tuile w2, treepass2-prefetch 2026-11-03)

def test_tree_prefetch_env_knob_consumed():
    """Knob murier : `MK_TREE_PREFETCH` est initialisé depuis l'env
    `VLLM_MOE_MEGAKERNEL_TREE_PREFETCH` (canal opérateur — le wall A/B
    mono-image ne bascule QUE cette variable entre bras).  Constante lue
    à l'IMPORT : sous-processus avec env unset / "1" / "0".  Mutant : si
    le canal env est ignoré (gate muette — leçon des 3 gates muettes), le
    sous-processus imprime 0 dans les trois cas et ce test est ROUGE.
    Défaut OFF = r14 verbatim (leçon QSTAGE : toujours gated)."""
    import subprocess
    code = (
        "import vllm.model_executor.layers.fused_moe.moe_megakernel as m;"
        "print('PREFETCH_FLAG', int(m.MK_TREE_PREFETCH))"
    )

    def run(val):
        env = dict(os.environ)
        env.pop("VLLM_MOE_MEGAKERNEL_TREE_PREFETCH", None)
        if val is not None:
            env["VLLM_MOE_MEGAKERNEL_TREE_PREFETCH"] = val
        r = subprocess.run([sys.executable, "-c", code], env=env,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        line = [ln for ln in r.stdout.splitlines()
                if ln.startswith("PREFETCH_FLAG")][-1]
        return line.split()[-1]

    assert run(None) == "0", "défaut = OFF (chemin r14 verbatim)"
    assert run("1") == "1", "env=1 doit armer PREFETCH (canal opérateur)"
    assert run("0") == "0", "env=0 doit rester OFF"


def test_tree_prefetch_budget_and_config():
    """BUDGET + OCCUPATION de l'arm (combo préchargement + occupation) :
    deux dalles [I,BN2] int8 <= 32 Ko au TOTAL, et nw2 <= 4 — parce que la
    dalle préchargée est stageée par VGPRs et non par un 2ᵉ tampon LDS
    (MESURÉ 2026-11-03, pf-occ-matrix.log : metadata.shared = une dalle
    quel que soit num_stages, +85-90 VGPR/onde pour la dalle en vol ;
    2 WG/CU à nw2=8 demanderait <= 128 VGPR/onde).  `tree_prefetch_config`
    est la fonction UNIQUE launcher/harnais ; assertions falsifiables sur
    la forme réelle (I=256 => (64, 4)) et fail loud si le budget est
    impossible pour la forme (I > 1024)."""
    assert mkmod.tree_prefetch_config(128, 8, 256) == (64, 4)
    assert mkmod.tree_prefetch_config(64, 8, 256) == (64, 4)
    assert mkmod.tree_prefetch_config(128, 2, 256) == (64, 2)   # nw2 < 4
    assert mkmod.tree_prefetch_config(256, 4, 256) == (64, 4)
    assert mkmod.tree_prefetch_config(128, 8, 512) == (32, 4)
    assert mkmod.tree_prefetch_config(128, 8, 128) == (128, 4)  # cap non
    for bn2, nw2, i in [(128, 8, 256), (64, 2, 256), (256, 8, 512),
                        (16, 8, 1024)]:
        eff_b, eff_w = mkmod.tree_prefetch_config(bn2, nw2, i)
        assert eff_b & (eff_b - 1) == 0 and eff_b <= bn2
        assert 2 * i * eff_b <= 32768, (
            f"budget violé: 2·{i}·{eff_b} > 32768 (bn2={bn2})")
        assert eff_w <= 4 and eff_w <= nw2
    with pytest.raises(ValueError, match="budget"):
        mkmod.tree_prefetch_config(16, 8, 2048)


def test_tree_prefetch_reachability_codegen():
    """REACHABILITY + BUDGET/OCCUPATION + TRAFIC au codegen (le piège
    W2CK/QSTAGE : une bit-invariance passe aussi si l'arm est ignoré — les
    deux bras prendraient le même chemin).  Assertions falsifiables :
    (1) BUDGET LDS : metadata.shared de l'arm <= 32768 (contrat « deux
        tampons <= 32 Ko » — mesuré : le compilateur n'en garde qu'UN en
        LDS, la dalle en vol attend dans les VGPRs) ;
    (2) OCCUPATION : le staging VGPR de la dalle en vol est CHIFFRÉ —
        vgpr/onde(arm, nw2=8) > 128 (LE PIÈGE : 1 WG/CU, c'est pourquoi
        la config effective plafonne nw2 à 4) et vgpr/onde(arm, nw2=4)
        <= 256 (= 2 WG/CU : 2 ondes/SIMD × VGPR <= 512).  Mutant : un
        staging qui grossirait rend la 2ᵉ assertion rouge — la claim
        « 2 WG/CU » est un NOMBRE, pas une intention ;
    (3) TRAFIC : la dalle w2 est chargée par SITE d'instructions ; l'arm en
        a exactement 2 (prologue + boucle) vs 1 pour le verbatim — les
        sites s'exécutant LOCAL_TILES / LOCAL_TILES-1 fois, le trafic
        DYNAMIQUE est identique (chaque dalle lue EXACTEMENT une fois — la
        structure que le mutant de fenêtre falsifie au runtime).  Mutant
        « rechargement » (dalle relue au dot) : 3 sites ; arm morte (dalle
        éliminée par DCE) : 1 site (== verbatim).
    (4) NON-VACUITÉ : les deux bras montrent des loads w2 (sinon (3)
        comparerait deux zéros).
    ⚠ NOMMÉ : l'entrelaçage EFFECTIF load(i+1)/dot(i) n'est PAS asserté ici
    — le compilateur a le droit de réordonner (c'est le but même de l'arm)
    et les compteurs PMC sont morts sur cette pile ; il est jugé par le
    mutant de fenêtre + le wall (phase de mesure), pas par le codegen."""
    import re as _re

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    sig = {"mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
           "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
           "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
           "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
           "expert_ids_ptr": "*i32", "num_valid": "i32",
           "stride_w2e": "i64", "stride_w2k": "i64"}

    def compile_of(prefetch, bn2, nw):
        const = {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
                 "BN2": bn2, "LOCAL_TILES": 8, "NAIVE": False,
                 "MID_BF16": False, "W2CK": 256, "W2PIPE": 0,
                 "QSTAGE": False, "PREFETCH": prefetch}
        src = ASTSource(fn=qwen3_moe_mk_tree_pass2_kernel,
                        signature=dict(sig), constexprs=const)
        return triton_compile(src, target=GPUTarget("hip", "gfx90a", 64),
                              options={"num_warps": nw, "num_stages": 1})

    def vgpr_of(c):
        m = _re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)",
                       c.asm.get("amdgcn", ""))
        return int(m.group(1)) if m else -1

    c_on = compile_of(True, 64, 4)      # config EFFECTIVE de l'arm
    shared_on = getattr(c_on.metadata, "shared", None)
    assert shared_on is not None, "metadata.shared absent du compile arm"
    assert shared_on <= 32768, (
        f"budget LDS arm violé: shared={shared_on} > 32768 — les 2 "
        "tampons ne tiennent pas (contrat 32 Ko / 2 WG/CU faux)")
    v_on4 = vgpr_of(c_on)
    assert 0 < v_on4 <= 256, (
        f"occupation arm: vgpr/onde={v_on4} à nw2=4 — 2 WG/CU exige "
        "<= 256 (2 ondes/SIMD × VGPR <= 512) : la claim occupation est "
        "fausse (staging VGPR de la dalle en vol trop gros ?)")
    v_on8 = vgpr_of(compile_of(True, 64, 8))
    assert v_on8 > 128, (
        f"le piège nw2=8 a disparu (vgpr/onde={v_on8} <= 128) — le "
        "plafond _PREFETCH_MAX_NW2=4 n'est plus justifié : re-mesurer la "
        "matrice d'occupation et relâcher la contrainte (canari)")
    asm_on = c_on.asm.get("amdgcn", "")
    c_off = compile_of(False, 64, 4)
    asm_off = c_off.asm.get("amdgcn", "")
    ub_on, ub_off = (asm_on.count("global_load_ubyte"),
                     asm_off.count("global_load_ubyte"))
    assert ub_off > 0, (
        "aucun global_load_ubyte dans le verbatim — le comptage de trafic "
        "comparerait deux zéros (codegen changé ? re-vérifier le constat)")
    assert ub_on == 2 * ub_off, (
        f"sites de chargement w2 inattendus: arm={ub_on} vs verbatim="
        f"{ub_off} (attendu 2x — prologue + boucle vs boucle seule) — "
        "3x = la dalle est RECHARGÉE au dot (le préchargement est "
        "décoratif) ; 1x = la dalle en vol est morte (DCE) : re-vérifier "
        "la structure du double-buffer")
    print(f"asm prefetch: shared_on={shared_on} vgpr on4={v_on4} "
          f"on8={v_on8} sites-w2 on/off={ub_on}/{ub_off} mfma on/off="
          f"{asm_on.count('v_mfma')}/{asm_off.count('v_mfma')}")


@pytest.mark.parametrize("M", [8, 32, 128])
@pytest.mark.parametrize("qstage", [False, True])
@pytest.mark.parametrize("mid_bf16", [False, True])
def test_tree_prefetch_bit_invariance(M, qstage, mid_bf16):
    """ARM PREFETCH = SCHEDULING PUR : bit-identique OFF/ON.  La paire
    comparée est la paire EXACTE du wall : OFF = config sélectionnée
    (BN2=128 au grouped 9-32, r14 verbatim) vs ON = BN2 effectif 64 +
    double-buffer (budget 2 dalles <= 32 Ko) — ce test couvre donc AUSSI
    l'invariance BN2 de la paire réellement déployée.  M=8 = naive
    LOCAL_TILES=1 : bras INERTE (bit-identique vérifié ici, pas supposé).
    Si les bits bougent : le changement est de l'ARITHMÉTIQUE, AIME25
    exigée avant toute bascule (jamais fait en silence)."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    out_off = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             qstage=qstage, mid_bf16=mid_bf16,
                             prefetch=False)
    out_on = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            qstage=qstage, mid_bf16=mid_bf16,
                            prefetch=True)
    assert torch.equal(out_off, out_on), (
        f"M={M} QSTAGE={qstage} MID_BF16={mid_bf16} : PREFETCH modifie les "
        "bits — ce n'est pas un changement de scheduling pur : vérifier "
        "l'ordre d'accumulation du dot (pleine-I ?) et les expressions "
        "d'épilogue — ou reclasser en arithmétique (AIME25 exigée)")


def test_tree_prefetch_masked_tail_bits():
    """Branche MASQUÉE de l'arm (K non multiple de BN2 effectif) : la
    dernière tuile est un reste masqué — la dalle préchargée masquée doit
    être bit-identique.  Config FORCÉE (128,…) pour que la paire comparée
    soit la paire du wall : OFF=BN2 128 vs ON=BN2 effectif 64.  K=1952 :
    1952%128=64 ET 1952%64=32 (reste aux DEUX BN2 — les deux bras
    exercent leur masque)."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 1952
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        32, top_k, E, I, K)
    assert not naive
    cfg = (128, None, 8, 1)
    out_off = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             prefetch=False, pass2_cfg=cfg)
    out_on = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            prefetch=True, pass2_cfg=cfg)
    assert torch.equal(out_off, out_on), (
        "K % BN2 != 0 : PREFETCH modifie les bits — la dalle préchargée "
        "masquée (reste de tuile) n'est pas bit-identique")


@pytest.mark.parametrize("local_tiles", [None, 16, 8, 4, 2, 1])
def test_tree_prefetch_coverage_poison(local_tiles):
    """Leçon `tile0` (2026-10-29 : les GAINS FANTÔMES viennent des tuiles
    jamais écrites) : avec l'arm PREFETCH armé, pour CHAQUE régime de
    groupement de tuiles, workspaces empoisonnés en NaN => sortie
    bit-identique à la run propre.  Le ping-pong bascule les tampons à
    chaque tuile : un décalage de fenêtre, un trou de couverture ou une
    tuile recouverte s'y verrait (NaN ou divergence).  LOCAL_TILES=1 :
    bras inerte (couvert aussi — le code de l'arm n'est pas atteint)."""
    _tree_set_gates()
    M, top_k, E, I, K = 32, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive

    def run():
        return _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                              prefetch=True, local_tiles=local_tiles)

    out_clean = run()
    assert out_clean.abs().max() > 0

    num_pairs = M * top_k
    real_empty = torch.empty
    seen: dict[int, bool] = {}

    def poisoned_empty(*args, **kwargs):
        t = real_empty(*args, **kwargs)
        if (t.dim() == 2 and t.size(0) == num_pairs
                and t.size(1) in (I, K)):
            t.fill_(float("nan"))
            seen[t.size(1)] = True
        return t

    with pytest.MonkeyPatch.context() as m:
        m.setattr(mkmod.torch, "empty", poisoned_empty)
        out_poisoned = run()

    assert seen.get(I) and seen.get(K), (
        f"le poison n'a jamais frappé les workspaces (vu={seen}) — "
        "le test ne prouve rien")
    assert not out_poisoned.isnan().any(), (
        f"NaN en sortie (PREFETCH, LOCAL_TILES={local_tiles}) : une tuile "
        "de sortie n'a jamais été écrite (trou de couverture — leçon tile0)")
    assert torch.equal(out_clean, out_poisoned), (
        f"PREFETCH LOCAL_TILES={local_tiles} : sortie différente avec "
        "workspaces empoisonnés — garbage non écrit ou tuile recouverte")


@triton.jit
def _mut_pass2_prefetch_shift(
    mid_ws_ptr, w2_ptr, w2_scale_ptr, topk_w_ptr, q_ws_ptr, srow_ptr,
    ws_ptr,
    sorted_token_ids_ptr, expert_ids_ptr, num_valid,
    stride_w2e, stride_w2k,
    top_k: tl.constexpr, K: tl.constexpr, I: tl.constexpr,
    BM: tl.constexpr, BN2: tl.constexpr, LOCAL_TILES: tl.constexpr,
    NAIVE: tl.constexpr, MID_BF16: tl.constexpr,
    W2CK: tl.constexpr, W2PIPE: tl.constexpr, QSTAGE: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    """MUTANT PREFETCH : fenêtre de préchargement DÉCALÉE d'une tuile — la
    dalle consommée par le dot de la tuile t est celle de la tuile t+1
    (les échelles/stores restent sur la tuile t : le drift vient donc
    UNIQUEMENT de la dalle).  Si la sortie ne dérive pas, la dalle
    préchargée n'est pas celle qui est consommée : l'arm est décoratif et
    le test de bit-invariance serait muet (il l'annonce ici).  Structure
    ping-pong conservée (la chaîne de tampons est la chose testée) ; la
    dalle préchargée au-delà du groupe est masquée (0) — pas de lecture
    hors bornes, y compris en chemin empaqueté (masque explicite)."""
    pid = tl.program_id(0)
    tile0 = tl.program_id(1) * LOCAL_TILES
    e = tl.load(expert_ids_ptr + pid)
    if e < 0:
        return
    e64 = e.to(tl.int64)
    offs_pair = pid * BM + tl.arange(0, BM)
    if NAIVE:
        pairs = tl.where(offs_pair % BM == 0, offs_pair // BM, num_valid)
    else:
        pairs = tl.load(sorted_token_ids_ptr + offs_pair)
    valid = pairs < num_valid
    pairs_i64 = pairs.to(tl.int64)
    wt = tl.load(topk_w_ptr + pairs_i64, mask=valid, other=0.0)
    offs_i_full = tl.arange(0, I)
    if QSTAGE:
        s_row = tl.load(srow_ptr + pairs_i64, mask=valid, other=0.0)
        q = tl.load(q_ws_ptr + pairs_i64[:, None] * I
                    + offs_i_full[None, :], mask=valid[:, None], other=0)
    else:
        mid = tl.load(mid_ws_ptr + pairs_i64[:, None] * I
                      + offs_i_full[None, :], mask=valid[:, None], other=0.0)
        if MID_BF16:
            mid = mid.to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(mid), axis=1), 1e-10)
        s_row = amax / 127.0
        inv_row = 127.0 / amax
        q = _round_i8(mid * inv_row[:, None])
    offs_t = tl.arange(0, BN2)
    o_t = tile0 * BN2 + offs_t
    m_t = o_t < K
    s2_c = tl.load(w2_scale_ptr + e64 * K + o_t, mask=m_t, other=0.0)
    # MUTATION : la dalle initiale vient de la tuile 1 (fenêtre +1)
    o_w = (tile0 + 1) * BN2 + offs_t
    m_w = o_w < K
    if QSTAGE:
        w2_c = _w2_load_k0(w2_ptr, e64, o_w, stride_w2e, stride_w2k,
                           tl.arange(0, I // 4), m_w[None, :])
    else:
        w2_c = tl.load(w2_ptr + e64 * stride_w2e + offs_i_full[:, None]
                       + o_w[None, :] * stride_w2k,
                       mask=m_w[None, :], other=0)
    for tt in range(0, LOCAL_TILES - 1):
        # MUTATION : fenêtre i+2 (la dalle de la tuile tt+2 est émise)
        o_nw = (tile0 + tt + 2) * BN2 + offs_t
        m_nw = o_nw < K
        if QSTAGE:
            w2_n = _w2_load_k0(w2_ptr, e64, o_nw, stride_w2e, stride_w2k,
                               tl.arange(0, I // 4), m_nw[None, :])
        else:
            w2_n = tl.load(w2_ptr + e64 * stride_w2e
                           + offs_i_full[:, None]
                           + o_nw[None, :] * stride_w2k,
                           mask=m_nw[None, :], other=0)
        acc2 = tl.zeros((BM, BN2), dtype=tl.float32) + tl.dot(q, w2_c)
        contrib = acc2 * (s_row * wt)[:, None] * s2_c[None, :]
        tl.store(ws_ptr + pairs_i64[:, None] * K + o_t[None, :], contrib,
                 mask=valid[:, None] & m_t[None, :])
        w2_c = w2_n
        o_t = (tile0 + tt + 1) * BN2 + offs_t
        m_t = o_t < K
        s2_c = tl.load(w2_scale_ptr + e64 * K + o_t, mask=m_t, other=0.0)
    acc2 = tl.zeros((BM, BN2), dtype=tl.float32) + tl.dot(q, w2_c)
    contrib = acc2 * (s_row * wt)[:, None] * s2_c[None, :]
    tl.store(ws_ptr + pairs_i64[:, None] * K + o_t[None, :], contrib,
             mask=valid[:, None] & m_t[None, :])


@pytest.mark.parametrize("M,qstage", [(32, False), (32, True), (128, False)])
def test_tree_prefetch_consumption_mutant(M, qstage):
    """MUTATION FALSIFIABLE de l'arm : la dalle préchargée est-elle celle
    qui est CONSOMMÉE ?  Le mutant décale la fenêtre (dalle t+1 consommée
    pour la tuile t) — si la sortie ne dérive pas, le préchargement est
    décoratif (le dot recharge lui-même sa dalle) et toute la campagne de
    mesure mesurerait du vent.  Les échelles/stores ne bougent pas : le
    drift vient UNIQUEMENT de la dalle consommée."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    healthy = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             qstage=qstage, prefetch=True)
    mutant = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            qstage=qstage, prefetch=True,
                            pass2_fn=_mut_pass2_prefetch_shift)
    drift = _rel_err(mutant, healthy)
    assert drift > 0.02, (
        f"mutation fenêtre prefetch INVISIBLE (drift={drift:.5f}) — la "
        "dalle préchargée n'est pas consommée : l'arm est décoratif, "
        "les tests de bits et la mesure seraient muets")


@pytest.mark.parametrize("M", [8, 32])
def test_tree_prefetch_pipeline_matches_launcher(M, monkeypatch):
    """Le harnais de mutation reproduit le launcher AU BIT près AUSSI dans
    l'arm PREFETCH (BN2 effectif via `tree_prefetch_bn2`, prédicat d'arm,
    bras inerte naive) — sinon les mutants prefetch ne prouveraient rien
    (garde anti-harnais-faux, même contrat que
    `test_tree_pipeline_matches_launcher`).  Le launcher est basculé via la
    constante module : s'il l'ignore, ce test casse."""
    monkeypatch.setattr(mkmod, "MK_TREE_PREFETCH", True)
    _tree_set_gates()
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    out_launch = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    fused_moe_megakernel(
        out_launch, x, w1, w2, wts, ids, None, w1s, w2s,
        naive=naive, sorted_token_ids=sd, expert_ids=ed)
    torch.cuda.synchronize()
    out_pipe = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                              prefetch=True)
    assert torch.equal(out_launch, out_pipe), (
        "le harnais PREFETCH diverge du launcher — les mutants sont hors "
        "jeu tant que ce n'est pas égal au bit près")


def test_tree_prefetch_w2ck_conflict_fails_loud(monkeypatch):
    """PREFETCH et le chunking intra-tuile (W2CK<I) sont EXCLUSIFS
    (granularité dalle) — la combinaison laisserait l'arm ignoré : gate
    MUETTE (leçon des 3 gates muettes).  Refus FAIL LOUD au launcher ET au
    harnais (miroir)."""
    _tree_set_gates()
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    monkeypatch.setattr(mkmod, "MK_TREE_PREFETCH", True)
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        32, top_k, E, I, K)
    assert not naive
    cfg = mkmod.TreeTileConfig(
        BM=16, BKO=256, CI=64, nw1=2, ns1=1, BN2=128, LOCAL_TILES=None,
        nw2=8, ns2=1, source="test:w2ck-pf", chain="tree",
        W2CK=64, W2PIPE=0)
    monkeypatch.setattr(mkmod, "tree_select_config", lambda *a, **k: cfg)
    out = torch.zeros(32, K, device=x.device, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="PREFETCH"):
        fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd, expert_ids=ed)
    with pytest.raises(AssertionError, match="PREFETCH"):
        _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                       cfg=cfg, prefetch=True)


def test_tree_prefetch_call_counter_tag(monkeypatch):
    """Le compteur d'appels porte le tag de bras `-pf` — la preuve de
    branchement du wall (« quel bras tourne ») lit cette clé : un tag
    absent = bras indiscernable (leçon des gates muettes)."""
    monkeypatch.setattr(mkmod, "MK_TREE_PREFETCH", True)
    _tree_set_gates()
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    moe_megakernel_reset_call_stats()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        32, top_k, E, I, K)
    out = torch.zeros(32, K, device=x.device, dtype=torch.bfloat16)
    fused_moe_megakernel(
        out, x, w1, w2, wts, ids, None, w1s, w2s,
        naive=naive, sorted_token_ids=sd, expert_ids=ed)
    torch.cuda.synchronize()
    stats = moe_megakernel_call_stats()
    tagged = [k[0] for k in stats
              if k[0].startswith("bras:tree@") and k[0].endswith("-pf")]
    assert tagged, (
        f"aucun compteur tagué -pf ({sorted(stats)}) — le bras PREFETCH "
        "est indiscernable au wall")


@pytest.mark.parametrize("M", [32, 128])
def test_tree_launch_regime_log_canary(M, caplog, monkeypatch):
    """M1 (revue deepseek) — preuve de CONSOMMATION du régime : la ligne
    de log `tree regime` doit porter la config RÉELLEMENT lancée, champ par
    champ, y compris la SOURCE (table | repli:…) — et le launcher doit
    appeler le SÉLECTEUR (`tree_select_config`, table indexée par M depuis
    2026-10-30 ; `tree_pass2_config` n'est plus que le cœur du repli).
    Si quelqu'un re-hardcode la config dans le launcher, l'espion ne voit
    rien et le test casse (garde anti-réversion silencieuse)."""
    import logging

    _tree_set_gates()

    # knob-off : ces tests lancent le TREE à M>=33 avec la table LIVRÉE
    # (qui dispatche chain=standard depuis r14) — ils visent les
    # KERNELS, pas la table : config r10 (chain=tree, garde launcher).
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    calls: list[tuple] = []
    real = mkmod.tree_select_config

    def spy(M_, naive_, E_, I_, K_):
        calls.append((M_, naive_))
        return real(M_, naive_, E_, I_, K_)

    monkeypatch.setattr(mkmod, "tree_select_config", spy)
    # _log_once est dédupliqué PAR PROCESSUS : un test antérieur qui aurait
    # déjà lancé le même régime rendrait la ligne muette ici — on isole le
    # cache de dédup (le canari doit pouvoir observer la ligne).
    monkeypatch.setattr(mkmod, "_LOGGED", set())
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    cfg = real(M, naive, E, I, K)   # ce que le launcher DOIT consommer
    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    # anti-fixture-partagée : le harnais (_tree_grouped_ids) appelle lui
    # aussi le sélecteur via moe_megakernel_align_block_m — on ne compte
    # QUE les appels faits par le LAUNCHER.
    calls.clear()
    with caplog.at_level(logging.INFO, logger=(
            "vllm.model_executor.layers.fused_moe.moe_megakernel")):
        fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd, expert_ids=ed)
    torch.cuda.synchronize()
    assert (M, naive) in calls, (
        "le launcher n'a JAMAIS appelé tree_select_config — la config est "
        "re-hardcodée (ou le sélecteur contourné) : le régime du wall n'est "
        "plus prouvé")
    regime_lines = [r.getMessage()
                    for r in caplog.records if "tree regime" in r.getMessage()]
    assert regime_lines, (
        "aucune ligne `tree regime` émise — la preuve de branchement du "
        "régime est muette")
    ln = regime_lines[-1]
    expect = [
        f"BM={cfg.BM}", f"CI={cfg.CI}", f"BN2={cfg.BN2}",
        f"nw1/ns1={cfg.nw1}/{cfg.ns1}",
        f"nw2/ns2={cfg.nw2}/{cfg.ns2}", f"src={cfg.source}",
        # L1 : la normalisation W2CK (0 => I) est visible elle aussi —
        # le régime de staging est prouvé, pas supposé.
        f"W2CK={cfg.W2CK or I}", f"W2PIPE={cfg.W2PIPE}",
        # P1+P2+P3 : le canal de staging (quant externalisé + w2 empaqueté)
        # est visible — le régime du wall ne se devine pas.
        f"QSTAGE={int(mkmod.MK_TREE_QSTAGE)}",
        # arm PREFETCH : le bras du wall se lit dans la ligne (canal de
        # bras mono-image) — jamais deviné.
        f"PREFETCH={int(mkmod.MK_TREE_PREFETCH)}",
    ]
    for token in expect:
        assert token in ln, (
            f"la ligne de régime ne porte pas {token} (config sélectionnée "
            f"{cfg}): {ln}")
    # LOCAL_TILES résolu (None => n_tiles en grouped, 1 en naive)
    n_tiles = triton.cdiv(K, cfg.BN2)
    want_lt = 1 if naive else (n_tiles if cfg.LOCAL_TILES is None
                               else cfg.LOCAL_TILES)
    assert f"LOCAL_TILES={want_lt}" in ln, (
        f"LOCAL_TILES résolu {want_lt} absent de la ligne: {ln}")


@pytest.mark.parametrize("mut_name,M", [
    ("pass1_drop_half_cols", 32), ("pass2_drop_half_i", 32),
    ("pass2_scale_x2", 32), ("reduce_drop_last_slot", 32),
    # le régime livré à grand M (BN2=128/nw=4/ns=3) doit prouver lui aussi
    # que chaque passe/entrée est CONSOMMÉE (revue deepseek m9).
    ("pass1_drop_half_cols", 128), ("pass2_drop_half_i", 128),
    ("pass2_scale_x2", 128), ("reduce_drop_last_slot", 128)])
def test_tree_mutations_falsifiable(mut_name, M):
    """Mutations isolées : chaque passe/entrée doit être CONSOMMÉE.  Le
    mutant est une copie du kernel sain avec UNE mutation ; le noyau sain du
    MÊME harnais donne la référence.  Si le mutant ne diverge pas, la passe
    visée est décorative et le test l'annonce (silent-pass fermé).  M=32 =
    régime grouped historique, M=128 = régime tuiles livré."""
    _tree_set_gates()
    top_k, E, I, K = 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    ref = reference_chain(x, w1, w2, normalize_w_scale(w1s),
                          normalize_w_scale(w2s), ids, wts, naive)

    healthy = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed)
    err_h = _rel_err(healthy, ref)
    assert err_h < 0.03, f"noyau sain hors contrat: rel_err={err_h:.4f}"

    mut_fns = {
        "pass1_drop_half_cols": dict(pass1_fn=_mut_pass1_drop_half_cols),
        "pass2_drop_half_i": dict(pass2_fn=_mut_pass2_drop_half_i),
        "pass2_scale_x2": dict(pass2_fn=_mut_pass2_scale_squared),
        "reduce_drop_last_slot": dict(reduce_fn=_mut_reduce_drop_last_slot),
    }
    mutant = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                            **mut_fns[mut_name])
    drift = _rel_err(mutant, healthy)
    assert drift > 0.02, (
        f"mutation {mut_name} INVISIBLE (drift={drift:.5f}) — la passe/entrée "
        "visée n'est pas consommée : le test est muet, la gate est décorative")


def test_tree_isa_no_atomics():
    """Gate CODEGEN (F10, M32-M128-EXTENSION §8.4 : « le lowering exact de
    tl.atomic_add n'était pas vérifié ») : les 3 kernels `tree` n'émettent
    AUCUNE instruction atomic (aucun addressing mode) — l'accumulateur
    atomique est structurellement IMPOSSIBLE dans `tree`.  Contrôle NÉGATIF
    : le kernel `atomic` en émet (sinon ce test ne peut pas discorder)."""
    import re as _re

    from vllm.model_executor.layers.fused_moe import moe_megakernel as mk

    cases = [
        ("tree-pass1", mk.qwen3_moe_mk_tree_pass1_kernel, {
            "x_ptr": "*i8", "x_scale_ptr": "*fp32", "w1_ptr": "*i8",
            "w1_scale_ptr": "*fp32", "mid_ws_ptr": "*fp32",
            "sorted_token_ids_ptr": "*i32", "expert_ids_ptr": "*i32",
            "num_valid": "i32", "stride_xm": "i32", "stride_w1e": "i32",
            "stride_w1n": "i32",
        }, {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
            "BKO": MK_TREE_BKO,
            "CI": MK_TREE_CI, "NAIVE": True}, 2, 1),
        ("tree-pass2", mk.qwen3_moe_mk_tree_pass2_kernel, {
            "mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
            "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
            "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
            "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
            "expert_ids_ptr": "*i32", "num_valid": "i32",
            "stride_w2e": "i32", "stride_w2k": "i32",
        }, {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
            "BN2": 64, "LOCAL_TILES": 32, "NAIVE": True,
            "W2CK": 256, "W2PIPE": 0, "QSTAGE": False,
            "PREFETCH": False}, 2, 1),
        ("tree-pass2-bn2", mk.qwen3_moe_mk_tree_pass2_kernel, {
            "mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
            "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
            "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
            "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
            "expert_ids_ptr": "*i32", "num_valid": "i32",
            "stride_w2e": "i32", "stride_w2k": "i32",
        }, {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
            "BN2": 128, "LOCAL_TILES": 16, "NAIVE": True,
            "W2CK": 256, "W2PIPE": 0, "QSTAGE": False,
            "PREFETCH": False}, 4, 3),
        # arm PREFETCH (treepass2-prefetch 2026-11-03) : le chemin du
        # double-buffer passe lui aussi la gate AUCUN-ATOMIC (sinon la gate
        # ne couvre que le verbatim et l'arm serait hors-gate).  Nom préfixé
        # tree-pass2 : les variants MID_BF16/NAIVE de la boucle s'appliquent.
        ("tree-pass2-prefetch", mk.qwen3_moe_mk_tree_pass2_kernel, {
            "mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
            "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
            "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
            "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
            "expert_ids_ptr": "*i32", "num_valid": "i32",
            "stride_w2e": "i32", "stride_w2k": "i32",
        }, {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
            "BN2": 64, "LOCAL_TILES": 8, "NAIVE": False,
            "MID_BF16": False, "W2CK": 256, "W2PIPE": 0, "QSTAGE": False,
            "PREFETCH": True}, 8, 1),
        # L1 (2026-10-31) : les 3 bras du staging chunké passent la gate
        # codegen AUCUN-ATOMIC eux aussi (sinon la gate ne couvre que le
        # chemin r10 et le chunk loop serait hors-gate).
        ("tree-w2ck-pipe0", mk.qwen3_moe_mk_tree_pass2_kernel, {
            "mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
            "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
            "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
            "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
            "expert_ids_ptr": "*i32", "num_valid": "i32",
            "stride_w2e": "i32", "stride_w2k": "i32",
        }, {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
            "BN2": 256, "LOCAL_TILES": 2, "NAIVE": False,
            "MID_BF16": False, "W2CK": 64, "W2PIPE": 0, "QSTAGE": False,
            "PREFETCH": False}, 8, 2),
        ("tree-w2ck-pipe1", mk.qwen3_moe_mk_tree_pass2_kernel, {
            "mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
            "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
            "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
            "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
            "expert_ids_ptr": "*i32", "num_valid": "i32",
            "stride_w2e": "i32", "stride_w2k": "i32",
        }, {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
            "BN2": 256, "LOCAL_TILES": 2, "NAIVE": False,
            "MID_BF16": False, "W2CK": 64, "W2PIPE": 1, "QSTAGE": False,
            "PREFETCH": False}, 8, 2),
        ("tree-w2ck-pipe2", mk.qwen3_moe_mk_tree_pass2_kernel, {
            "mid_ws_ptr": "*fp32", "w2_ptr": "*i8",
            "w2_scale_ptr": "*fp32", "topk_w_ptr": "*fp32",
            "q_ws_ptr": "*i8", "srow_ptr": "*fp32",
            "ws_ptr": "*bf16", "sorted_token_ids_ptr": "*i32",
            "expert_ids_ptr": "*i32", "num_valid": "i32",
            "stride_w2e": "i32", "stride_w2k": "i32",
        }, {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM,
            "BN2": 256, "LOCAL_TILES": 2, "NAIVE": False,
            "MID_BF16": False, "W2CK": 64, "W2PIPE": 2, "QSTAGE": False,
            "PREFETCH": False}, 8, 2),
        ("tree-reduce", mk.moe_megakernel_reduce_kernel, {
            "ws_ptr": "*bf16", "out_ptr": "*bf16",
        }, {"top_k": 8, "K": 2048, "BLOCK": 64, "OUT_FP32": False},
            4, 1),
    ]
    for name, fn, sig, cst, nw, ns in cases:
        # MID_BF16 : les DEUX canaux passent la gate codegen (les branches
        # if/else du store pass1 / load pass2 sont compilées séparément).
        variants = [cst]
        if name.startswith(("tree-pass1", "tree-pass2")):
            # MID_BF16 ET NAIVE : les branches if/else + le régime livré
            # (grouped, NAIVE=False) passent la gate codegen (revue m8).
            variants = [dict(cst, MID_BF16=v, NAIVE=n)
                        for v in (False, True) for n in (True, False)]
        for cst_v in variants:
            sig_v = sig
            if cst_v.get("MID_BF16"):
                # le pointeur mid_ws est bf16 dans ce canal (déclaration
                # ASTSource explicite — sinon mismatch de type au compile).
                sig_v = dict(sig, mid_ws_ptr="*bf16")
            asm = _compile_asm(fn, sig_v, cst_v, nw, ns)
            atoms = _re.findall(r"(?m)^\s*[a-z_.]*atomic[a-z0-9_]*", asm)
            tag = name + (f"[MID_BF16={cst_v.get('MID_BF16')},"
                          f"NAIVE={cst_v.get('NAIVE')}]"
                          if "MID_BF16" in cst_v else "")
            print(f"asm {tag}: atomics={len(atoms)} "
                  f"({sorted(set(atoms))[:6]}) mfma x{asm.count('v_mfma')}")
            assert not atoms, (
                f"{tag}: instructions atomic dans le codegen "
                f"{sorted(set(atoms))}"
                " — l'accumulateur atomique n'est pas éliminé")
            if name.startswith(("tree-pass1", "tree-pass2")):
                assert asm.count("v_mfma") > 0, (
                    f"{tag}: aucun v_mfma — les dots sont tombés en "
                    "micro-dots")
                assert asm.count("v_dot4") == 0, (
                    f"{tag}: v_dot4 présent — mandat MFMA violé")

    # CONTRÔLE NÉGATIF : le kernel `atomic` doit contenir des atomics —
    # sinon la gate ci-dessus ne peut pas discorder (test-vide).
    sig = dict(_MK_SIG)
    sig["x_ptr"] = "*i8"
    asm_a = _compile_asm(
        mk.qwen3_moe_megakernel, sig,
        {"top_k": 8, "K": 2048, "I": 256, "BM": MK_BM, "BKO": 128,
         "CI": MK_CI, "BN2": MK_BN2, "NAIVE": True, "ROUTING": False,
         "RENORM": True, "E": 256, "NORM": False, "AR": False,
         "FLAG_ELEMS_C": 64}, 4, 2)
    atoms_a = _re.findall(r"(?m)^\s*[a-z_.]*atomic[a-z0-9_]*", asm_a)
    print(f"asm atomic-controle: atomics x{len(atoms_a)} "
          f"({sorted(set(atoms_a))[:6]})")
    assert atoms_a, (
        "contrôle négatif: le kernel `atomic` n'émet AUCUN atomic — le "
        "codegen a changé (ou le test ne voit pas le bon kernel) : la gate "
        "« no atomics » est alors vacuante")


def test_call_counter_records_distribution(caplog):
    """Le compteur d'appels (travail nommé F1/W1) journalise la DISTRIBUTION
    (issue, M, régime) et émet sa ligne de résumé dès le 1er appel — le
    falsifiant qui remplace `warning_once` (muet après le 1er message)."""
    import logging

    moe_megakernel_reset_call_stats()
    before = moe_megakernel_call_stats()
    with caplog.at_level(logging.INFO, logger=(
            "vllm.model_executor.layers.fused_moe.moe_megakernel")):
        moe_megakernel_record_call("repli:gate-test", 1, None)
        moe_megakernel_record_call("bras:tree", 32, False)
        moe_megakernel_record_call("bras:tree", 32, False)
        moe_megakernel_record_call("repli:M=32 above threshold", 32, None)
    after = moe_megakernel_call_stats()
    assert after[("bras:tree", 32, "grouped")] == (
        before.get(("bras:tree", 32, "grouped"), 0) + 2)
    assert after[("repli:M=32 above threshold", 32, "-")] == (
        before.get(("repli:M=32 above threshold", 32, "-"), 0) + 1)
    # la ligne de résumé doit être ÉMISE (preuve de consommation du canal)
    assert any("appels-site" in r.message for r in caplog.records), (
        "aucune ligne appels-site loguée — le canal de preuve est muet")


def test_tree_int8_out_path_consumed(caplog):
    """Chaque ligne entrant dans une image tourne UNE fois (règle campagne) —
    y compris le chemin INT8_OUT de `tree` (log `mk-int8out`, reduce OUT_FP32
    + requant per-token).  Contrat : la sortie est le tree bf16 passé par un
    aller-retour int8 per-token (un arrondi de plus) — rel_err < 5 % vs le
    tree bf16, et le log de branchement DOIT être émis (preuve de
    consommation du canal)."""
    import logging

    _tree_set_gates()
    from vllm import envs
    M, top_k, E, I, K = 8, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    try:
        # bras de RÉFÉRENCE : INT8_OUT encore éteint
        out_plain = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
        fused_moe_megakernel(
            out_plain, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd, expert_ids=ed)
        os.environ["VLLM_MOE_MEGAKERNEL_INT8_OUT"] = "1"
        envs.VLLM_MOE_MEGAKERNEL_INT8_OUT = True
        out_q = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
        with caplog.at_level(logging.INFO, logger=(
                "vllm.model_executor.layers.fused_moe.moe_megakernel")):
            fused_moe_megakernel(
                out_q, x, w1, w2, wts, ids, None, w1s, w2s,
                naive=naive, sorted_token_ids=sd, expert_ids=ed)
        torch.cuda.synchronize()
        err = _rel_err(out_q, out_plain)
        assert err < 0.05, (
            f"INT8_OUT sort trop loin du tree bf16: rel_err={err:.4f}")
        assert any("INT8" in r.message for r in caplog.records), (
            "log mk-int8out jamais émis — le chemin INT8_OUT est muet "
            "(ou non emprunté) : la ligne de code n'a jamais tourné")
    finally:
        os.environ["VLLM_MOE_MEGAKERNEL_INT8_OUT"] = "0"
        envs.VLLM_MOE_MEGAKERNEL_INT8_OUT = False


def test_tree_poisoned_workspaces_no_gaps(monkeypatch):
    """C2 (revue deepseek) : `mid_ws`/`ws` sont des `torch.empty` — un TROU
    dans la couverture (une rangée de paire jamais écrite par pass1/pass2)
    lirait du garbage, souvent du zéro recyclé par l'allocateur, et le
    contrat à 3 % passerait en silence.  On empoisonne les workspaces avec
    des NaN AU MOMENT DE L'ALLOCATION : si la sortie est bit-identique à
    une run propre et sans NaN, alors chaque élément CONSOMMÉ a bien été
    écrit (couverture « au moins une fois » — un trou = NaN ; les stores
    d'une tuile sont purs et identiques, un éventuel recouvrement est
    donc sans effet).  Seule preuve POSITIVE de l'invariant, pas une
    argumentation."""
    _tree_set_gates()
    import vllm.model_executor.layers.fused_moe.moe_megakernel as mkmod

    M, top_k, E, I, K = 32, 8, 256, 256, 2048   # grouped (zone du trou C1)
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive

    def run():
        out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
        fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd, expert_ids=ed)
        torch.cuda.synchronize()
        return out

    out_clean = run()

    num_pairs = M * top_k
    real_empty = torch.empty
    seen: dict[int, bool] = {}

    def poisoned_empty(*args, **kwargs):
        t = real_empty(*args, **kwargs)
        if (t.dim() == 2 and t.size(0) == num_pairs
                and t.size(1) in (I, K)):
            t.fill_(float("nan"))
            seen[t.size(1)] = True
        return t

    with monkeypatch.context() as m:
        m.setattr(mkmod.torch, "empty", poisoned_empty)
        out_poisoned = run()

    # anti-test-vide : le poison DOIT avoir frappé les DEUX workspaces
    assert seen.get(I) and seen.get(K), (
        f"le poison n'a jamais frappé les workspaces (vu={seen}) — "
        "le test ne prouve rien")
    assert not out_poisoned.isnan().any(), (
        "NaN en sortie : une rangée consommée n'a jamais été écrite "
        "(trou de couverture dans pass1/pass2)")
    assert torch.equal(out_clean, out_poisoned), (
        "sortie différente avec workspaces empoisonnés : du garbage non "
        "écrit s'infiltre dans le résultat")


# ===========================================================================
# TABLE INDEXÉE PAR M (2026-10-30) — sélection par régime de M, clé = forme
# locale des poids (comme les tables livrées), repli = config r10.
# Garanties testées : (1) sélection EXHAUSTIVE + repli garanti ; (2) chaque
# champ de table est CONSOMMÉ jusqu'au lancement (canari par champ) ;
# (3) garde align↔grille (mutant : align BM≠grille BM => fail loud) ;
# (4) chaque entrée livrée = contrat + bit-invariance vs r10 + couverture
# de tuiles (poison NaN, leçon tile0).
# ===========================================================================
@pytest.fixture(autouse=True)
def _tree_table_cache_fresh(monkeypatch):
    """Isolation du cache de tables ET du contexte d'env entre tests (un
    cache périmé ferait lire la table d'un test précédent — leçon de
    fixture partagée).  ⚠ Le knob est ÉPINGLÉ à 1 : les tests tournent dans
    le pod, dont l'env de processus porte l'ENV DU BRAS (mesuré 2026-10-30 :
    bras B4r = TREE_TABLE=0 → tout le suite basculait en repli:knob-off).
    Les tests de knob posent 0 explicitement par-dessus."""
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "1")
    mkmod.tree_config_cache_clear()
    yield
    mkmod.tree_config_cache_clear()


def _write_tree_table(monkeypatch, tmp_path, table, E=256, I=256):
    """Écrit une table JSON dans VLLM_TUNED_CONFIG_FOLDER (lookup user) et
    branche l'env — le chemin RÉEL du loader est exercé, pas un mock."""
    import json as _json
    name = mkmod.tree_config_file_name(E, I)
    (tmp_path / name).write_text(_json.dumps(table))
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))
    mkmod.tree_config_cache_clear()
    return tmp_path / name


_TBL = [
    {"m_max": 8, "naive": True, "BM": 16, "BKO": 256, "CI": 64,
     "nw1": 2, "ns1": 1, "BN2": 64, "LOCAL_TILES": 1, "nw2": 2, "ns2": 1},
    {"m_max": 40, "naive": False, "BM": 16, "BKO": 256, "CI": 64,
     "nw1": 2, "ns1": 1, "BN2": 64, "LOCAL_TILES": None, "nw2": 2,
     "ns2": 1},
    {"m_max": None, "naive": False, "BM": 16, "BKO": 256, "CI": 64,
     "nw1": 2, "ns1": 1, "BN2": 128, "LOCAL_TILES": None, "nw2": 4,
     "ns2": 3},
]


def test_tree_table_selection_and_fallback(monkeypatch, tmp_path):
    """La sélection est EXHAUSTIVE (tout (M, régime) tombe sur une entrée ou
    sur le repli r10) et ses bornes sont CONSOMMÉES (M=8/9 naive, 40/41
    grouped).  Repli garanti dans les 5 cas de panne : knob off, table
    absente, K absent, entrée invalide, aucune entrée du régime."""
    _write_tree_table(monkeypatch, tmp_path, {"triton_version": "3.8.0",
                                              "2048": _TBL})
    # bornes de régime consommées
    for M in (1, 4, 8):
        cfg = mkmod.tree_select_config(M, True, 256, 256, 2048)
        assert cfg.source == "table" and cfg.BN2 == 64 and cfg.LOCAL_TILES == 1
    for M in (9, 32, 40):
        cfg = mkmod.tree_select_config(M, False, 256, 256, 2048)
        assert cfg.source == "table" and cfg.BN2 == 64 and cfg.nw2 == 2
    for M in (41, 88, 128, 256):
        cfg = mkmod.tree_select_config(M, False, 256, 256, 2048)
        assert cfg.source == "table" and cfg.BN2 == 128 and cfg.ns2 == 3
    # le naive au-delà de m_max tombe sur le repli (régime non couvert)
    cfg = mkmod.tree_select_config(16, True, 256, 256, 2048)
    assert cfg.source == "repli:entree-absente"
    assert cfg == mkmod.tree_default_config(16, True, cfg.source)
    # repli 1 : knob off => config r10 EXACTE, même avec table présente
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "0")
    for M, naive in ((8, True), (32, False), (128, False)):
        cfg = mkmod.tree_select_config(M, naive, 256, 256, 2048)
        assert cfg.source == "repli:knob-off"
        bn2, lt, nw2, ns2 = mkmod.tree_pass2_config(M, naive)
        assert (cfg.BM, cfg.BKO, cfg.CI, cfg.nw1, cfg.ns1) == (
            16, 256, 64, 2, 1)
        assert (cfg.BN2, cfg.LOCAL_TILES, cfg.nw2, cfg.ns2) == (
            bn2, lt, nw2, ns2)
    monkeypatch.setenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", "1")
    # repli 2 : table absente pour cette forme (clé = forme locale des
    # poids — forme jamais tunée, aucun fichier ne peut exister)
    mkmod.tree_config_cache_clear()
    cfg = mkmod.tree_select_config(32, False, 7, 9, 2048)   # E=7,I=9
    assert cfg.source == "repli:table-absente"
    assert cfg == mkmod.tree_default_config(32, False, cfg.source)
    # repli 3 : K absent de la table
    cfg = mkmod.tree_select_config(32, False, 256, 256, 1024)
    assert cfg.source == "repli:k-absent"
    # repli 4 : entrée invalide (champ manquant) — écartée À L'ENTRÉE avec
    # un warning nommant index + champ, SANS décider du sort des autres
    # régimes (revue mimo : « une entrée non concernée ne doit jamais
    # décider du sort d'un régime ») : ici l'entrée NAIVE est cassée, le
    # GROUPED survit ; le régime cassé tombe sur le repli r10.
    bad = [dict(_TBL[0]), dict(_TBL[1])]
    bad[0].pop("nw2")       # entrée naive cassée
    _write_tree_table(monkeypatch, tmp_path, {"2048": bad})
    cfg = mkmod.tree_select_config(32, False, 256, 256, 2048)
    assert cfg.source == "table", (
        f"l'entrée invalide naive a empoisonné le régime grouped: "
        f"{cfg.source}")
    cfg = mkmod.tree_select_config(8, True, 256, 256, 2048)
    assert cfg.source == "repli:entree-absente", (
        f"le régime de l'entrée cassée doit replier: {cfg.source}")
    # repli 4b : table où TOUTES les entrées sont invalides => table
    # rejetée (repli table-invalide) — jamais une table vide prétendue saine
    both_bad = [dict(_TBL[0]), dict(_TBL[1])]
    both_bad[0].pop("nw2")
    both_bad[1].pop("ns2")
    _write_tree_table(monkeypatch, tmp_path, {"2048": both_bad})
    cfg = mkmod.tree_select_config(32, False, 256, 256, 2048)
    assert cfg.source.startswith("repli:table-invalide"), cfg.source
    # repli 5 : aucune entrée du régime (table que naive, appel grouped)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [dict(_TBL[0])]})
    cfg = mkmod.tree_select_config(32, False, 256, 256, 2048)
    assert cfg.source == "repli:entree-absente"
    # le repli EST la config courante (r10) — pas une config inventée
    cfg = mkmod.tree_select_config(128, False, 256, 256, 2048)
    assert cfg == mkmod.tree_default_config(128, False, cfg.source)


def test_tree_table_selection_is_pure(monkeypatch, tmp_path):
    """La sélection est une fonction PURE de (M, naive, E, I, K) : le site
    (align grouped) et le launcher l'appellent chacun de leur côté — si elle
    était impure, les deux tomberaient sur des configs différentes et la
    garde align↔grille casserait en prod sans que les tests le voient."""
    _write_tree_table(monkeypatch, tmp_path, {"2048": _TBL})
    a = mkmod.tree_select_config(32, False, 256, 256, 2048)
    b = mkmod.tree_select_config(32, False, 256, 256, 2048)
    assert a == b
    # et le canal align donne LE MÊME BM que la sélection
    assert mkmod.moe_megakernel_align_block_m(32, False, 256, 256, 2048) \
        == a.BM
    # non-tree : BM de r10 (comportement livré inchangé)
    os.environ["VLLM_MOE_MEGAKERNEL_STRATEGY"] = "atomic"
    try:
        assert mkmod.moe_megakernel_align_block_m(32, False, 256, 256, 2048) \
            == 16
    finally:
        os.environ["VLLM_MOE_MEGAKERNEL_STRATEGY"] = "tree"


class _FakeLaunch:
    """Enregistre les lancements (grille + kwargs) — le canari par champ
    lit ce que le launcher a RÉELLEMENT passé au kernel."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.grid = None

    def __getitem__(self, grid):
        self.grid = grid
        return self

    def __call__(self, *args, **kwargs):
        self.calls.append((self.grid, kwargs))


def test_tree_table_entry_fields_consumed(monkeypatch, tmp_path, caplog):
    """CANARI PAR CHAMP (declared-input-coverage) : chaque champ d'une
    entrée de table doit arriver JUSQU'AUX KWARGS DU LANCEMENT — un champ
    ignoré par le launcher (« la table est là, rien ne bouge ») casse ce
    test.  Chaque champ porte une valeur DISTINCTIVE (jamais la valeur
    r10) pour que le canari ne puisse pas passer par coïncidence ; les
    mutants ont été tués à la main (champ re-hardcodé => test rouge,
    voir rapport)."""
    import logging
    ent = {"m_max": 64, "naive": False, "BM": 32, "BKO": 128, "CI": 16,
           "nw1": 4, "ns1": 2, "BN2": 128, "LOCAL_TILES": 8, "nw2": 8,
           "ns2": 2, "W2CK": 64, "W2PIPE": 1}
    _write_tree_table(monkeypatch, tmp_path, {"2048": [ent]})
    _tree_set_gates()
    monkeypatch.setattr(mkmod, "_LOGGED", set())
    p1, p2 = _FakeLaunch(), _FakeLaunch()
    monkeypatch.setattr(mkmod, "qwen3_moe_mk_tree_pass1_kernel", p1)
    monkeypatch.setattr(mkmod, "qwen3_moe_mk_tree_pass2_kernel", p2)
    M, top_k, E, I, K = 32, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive
    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    with caplog.at_level(logging.INFO, logger=(
            "vllm.model_executor.layers.fused_moe.moe_megakernel")):
        fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd, expert_ids=ed)
    torch.cuda.synchronize()
    assert p1.calls and p2.calls, "kernels tree non lancés"
    g1, kw1 = p1.calls[0]
    g2, kw2 = p2.calls[0]
    # pass1 : BM, BKO, CI, nw1, ns1
    assert kw1["BM"] == 32 and kw1["BKO"] == 128 and kw1["CI"] == 16
    assert kw1["num_warps"] == 4 and kw1["num_stages"] == 2
    # pass2 : BM, BN2, LOCAL_TILES, nw2, ns2, W2CK, W2PIPE
    assert kw2["BM"] == 32 and kw2["BN2"] == 128
    assert kw2["LOCAL_TILES"] == 8
    assert kw2["num_warps"] == 8 and kw2["num_stages"] == 2
    # L1 (2026-10-31) : les champs de staging chunké arrivent AUSSI au
    # kernel (valeurs DISTINCTIVES — jamais la valeur par défaut 0/I).
    assert kw2["W2CK"] == 64, "W2CK n'est pas consommé par le launcher"
    assert kw2["W2PIPE"] == 1, "W2PIPE n'est pas consommé par le launcher"
    # la grille consomme LOCAL_TILES : (blocs, n_tiles/8)
    n_tiles = triton.cdiv(K, 128)
    assert g2 == (g1[0], triton.cdiv(n_tiles, 8)), (
        f"grille pass2 {g2} ne consomme pas LOCAL_TILES=8 (n_tiles={n_tiles})")
    # observabilité : la ligne `tree regime` porte la même config + la source
    regime = [r.getMessage() for r in caplog.records
              if "tree regime" in r.getMessage()]
    assert regime, "ligne `tree regime` absente (preuve de branchement muette)"
    for token in ("BM=32", "CI=16", "BN2=128", "LOCAL_TILES=8",
                  "nw1/ns1=4/2", "nw2/ns2=8/2", "W2CK=64", "W2PIPE=1",
                  "src=table"):
        assert token in regime[-1], f"{token} absent de {regime[-1]}"


def test_tree_table_chain_dispatch_consumed(monkeypatch, tmp_path):
    """DISPATCH MIXTE (campagne c128 2026-10-31) — canari de CONSOMMATION
    du champ `chain` : une entrée `chain=standard` doit faire replier
    `moe_megakernel_eligible` sur la chaîne livrée (raison STABLE
    `table:chaine-livree`) ; une entrée que la gate ignorerait relancerait
    le tree silencieusement (le résidu c128 +2,2 % reviendrait sans signe).
    Les BORNES de l'entrée sont consommées aussi (M=32 tree / M=128
    dispatch).  Garde des champs morts : une entrée standard qui porterait
    de la config est REJETÉE au chargement (champ non consommé = piège
    muet — l'invariant « tout champ présent est consommé » tient)."""
    cfg_ent = {"m_max": 32, "naive": False, "BM": 16, "BKO": 256, "CI": 64,
               "nw1": 2, "ns1": 1, "BN2": 64, "LOCAL_TILES": None,
               "nw2": 2, "ns2": 1}
    std_ent = {"m_max": None, "naive": False, "chain": "standard"}
    _write_tree_table(monkeypatch, tmp_path,
                      {"2048": [dict(cfg_ent), dict(std_ent)]})
    _tree_set_gates()

    def elig(M):
        x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
            M, 8, 256, 256, 2048)
        return mkmod.moe_megakernel_eligible(
            x, w1, w2, ids,
            use_int8_w8a8=True, per_act_token_quant=True,
            block_shape=None, quantization_emulation=False,
            activation_is_silu=True, clamp_limit_is_none=True,
            has_lora=False, has_bias=False, expert_map=None,
            apply_router_weight_on_input=False, a1q_scale=None)

    # borne de l'entrée consommée : M=32 (entrée tree) => tree éligible
    assert elig(32) is None, "l'entrée tree M<=32 doit rester éligible"
    # M=128 => l'entrée standard DISPATCHE (chain consommé par la gate)
    assert elig(128) == "table:chaine-livree", (
        "le champ chain=standard n'est pas consommé par la gate — le tree "
        "relancerait silencieusement sur le régime dispatché")
    # sélection : la config porte bien chain (les deux côtés)
    sel = mkmod.tree_select_config(128, False, 256, 256, 2048)
    assert sel.chain == "standard" and sel.source == "table"
    sel = mkmod.tree_select_config(32, False, 256, 256, 2048)
    assert sel.chain == "tree" and sel.source == "table"
    # garde des champs morts : chain=standard + config => entrée écartée
    bad = dict(std_ent, BM=16)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [dict(cfg_ent), bad]})
    mkmod.tree_config_cache_clear()
    sel = mkmod.tree_select_config(128, False, 256, 256, 2048)
    assert sel.source == "repli:entree-absente", (
        f"une entrée standard à config morte aurait dû être écartée: {sel}")
    # l'entrée valide n'est pas empoisonnée (isolation de régime)
    sel = mkmod.tree_select_config(32, False, 256, 256, 2048)
    assert sel.source == "table" and sel.chain == "tree"

    # BORNES de régime consommées AU NIVEAU DE LA GATE (revue deepseek Q5c)
    # : table façon livrée (tree ≤32 / standard 33-150 / standard ≥151)
    std150_ent = {"m_max": 150, "naive": False, "chain": "standard"}
    std2_ent = {"m_max": None, "naive": False, "chain": "standard"}
    _write_tree_table(monkeypatch, tmp_path,
                      {"2048": [dict(cfg_ent), std150_ent, std2_ent]})
    mkmod.tree_config_cache_clear()
    _tree_set_gates(max_tokens="256")   # enveloppe du wall (c256)
    assert elig(32) is None
    for m_edge in (33, 150, 151, 256):
        assert elig(m_edge) == "table:chaine-livree", (
            f"M={m_edge} devrait dispatcher (borne d'entrée non consommée)")
    # entrée standard NAIVE : le régime naive dispatche lui aussi
    naive_std = {"m_max": None, "naive": True, "chain": "standard"}
    _write_tree_table(monkeypatch, tmp_path, {"2048": [naive_std]})
    mkmod.tree_config_cache_clear()
    x_n, w1_n, w2_n, w1s_n, w2s_n, ids_n, wts_n, naive_n, sd_n, ed_n = (
        _tree_grouped_ids(8, 8, 256, 256, 2048))
    assert naive_n
    assert mkmod.moe_megakernel_eligible(
        x_n, w1_n, w2_n, ids_n,
        use_int8_w8a8=True, per_act_token_quant=True,
        block_shape=None, quantization_emulation=False,
        activation_is_silu=True, clamp_limit_is_none=True,
        has_lora=False, has_bias=False, expert_map=None,
        apply_router_weight_on_input=False, a1q_scale=None,
    ) == "table:chaine-livree"

    # SITE-LEVEL (revue deepseek Q5b) : le canari ne s'arrête PAS à la gate
    # — le site moteur doit réellement REMPLIR (le launcher n'est JAMAIS
    # appelé) et loguer la raison de dispatch ; au-dessus de la borne, le
    # même site lance bien le launcher (contrepoids positif).
    import vllm.model_executor.layers.fused_moe.experts.triton_moe as tm
    _write_tree_table(monkeypatch, tmp_path,
                      {"2048": [dict(cfg_ent), std150_ent, std2_ent]})
    mkmod.tree_config_cache_clear()
    seen: list[str] = []
    monkeypatch.setattr(
        tm.logger, "warning_once",
        lambda msg, *a: seen.append(msg % a if a else msg))
    launched = {"n": 0}
    monkeypatch.setattr(
        mkmod, "fused_moe_megakernel",
        lambda *a, **k: launched.__setitem__("n", launched["n"] + 1))
    exp = object.__new__(TritonExperts)
    exp._lora_context = None
    exp.quant_config = type("Q", (), {"use_int8_w8a8": True})()
    monkeypatch.setattr(TritonExperts, "per_act_token_quant", True,
                        raising=False)
    monkeypatch.setattr(TritonExperts, "block_shape", None, raising=False)
    monkeypatch.setattr(TritonExperts, "w1_bias", None, raising=False)
    monkeypatch.setattr(TritonExperts, "w2_bias", None, raising=False)
    exp.quantization_emulation = False
    exp.activation_config = type("A", (), {"clamp_limit": None})()

    def site(M_):
        from vllm.model_executor.layers.fused_moe.activation import (
            MoEActivation,
        )
        xs = torch.zeros(M_, 2048, device="cuda", dtype=torch.bfloat16)
        w1s = torch.zeros(256, 512, 2048, device="cuda", dtype=torch.int8)
        w2s = torch.zeros(256, 2048, 256, device="cuda", dtype=torch.int8)
        idss = torch.zeros(M_, 8, device="cuda", dtype=torch.int32)
        return exp._maybe_moe_megakernel(
            None, xs, w1s, w2s, None, idss,
            torch.ones(M_, 1, device="cuda"), None, False,
            MoEActivation.SILU)

    assert site(128) is False, (
        "le site moteur doit replier sur la chaîne livrée à M=128")
    assert launched["n"] == 0, (
        "le launcher tree a tourné sur un régime dispatché — le dispatch "
        "est une gate muette")
    assert any("table:chaine-livree" in s for s in seen), (
        f"la raison de dispatch n'a pas été loguée par le site: {seen}")
    # (contrôle positif du launcher = le canari de champ + l'assert de garde
    # dispatch dans le launcher ; le chemin site complet positif est couvert
    # par test_fallback_is_shipped_path / test_tree_table_entry_fields_consumed)


def test_tree_table_tombstone_hole_no_fallthrough(monkeypatch, tmp_path):
    """BLOQUANT mimo (2026-10-31) : une entrée tree ÉCARTÉE à la validation
    ne doit PAS faire hériter sa plage à l'entrée suivante — sinon c32
    (M=9-32 grouped) bascule silencieusement sur chain=standard et le gain
    −1,2 % disparaît sans aucun signe.  La pierre tombante garde la plage
    en TROU : repli r10 (chain=tree) — et au-dessus du trou, le dispatch
    fonctionne toujours."""
    cfg_ent = {"m_max": 32, "naive": False, "BM": 16, "BKO": 256, "CI": 64,
               "nw1": 2, "ns1": 1, "BN2": 64, "LOCAL_TILES": None,
               "nw2": 2, "ns2": 1}
    broken = dict(cfg_ent, m_max=150, CI=48)      # CI∤I => écartée
    std_ent = {"m_max": None, "naive": False, "chain": "standard"}
    _write_tree_table(monkeypatch, tmp_path,
                      {"2048": [dict(cfg_ent), broken, std_ent]})
    _tree_set_gates()
    # dans la plage de l'entrée écartée (M=48..150) : TROU -> repli r10,
    # JAMAIS chain=standard (le scénario BLOQUANT)
    for M_hole in (48, 100, 150):
        sel = mkmod.tree_select_config(M_hole, False, 256, 256, 2048)
        assert sel.chain == "tree", (
            f"M={M_hole} hérite chain=standard d'une entrée écartée — "
            f"c32/le régime tree serait dispatché en silence: {sel}")
        assert sel.source == "repli:entree-absente", (
            f"M={M_hole} devrait tomber sur le repli r10 (trou): {sel}")
    # au-dessus du trou : le dispatch fonctionne toujours
    sel = mkmod.tree_select_config(200, False, 256, 256, 2048)
    assert sel.chain == "standard" and sel.source == "table"
    # le régime tree d'avant le trou n'est pas touché
    sel = mkmod.tree_select_config(32, False, 256, 256, 2048)
    assert sel.chain == "tree" and sel.source == "table"


def test_tree_table_unknown_key_rejected(monkeypatch, tmp_path):
    """Allowlist de clés (revue mimo Q3) : une typo de clé (chn=, bm=)
    devient un champ MUET — accepter les clés inconnues transformerait la
    table en surface de bugs silencieux (une entrée « chain » typoïsée
    n'est dispatchée par personne)."""
    good = {"m_max": 40, "naive": False, "BM": 16, "BKO": 256, "CI": 64,
            "nw1": 2, "ns1": 1, "BN2": 64, "LOCAL_TILES": None,
            "nw2": 2, "ns2": 1}
    typo = dict(good, m_max=80, chn="standard")     # « chain » typoïsé
    _write_tree_table(monkeypatch, tmp_path, {"2048": [good, typo]})
    _tree_set_gates()
    mkmod.tree_config_cache_clear()
    # l'entrée typoïsée est écartée (allowlist) et sa plage reste un trou
    sel = mkmod.tree_select_config(60, False, 256, 256, 2048)
    assert sel.source == "repli:entree-absente", (
        f"clé inconnue acceptée (ou traversée): {sel}")
    sel = mkmod.tree_select_config(32, False, 256, 256, 2048)
    assert sel.source == "table" and sel.chain == "tree"


def test_tree_launcher_refuses_dispatched_regime(monkeypatch, tmp_path):
    """Garde dispatch du LAUNCHER (revue deepseek Q2/mimo Q2) : un appel
    direct à fused_moe_megakernel sur un régime dispatché doit ÉCHOUER
    FORT (AssertionError) — sinon un futur site qui contournerait la gate
    relancerait le tree silencieusement avec la config r10 inerte."""
    std_ent = {"m_max": None, "naive": False, "chain": "standard"}
    _write_tree_table(monkeypatch, tmp_path, {"2048": [std_ent]})
    _tree_set_gates()
    M, top_k, E, I, K = 128, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive
    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="garde dispatch"):
        fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd, expert_ids=ed)


def test_tree_table_align_grille_guard_mutation(monkeypatch, tmp_path):
    """MUTANT du double appel (site align ↔ launcher grille) : si le tri
    grouped n'utilise PAS le BM de la sélection, la grille ne mappe pas les
    blocs — garbage silencieux.  La garde expert_ids.numel() == n_blocks
    doit le faire échouer FORT (AssertionError), pas doucement."""
    ent = dict(_TBL[2], BM=32)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [ent]})
    _tree_set_gates()
    M, top_k, E, I, K = 128, 8, 256, 256, 2048
    x, w1, w2, w1s, w2s, ids, wts, naive, sd16, ed16 = _tree_grouped_ids(
        M, top_k, E, I, K)
    assert not naive
    # align DEFAUT (16) alors que la sélection dit 32 => la garde casse
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
    )
    sd16, ed16, _ = _prepare_expert_assignment(
        ids, {"BLOCK_SIZE_M": 16}, M, top_k, E, None)
    out = torch.zeros(M, K, device=x.device, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="align/grille"):
        fused_moe_megakernel(
            out, x, w1, w2, wts, ids, None, w1s, w2s,
            naive=naive, sorted_token_ids=sd16, expert_ids=ed16)
    # avec le BM de la sélection : ça tourne (contrôle positif)
    bm = mkmod.moe_megakernel_align_block_m(M, naive, E, I, K)
    assert bm == 32
    sd32, ed32, _ = _prepare_expert_assignment(
        ids, {"BLOCK_SIZE_M": bm}, M, top_k, E, None)
    fused_moe_megakernel(
        out, x, w1, w2, wts, ids, None, w1s, w2s,
        naive=naive, sorted_token_ids=sd32, expert_ids=ed32)
    torch.cuda.synchronize()


def _shipped_table_params():
    """Entrées de table LIVRÉES × shapes réelles — les configs retenues du
    sweep, testées aux DEUX EXTRÉMITÉS de chaque régime (revue mimo : un
    seul M par entrée sous-estime la couverture).  La table livrée doit
    EXISTER avec ses 4 entrées attendues — sinon le test dériverait des
    paramètres synthétiques et comparerait r10 à lui-même (revue deepseek
    M10 : une tautologie verte ne prouve rien).  Sans table pour la forme
    secondaire (E=128,I=512 — repli chaîne standard, choix opérateur), le
    paramètre synthétique garde le chemin de repli vivant, sur un M où la
    config r10 COMPILE (à I=512 le régime M≥40 déborde le LDS)."""
    params = []
    for E, I in ((256, 256), (128, 512)):
        table, _src = mkmod.get_tree_config_table(E, I)
        if I == 256:
            assert table is not None and len(table.get(2048, [])) == 4, (
                f"table livrée attendue (4 entrées K=2048) absente pour "
                f"E={E},I={I} — le test deviendrait tautologique: "
                f"{None if table is None else list(table)}")
        entries = ((table or {}).get(2048) or [None])
        prev: dict[bool, int] = {}
        for ent in entries:
            if ent is None:
                params.append((E, I, 128 if I == 256 else 32, None,
                               f"E{E}-I{I}-repli"))
                continue
            naive = bool(ent["naive"])
            m_max = ent["m_max"]
            low = max(prev.get(naive, 0) + 1, 1 if naive else E // (8 * 4) + 1)
            high = m_max if m_max is not None else (256 if I == 256 else 128)
            if naive:
                high = min(high, max(1, E // (8 * 4)))
            else:
                low = max(low, E // (8 * 4) + 1)
            prev[naive] = m_max if m_max is not None else high
            if low > high:
                continue    # entrée non atteignable pour cette forme
            for M in dict.fromkeys((low, high)):
                params.append((E, I, M, ent,
                               f"E{E}-I{I}-{naive}-{m_max}-{M}"))
    return params


_TABLE_PARAMS = _shipped_table_params()


def _ids_for_bm(M, top_k, E, I, K, bm, prob=None):
    """(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed) — avec `prob` fourni,
    RÉUTILISE le MÊME problème (un make_problem par appel = des données
    aléatoires DIFFÉRENTES : comparer deux runs sur deux problèmes ne prouve
    rien — leçon de mesure/attribution)."""
    if prob is None:
        prob = _tree_problem(M, top_k, E, I, K, True)
    x, w1, w2, w1s, w2s, ids, wts = prob
    naive = M * top_k * 4 <= E
    sd = ed = None
    if not naive:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _prepare_expert_assignment,
        )
        sd, ed, _ = _prepare_expert_assignment(
            ids, {"BLOCK_SIZE_M": bm}, M, top_k, E, None)
    return prob + (naive, sd, ed)


def _cfg_from_entry(ent):
    if ent is None:
        return None   # repli : sélection du launcher (config r10)
    if ent.get("chain", "tree") == "standard":
        return "standard"   # entrée de DISPATCH — pas de config tree
    return mkmod.TreeTileConfig(
        ent["BM"], ent["BKO"], ent["CI"], ent["nw1"], ent["ns1"],
        ent["BN2"], ent["LOCAL_TILES"], ent["nw2"], ent["ns2"], "table")


@pytest.mark.parametrize("E,I,M,ent,tag", _TABLE_PARAMS,
                         ids=[p[4] for p in _TABLE_PARAMS])
def test_tree_table_shipped_contract_and_bits(E, I, M, ent, tag):
    """CHAQUE config retenue de la table livrée : (1) contrat numérique
    (rel_err < 3 % vs la référence sémantique livrée, échelles 3-D
    [E, N, 1] réelles) ; (2) **bit-identique** à la config r10 — c'est la
    preuve que la table change la SCHEDULING, pas l'arithmétique (gate
    AIME25 allégée, rapport §gate).  Si un jour bits=DIFF, le gate AIME25
    complet redevient NON NÉGOCIABLE."""
    _tree_set_gates()
    top_k, K = 8, 2048
    cfg = _cfg_from_entry(ent)
    if cfg == "standard":
        # CONTRAT d'une entrée de DISPATCH (campagne c128 2026-10-31) : pas
        # de pipeline tree — la sélection porte chain=standard et la gate
        # replie la chaîne livrée (consommation prouvée par
        # test_tree_table_chain_dispatch_consumed).  Ici : la table LIVRÉE
        # porte bien le dispatch à ce M (pas de config morte déguisée).
        sel = mkmod.tree_select_config(M, M * top_k * 4 <= E, E, I, K)
        assert sel.chain == "standard" and sel.source == "table", (
            f"{tag}: entrée de dispatch non sélectionnée à M={M}: {sel}")
        return
    r10 = mkmod.tree_default_config(M, M * top_k * 4 <= E, "repli:test")
    prob = _tree_problem(M, top_k, E, I, K, True)
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _ids_for_bm(
        M, top_k, E, I, K, (cfg or r10).BM, prob)
    out_tab = _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed,
                             cfg=cfg)
    x2, w12, w22, w1s2, w2s2, ids2, wts2, naive2, sd2, ed2 = _ids_for_bm(
        M, top_k, E, I, K, r10.BM, prob)   # MÊME problème (attribution)
    out_r10 = _tree_pipeline(x2, w12, w22, w1s2, w2s2, ids2, wts2, naive2,
                             sd2, ed2, cfg=r10)
    ref = reference_chain(x, w1, w2, normalize_w_scale(w1s),
                          normalize_w_scale(w2s), ids, wts, naive)
    err = float((out_tab.float() - ref.float()).abs().max()
                / ref.float().abs().max().clamp_min(1e-6))
    assert err < 0.03, f"{tag}: hors contrat rel_err={err}"
    assert torch.equal(out_tab, out_r10), (
        f"{tag}: la config de table modifie les BITS vs r10 — scheduling "
        "pur RÉFUTÉ : re-vérifier le gate de cohérence (AIME25 complet "
        "redevient non négociable)")


@pytest.mark.parametrize("E,I,M,ent,tag", _TABLE_PARAMS,
                         ids=[p[4] for p in _TABLE_PARAMS])
def test_tree_table_shipped_tile_coverage_poison(E, I, M, ent, tag):
    """CHAQUE config retenue : couverture de tuiles prouvée au poison NaN
    (leçon tile0 — un groupe de tuiles jamais écrit = NaN en sortie ; un
    recouvrement = divergence vs run propre)."""
    _tree_set_gates()
    top_k, K = 8, 2048
    cfg = _cfg_from_entry(ent)
    if cfg == "standard":
        # entrée de DISPATCH : pas de tuiles tree à couvrir (le chemin tree
        # n'est pas lancé — cf. test_tree_table_chain_dispatch_consumed)
        return
    bm = (cfg or mkmod.tree_default_config(M, M * top_k * 4 <= E,
                                           "repli:test")).BM
    prob = _tree_problem(M, top_k, E, I, K, True)
    x, w1, w2, w1s, w2s, ids, wts, naive, sd, ed = _ids_for_bm(
        M, top_k, E, I, K, bm, prob)
    num_pairs = M * top_k

    def run(patched):
        def _run():
            return _tree_pipeline(x, w1, w2, w1s, w2s, ids, wts, naive,
                                  sd, ed, cfg=cfg)
        if not patched:
            return _run()
        real_empty = torch.empty
        seen: dict[int, bool] = {}

        def poisoned_empty(*args, **kwargs):
            t = real_empty(*args, **kwargs)
            if (t.dim() == 2 and t.size(0) == num_pairs
                    and t.size(1) in (I, K)):
                t.fill_(float("nan"))
                seen[t.size(1)] = True
            return t
        with pytest.MonkeyPatch.context() as m:
            m.setattr(mkmod.torch, "empty", poisoned_empty)
            out = _run()
        assert seen.get(I) and seen.get(K), (
            f"{tag}: le poison n'a jamais frappé les workspaces (vu={seen}) "
            "— le test ne prouve rien")
        return out

    out_clean = run(False)
    out_poisoned = run(True)
    assert out_clean.abs().max() > 0
    assert not out_poisoned.isnan().any(), (
        f"{tag}: NaN en sortie — une tuile de sortie n'a jamais été écrite "
        "(trou de couverture)")
    assert torch.equal(out_clean, out_poisoned), (
        f"{tag}: sortie différente avec workspaces empoisonnés — garbage "
        "non écrit ou tuile recouverte")


def test_tree_forme_non_couverte_repli_standard(monkeypatch, tmp_path):
    """Règle de COUVERTURE (2026-10-30) : la config de repli r10 n'est
    validée que sur la forme de référence I=256 — à I=512 elle ne compile
    même pas (LDS, mesuré).  Toute forme hors table ET hors référence doit
    tomber sur la CHAÎNE LIVRÉE (choix opérateur : « un repli vers le
    chemin standard suffit pour le prefill »), pas sur une config qui
    casserait au compile.  Et la forme de référence reste éligible en repli
    (le bras r10 = knob off doit tourner)."""
    from vllm.model_executor.layers.fused_moe.moe_megakernel import (
        moe_megakernel_eligible,
    )
    _tree_set_gates()
    top_k = 8

    def elig(M, E, I, K):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        w1 = torch.zeros(E, 2 * I, K, device="cuda", dtype=torch.int8)
        w2 = torch.zeros(E, K, I, device="cuda", dtype=torch.int8)
        ids = torch.zeros(M, top_k, device="cuda", dtype=torch.int32)
        return moe_megakernel_eligible(
            hidden_states=x, w1=w1, w2=w2, topk_ids=ids,
            use_int8_w8a8=True, per_act_token_quant=True,
            block_shape=None, quantization_emulation=False,
            activation_is_silu=True, clamp_limit_is_none=True,
            has_lora=False, has_bias=False, expert_map=None,
            apply_router_weight_on_input=False, a1q_scale=None,
        )

    # forme NON couverte (I=512 sans table) => chaîne livrée
    monkeypatch.delenv("VLLM_MOE_MEGAKERNEL_TREE_TABLE", raising=False)
    mkmod.tree_config_cache_clear()
    r = elig(32, 128, 512, 2048)
    assert r == "tree-forme-non-couverte", (
        f"I=512 sans table doit replier sur la chaîne livrée, pas sur une "
        f"config r10 qui ne compile pas (raison: {r})")
    # forme de référence (I=256) : éligible même en repli (knob off = bras r10)
    os.environ["VLLM_MOE_MEGAKERNEL_TREE_TABLE"] = "0"
    try:
        assert elig(32, 256, 256, 2048) is None, (
            "la forme de référence doit rester éligible en repli (bras r10)")
    finally:
        del os.environ["VLLM_MOE_MEGAKERNEL_TREE_TABLE"]
    # I=512 AVEC table couvrant l'appel : éligible (la table est la voie)
    _write_tree_table(monkeypatch, tmp_path,
                      {"2048": [dict(_TBL[1])]}, E=128, I=512)
    assert elig(32, 128, 512, 2048) is None, (
        "I=512 avec table couvrante doit être éligible")


def test_tree_table_entry_validation_classes(monkeypatch, tmp_path):
    """Validation de table au CHARGEMENT (revues adversariales 2026-10-30) :
    chaque classe de défaut refuse l'entrée (warning nommant index + champ)
    sans empoisonner les autres régimes, et les défauts STRUCTURELS rejettent
    la table entière.  Mutants : chaque défaut ci-dessous est une table qui
    passerait sans la validation — CI∤I corrompait silencieusement, le
    budget LDS cassait au compile, le 1-D naive régressait c1 de +37 %."""
    good = dict(_TBL[1])          # grouped, m_max=40

    def sel():
        mkmod.tree_config_cache_clear()
        return mkmod.tree_select_config(32, False, 256, 256, 2048)

    def sel_naive():
        mkmod.tree_config_cache_clear()
        return mkmod.tree_select_config(8, True, 256, 256, 2048)

    # 1. CI non puissance de 2 (≠ diviseur de I) => entrée écartée ; table
    # d'une SEULE entrée invalide => table rejetée (aucune entrée valide)
    e = dict(good, CI=48)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 2. naive avec LOCAL_TILES != 1 => écartée (piège 1-D naive, +37 % M=1)
    e = dict(_TBL[0], LOCAL_TILES=None)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel_naive().source.startswith("repli:table-invalide")
    # 3. non puissance de 2 (BM=48) => écartée (tl.arange l'exige)
    e = dict(good, BM=48)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 4. budget LDS pass2 dépassé => écartée (OutOfResources au compile)
    e = dict(good, BN2=256, ns2=3)   # (3-1)*256*256 = 131072 > 65536
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 5. budget LDS pass1 dépassé => écartée (ns1=3 = « Required 98304 »)
    e = dict(good, ns1=3)            # (3-1)*256*64*3 = 98304 > 65536
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 6. entrée valide + entrée cassée : la valide SURVIT (isolation de
    # régime — revue mimo « une entrée non concernée ne décide de rien »),
    # le régime cassé tombe sur repli:entree-absente
    e = dict(good, CI=48)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [dict(_TBL[0]), e]})
    cfg = sel_naive()
    assert cfg.source == "table", (
        f"l'entrée naive valide a été empoisonnée: {cfg.source}")
    assert sel().source == "repli:entree-absente"   # grouped cassé => repli
    # 7. ordre des bornes violé => table entière rejetée (l'ordre EST la
    # sémantique de sélection)
    inv = [dict(_TBL[1], m_max=100), dict(_TBL[2], m_max=50)]
    _write_tree_table(monkeypatch, tmp_path, {"2048": inv})
    assert sel().source.startswith("repli:table-invalide")
    # 8. m_max=null en tête masque tout => rejeté (même garde d'ordre)
    inv = [dict(_TBL[2]), dict(_TBL[1])]
    _write_tree_table(monkeypatch, tmp_path, {"2048": inv})
    assert sel().source.startswith("repli:table-invalide")
    # 9. chain invalide => écartée
    e = dict(good, chain="bogus")
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 10. chain=standard QUI PORTE de la config => écartée (champ mort :
    # la chaîne livrée ne consomme pas BM/BN2/… — l'invariant « tout champ
    # présent est consommé » interdit les deux à la fois)
    e = dict(good, chain="standard")
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 11. chain=standard SANS config => sélectionné (dispatch)
    e = {"m_max": 40, "naive": False, "chain": "standard"}
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    cfg = sel()
    assert cfg.source == "table" and cfg.chain == "standard"
    # 12. entrée standard invalide n'empoisonne pas une entrée tree valide
    e = {"m_max": 40, "naive": False, "chain": "standard", "BM": 16}
    _write_tree_table(monkeypatch, tmp_path, {"2048": [dict(_TBL[0]), e]})
    cfg = sel_naive()
    assert cfg.source == "table" and cfg.chain == "tree"
    # --- L1 (2026-10-31) : champs de staging chunké W2CK/W2PIPE ---
    # 13. W2CK > I (ne peut pas découper I) => écartée
    e = dict(good, W2CK=512)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 14. W2CK non puissance de 2 => écartée (tl.arange l'exige)
    e = dict(good, W2CK=48)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 15. W2PIPE SANS W2CK effectif => champ mort (la boucle de chunks
    # n'existe pas) => écartée, pas acceptée silencieusement — TOUS les
    # W2PIPE explicites sont couverts, y compris 0 (revue mimo R5 : le 0
    # explicite ne fait pas plus qu'un 2 sans chunk)
    for _wp in (0, 1, 2):
        e = dict(good, W2PIPE=_wp)
        _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
        assert sel().source.startswith("repli:table-invalide"), (
            f"W2PIPE={_wp} sans W2CK accepté (champ mort)")
    # 15b. idem avec W2CK == I explicite (chunk effectif = 1 chunk = r10)
    e = dict(good, W2CK=256, W2PIPE=2)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 16. W2PIPE hors {0,1,2} => écartée
    e = dict(good, W2CK=64, W2PIPE=3)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 17. chain=standard QUI PORTE W2CK => écartée (champ mort, comme BM)
    e = {"m_max": 40, "naive": False, "chain": "standard", "W2CK": 64}
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 18. budget LDS chunké dépassé => écartée (max(staging, anneau))
    e = dict(good, W2CK=128, BN2=256, ns2=5)   # (5-1)*128*256 = 131072
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    assert sel().source.startswith("repli:table-invalide")
    # 19. entrée L1 VALIDE : sélectionnée ET les champs sont portés jusqu'au
    # TreeTileConfig (canari de consommation aval — sinon le launcher ne
    # verrait que les défauts 0)
    e = dict(good, W2CK=64, W2PIPE=2)
    _write_tree_table(monkeypatch, tmp_path, {"2048": [e]})
    cfg = sel()
    assert cfg.source == "table", cfg.source
    assert cfg.W2CK == 64 and cfg.W2PIPE == 2, (
        f"W2CK/W2PIPE non portés par la config sélectionnée: {cfg}")


def test_tree_table_corrupt_file_falls_back(monkeypatch, tmp_path):
    """Pannes de FICHIER = repli logué, jamais une exception dans la
    forward (revues deepseek M4/mimo : le contrat « la table ne casse jamais
    le chemin mesuré » couvre les fichiers — JSON tronqué sur ce nœud est un
    scénario réel, pas théorique).  Mutant : sans le try/except, chaque cas
    ci-dessous tue la première forward."""
    name = mkmod.tree_config_file_name(256, 256)
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))
    for label, content in (
            ("json tronqué", '{"2048": [{"m_max"'),
            ("clé non-entière", '{"version": 2, "2048": []}'),
            ("racine non-dict", '[1, 2, 3]'),
            ("entrée non-dict", '{"2048": [42]}')):
        (tmp_path / name).write_text(content)
        mkmod.tree_config_cache_clear()
        cfg = mkmod.tree_select_config(32, False, 256, 256, 2048)
        assert cfg.source.startswith("repli:"), f"{label}: {cfg.source}"
        assert cfg == mkmod.tree_default_config(32, False, cfg.source), (
            f"{label}: le repli doit être la config r10 exacte")
