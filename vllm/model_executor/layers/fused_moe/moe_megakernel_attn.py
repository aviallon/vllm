# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INC-B — attention core DECODE fusionnée en un seul lancement.

Campagne MEGAKERNEL full-forward 2026-10-27/28 (MI210 gfx90a, Triton 3.8 HIP) ;
mandat INC-B « core attention + GDN in-kernel » :
`research/moe-megakernel-campaign-2026-10-27/TOUR3-FULL-FORWARD-DESIGN.md`
§1.2 (table attention), §3.6, §5.2.  Ce module fusionne la chaîne attention
**decode** livrée (shapes locales TP=2 qwen3.6-35b-a3b : 8 têtes q, 1 tête kv,
head_dim 256, rotary_dim 64, mrope [11,11,10] interleaved) :

``fused_qk_rmsnorm_rope_gate`` (qk-RMSNorm par tête + RoPE NeoX PARTIEL +
copie gate brute) → ``unified_attention`` (core decode vs KV cache
int8_per_token_head paged) → ``attn_output * sigmoid(gate)`` —

en **UN lancement** (`qwen3_attn_core_fusion_kernel`) : programme =
(token, tête q), phases séquentielles dans le même CTA.  À S grand le
découpage en tranches sera l'infrastructure INC-D (file de travail,
`ATTN_DECODE` par tranche + `ATTN_COMBINE` du prior art Cohere) — c'est la
SUITE, pas v0 : v0 = un programme par (token, tête).

**Contrat** (composition des primitives livrées) :

* qk-RMSNorm : ``y = (x * rsqrt(mean(x²) + eps) * (w + norm_beta))`` par
  tête, **round-trip bf16** (INPUT_DTYPE) — VERBATIM
  `_fused_qk_rmsnorm_rope_gate_kernel` (fused_qk_norm_rope.py) : mêmes
  expressions, même arrondi, y compris la re-normalisation des moitiés
  rotées rechargées depuis x brut ;
* RoPE NeoX PARTIEL sur ``[0, rotary_dim)`` (moitiés [o1|o2] croisées),
  mapping mrope interleaved T/H/W — VERBATIM (mêmes masques
  ``i%3``/``3*section``) ; le reste de la tête passe RMSNorm-seul ;
* gate : copie BRUTE pré-sigmoid (``[q|gate]`` par tête de ``q_gate``) ;
* core attention decode : softmax online fp32 (expressions de
  `softmax_step` livré, 1 ligne), scores ``S = softmax_scale · Σ_d
  q_d · (k_int8_d · k_scale)`` et PV ``Σ_t p_t · (v_int8_t · v_scale)`` en
  **fp32 sur K/V déquantifiés per-(token, tête)** ; cache paged
  (block_table, seqused_k), causal decode = positions ``[0, seq_len)`` ;
* épilogue : ``out = σ(gate) · attn_acc`` stocké bf16 — **contrat aval =
  ce que o_proj consomme** [M, num_heads*head_dim] ;
* lignes nulles (``seq_idx <= 0``, NULL_BLOCK_ID=0 — contrat state_idx du
  GDN) : sorties ZÉRO (out/q_out/k_out/gate_out), cache non lu ;
  ``seq_idx`` est l'indice DIRECT dans block_table/seqused_k (la rangée 0
  est la sentinelle nulle, jamais lue) ;
* le cache KV est **lecture seule** ; l'écriture de k/v dans le cache est
  HORS SCOPE v0 (INC-D l'absorbera) : le test pré-remplit le cache.  Le
  kernel calcule quand même k (RMSNorm+RoPE) et le restitue dans ``k_out``
  = la charge utile de l'écriture cache à venir (fusion des écritures
  intermédiaires q/k/v, §3.6) — single-writer : seule la tête q
  ``h % (num_q_heads/num_kv_heads) == 0`` (propriétaire) écrit ``k_out``.

⚠ **Écarts NOMMÉS vs le livré** (doctrine 2026-10-24 : jugés par tolérance
et gates de tâche, pas par bit-exactitude) :

1. QK en **fp32 sur K déquantifié** vs livré en **int8 QK** (requant
   per-row de Q, dot i32, dequants repliés post-dot) ; PV en **fp32** vs
   livré en **bf16** (``P_v = (P·v_scale).to(bf16)`` dot V bf16) ;
2. épilogue : ``σ(gate)·acc`` en fp32 puis cast bf16 vs livré
   ``attn_bf16 · σ(gate)_bf16`` — le fusionné est meilleur d'un arrondi,
   jamais pire ;
3. ``k_out`` calculé mais NON écrit au cache (hors scope v0) — le cache
   test est pré-rempli y compris la position courante.
   Jugement : contrat vs référence torch fp32 sur KV déquantifié (tolérance
   serrée : réordonnancement softmax online + arrondi bf16 sortie) et vs
   chaîne livrée composée (tolérance LARGE : requant int8 Q + PV bf16 +
   épilogue — voir tests).

Gate ``VLLM_MOE_MEGAKERNEL_ATTN`` (défaut OFF) — **AUCUN câblage moteur**
(celui-ci est INC-D).  Gate OFF = repli = chaîne livrée VERBATIM
(``fused_qk_rmsnorm_rope_gate`` + ``unified_attention`` +
``attn_output * sigmoid(gate)``).  Hooks de mutation (tests « break the
fix ») : ``_mut_kv_head_map`` (tout le monde lit la tête kv 0) et
``_mut_no_mrope`` (positions 1D forcées) — jamais True en prod.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import triton
import triton.language as tl

from vllm import envs

logger = logging.getLogger(__name__)

__all__ = [
    "qwen3_attn_norm_rope_row",
    "qwen3_attn_core_fusion_kernel",
    "qwen3_attn_core_fusion",
    "qwen3_attn_core_fallback",
    "attn_core_fusion_enabled",
]

# Tuile de lecture KV (positions de cache par itération).  Le mapping
# bloc physique est par ÉLÉMENT (seq_offset // BLOCK_SIZE) — comme le
# chemin livré non-TD — donc TILE et block_size sont indépendants (le
# test couvre block_size=16 < TILE : une tuile enjambe deux blocs).
ATTN_KV_TILE = 32
ATTN_NUM_WARPS = 4
ATTN_NUM_STAGES = 2


@triton.jit
def qwen3_attn_norm_rope_row(
    in_base,
    w_ptr,
    out_base,
    cos_sin_cache_ptr,
    positions_ptr,
    cache_stride_p: tl.int64,
    positions_stride_m: tl.int64,
    positions_stride_t: tl.int64,
    token,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    eps: tl.constexpr,
    norm_beta: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    NO_MROPE: tl.constexpr,
):
    """RMSNorm par tête + RoPE NeoX PARTIEL — VERBATIM du kernel livré.

    Expressions reprises de `_fused_qk_rmsnorm_rope_gate_kernel`
    (fused_qk_norm_rope.py), corps identique : variance sur head_dim
    entier, round-trip INPUT_DTYPE avant RoPE, moitiés rotées rechargées
    depuis x BRUT puis re-normalisées, mapping mrope interleaved
    (``i%3``), stockage bf16.  Seule différence : ``token`` est passé en
    argument (le lit ``program_id(0)``) et ``HAS_PASS`` est inline
    (``rotary_dim < head_dim``, constexpr).
    """
    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < head_dim
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / head_dim
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32) + norm_beta
    # Round-trip INPUT_DTYPE : l'entrée RoPE = le comportement stockage
    # bf16 du chemin livré (qk_rmsnorm -> mémoire -> apply_rope).
    x_norm = (x * inv_rms * w).to(INPUT_DTYPE).to(tl.float32)

    # Queue [rotary_dim, head_dim) : RMSNorm-seul (le bloc roté est
    # réécrit par le stockage RoPE ci-dessous).
    if rotary_dim < head_dim:
        pass_mask = head_mask & (head_offs >= rotary_dim)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # RoPE partiel sur les rotary_dim premiers éléments — les moitiés
    # normalisées sont recalculées sur un bloc plus petit (pas de slicing
    # de sous-vecteur en Triton ; le rechargement tombe en L1).
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < half_rotary
    x_rot1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    x_rot2 = tl.load(in_base + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    w_rot1 = (
        tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32) + norm_beta
    )
    w_rot2 = (
        tl.load(w_ptr + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        + norm_beta
    )
    x_rot1 = (x_rot1 * inv_rms * w_rot1).to(INPUT_DTYPE).to(tl.float32)
    x_rot2 = (x_rot2 * inv_rms * w_rot2).to(INPUT_DTYPE).to(tl.float32)

    # int64 systématique pour les positions (pas de débordement d'adresse).
    pos_t = tl.load(positions_ptr + token * positions_stride_t).to(tl.int64)
    if HAS_MROPE and not NO_MROPE:
        pos_h = tl.load(
            positions_ptr + positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        pos_w = tl.load(
            positions_ptr + 2 * positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        is_h = (rot_offs % 3 == 1) & (rot_offs < 3 * MROPE_SECTION_H)
        is_w = (rot_offs % 3 == 2) & (rot_offs < 3 * MROPE_SECTION_W)
        pos = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos_t))
    else:
        pos = pos_t
    cache_offset = pos * cache_stride_p
    cos = tl.load(
        cos_sin_cache_ptr + cache_offset + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_offset + half_rotary + rot_offs,
        mask=rot_mask,
        other=0.0,
    ).to(tl.float32)

    o1 = x_rot1 * cos - x_rot2 * sin
    o2 = x_rot2 * cos + x_rot1 * sin
    tl.store(out_base + rot_offs, o1, mask=rot_mask)
    tl.store(out_base + half_rotary + rot_offs, o2, mask=rot_mask)


@triton.jit
def qwen3_attn_core_fusion_kernel(
    # --- qk-norm + RoPE + gate (entrées de la chaîne livrée) ---
    q_gate_ptr,  # [M, num_q_heads*2*head_dim] bf16 — par tête : [q|gate]
    k_ptr,  # [M, num_kv_heads*head_dim] bf16 — BRUT (pré-norm)
    q_weight_ptr,  # [head_dim] fp32
    k_weight_ptr,  # [head_dim] fp32
    cos_sin_cache_ptr,  # [max_pos, rotary_dim] packé [cos|sin]
    positions_ptr,  # [M] ou [3, M] int32/int64
    # --- cache KV int8 per-token-head (LECTURE SEULE) ---
    key_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim] int8
    value_cache_ptr,  # idem
    k_scale_cache_ptr,  # [num_blocks, block_size, num_kv_heads] fp32
    v_scale_cache_ptr,  # idem
    block_table_ptr,  # [num_seqs, max_blocks] int32
    seqused_k_ptr,  # [num_seqs] int32 — longueur K par séquence
    seq_idx_ptr,  # [M] int32 — state_idx (<=0 = ligne nulle)
    # --- sorties (buffers FOURNIS — sentinelles testables) ---
    out_ptr,  # [M, num_q_heads*head_dim] — attn_out GATÉ (contrat o_proj)
    q_out_ptr,  # [M, num_q_heads*head_dim] — q post-norm+rope
    k_out_ptr,  # [M, num_kv_heads*head_dim] — k post-norm+rope
    gate_out_ptr,  # [M, num_q_heads*head_dim] — gate BRUT pré-sigmoid
    # --- scalaires (jamais de copie H2D par lancement) ---
    softmax_scale,
    num_valid,
    # --- strides ---
    stride_qg_t: tl.int64,
    stride_k_t: tl.int64,
    stride_out_t: tl.int64,
    stride_qo_t: tl.int64,
    stride_ko_t: tl.int64,
    stride_go_t: tl.int64,
    stride_cs_p: tl.int64,
    stride_pos_m: tl.int64,
    stride_pos_t: tl.int64,
    stride_kc_blk: tl.int64,
    stride_kc_slot: tl.int64,
    stride_kc_head: tl.int64,
    stride_kc_dim: tl.int64,
    stride_vc_blk: tl.int64,
    stride_vc_slot: tl.int64,
    stride_vc_head: tl.int64,
    stride_vc_dim: tl.int64,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    stride_bt_seq: tl.int64,
    stride_bt_block: tl.int64,
    # --- formes / constexpr ---
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    eps: tl.constexpr,
    norm_beta: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    # hooks de mutation (tests « break the fix » — jamais True en prod) :
    MUT_KV_HEAD_MAP: tl.constexpr = False,  # toutes les têtes q lit kv 0
    MUT_NO_MROPE: tl.constexpr = False,  # positions 1D forcées (mrope off)
):
    """Un programme = (token, tête q) — phases séquentielles (docstring module).

    Single-writer sur ``k_out`` : seule la tête q ``h % GROUP == 0``
    (propriétaire de la tête kv ``h // GROUP``) écrit ; les autres têtes
    du groupe lisent le cache (le mapping GQA est le cœur du contrat).
    """
    tok = tl.program_id(0)
    h = tl.program_id(1)
    if tok >= num_valid:
        return

    dim_offs = tl.arange(0, HEAD_BLOCK)
    dim_mask = dim_offs < head_dim
    GROUP = num_q_heads // num_kv_heads

    qo_base = q_out_ptr + tok * stride_qo_t + h * head_dim
    go_base = gate_out_ptr + tok * stride_go_t + h * head_dim
    out_base = out_ptr + tok * stride_out_t + h * head_dim

    # ---- ligne nulle (state_idx <= 0, NULL_BLOCK_ID=0) : sorties ZÉRO,
    #      cache non lu — contrat state_idx (voir docstring module). ----
    s = tl.load(seq_idx_ptr + tok).to(tl.int64)
    if s <= 0:
        zeros = tl.zeros([HEAD_BLOCK], dtype=tl.float32)
        tl.store(qo_base + dim_offs, zeros, mask=dim_mask)
        tl.store(go_base + dim_offs, zeros, mask=dim_mask)
        tl.store(out_base + dim_offs, zeros, mask=dim_mask)
        if h % GROUP == 0:
            ko_zero = k_out_ptr + tok * stride_ko_t + (h // GROUP) * head_dim
            tl.store(ko_zero + dim_offs, zeros, mask=dim_mask)
        return

    # mapping GQA : tête q h -> tête kv h // GROUP (mutation : force 0)
    if MUT_KV_HEAD_MAP:
        kv_head = 0
    else:
        kv_head = h // GROUP

    # ------------------------------------------------------------------
    # Phase 1a — qk-RMSNorm + RoPE partiel (VERBATIM livré) + gate brut.
    # ------------------------------------------------------------------
    q_in_base = q_gate_ptr + tok * stride_qg_t + h * 2 * head_dim
    qwen3_attn_norm_rope_row(
        q_in_base,
        q_weight_ptr,
        qo_base,
        cos_sin_cache_ptr,
        positions_ptr,
        stride_cs_p,
        stride_pos_m,
        stride_pos_t,
        tok,
        head_dim,
        rotary_dim,
        half_rotary,
        eps,
        norm_beta,
        INPUT_DTYPE,
        HEAD_BLOCK,
        ROT_HALF_BLOCK,
        HAS_MROPE,
        MROPE_SECTION_H,
        MROPE_SECTION_W,
        MUT_NO_MROPE,
    )
    g = tl.load(q_in_base + head_dim + dim_offs, mask=dim_mask, other=0.0)
    tl.store(go_base + dim_offs, g, mask=dim_mask)

    # Phase 1b — k : même norm+rope, single-writer (propriétaire).
    if h % GROUP == 0:
        ko_base = k_out_ptr + tok * stride_ko_t + kv_head * head_dim
        k_in_base = k_ptr + tok * stride_k_t + kv_head * head_dim
        qwen3_attn_norm_rope_row(
            k_in_base,
            k_weight_ptr,
            ko_base,
            cos_sin_cache_ptr,
            positions_ptr,
            stride_cs_p,
            stride_pos_m,
            stride_pos_t,
            tok,
            head_dim,
            rotary_dim,
            half_rotary,
            eps,
            norm_beta,
            INPUT_DTYPE,
            HEAD_BLOCK,
            ROT_HALF_BLOCK,
            HAS_MROPE,
            MROPE_SECTION_H,
            MROPE_SECTION_W,
            MUT_NO_MROPE,
        )

    # ------------------------------------------------------------------
    # Phase 2 — core attention decode vs cache int8 per-token-head.
    # QK/PV en fp32 sur K/V DÉQUANTIFIÉS (écarts NOMMÉS 1 : le livré fait
    # du QK int8 requant per-row et du PV bf16).  Softmax online :
    # expressions de `softmax_step` livré (1 ligne).  q relu depuis q_out
    # = les valeurs bf16 EXACTES vues par le livré (round-trip honnête).
    # ------------------------------------------------------------------
    L = tl.load(seqused_k_ptr + s).to(tl.int64)
    q = tl.load(qo_base + dim_offs, mask=dim_mask, other=0.0).to(tl.float32)

    offs_t = tl.arange(0, TILE)
    m = tl.full([1], float("-inf"), dtype=tl.float32)
    l = tl.full([1], 0.0, dtype=tl.float32)
    acc = tl.zeros([HEAD_BLOCK], dtype=tl.float32)
    num_tiles = tl.cdiv(L, TILE)
    for j in range(0, num_tiles):
        seq_off = j * TILE + offs_t
        valid = seq_off < L
        blk = tl.load(
            block_table_ptr
            + s * stride_bt_seq
            + (seq_off // BLOCK_SIZE) * stride_bt_block,
            mask=valid,
            other=0,
        ).to(tl.int64)
        slot = seq_off % BLOCK_SIZE

        # K tile [TILE, HEAD_BLOCK] int8 -> déquant per-(token, tête)
        k_i8 = tl.load(
            key_cache_ptr
            + blk[:, None] * stride_kc_blk
            + slot[:, None] * stride_kc_slot
            + kv_head * stride_kc_head
            + dim_offs[None, :] * stride_kc_dim,
            mask=valid[:, None] & dim_mask[None, :],
            other=0,
        )
        k_scales = tl.load(
            k_scale_cache_ptr
            + blk * stride_ks_blk
            + slot * stride_ks_slot
            + kv_head * stride_ks_head,
            mask=valid,
            other=1.0,
        )
        k_deq = k_i8.to(tl.float32) * k_scales[:, None]

        # S [TILE] fp32 — softmax_scale replié dans le score (comme le
        # livré : score_scale * k_scales fusionnés post-dot).
        s_qk = tl.sum(q[None, :] * k_deq, axis=1) * softmax_scale
        s_qk = tl.where(valid, s_qk, float("-inf"))

        # softmax online (expressions softmax_step livré, BLOCK_M=1)
        m_j = tl.maximum(m, tl.max(s_qk, axis=0, keep_dims=True))
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
        p = tl.exp(s_qk - m_j)
        alpha = tl.exp(m - m_j)
        l = l * alpha + tl.sum(p, axis=0, keep_dims=True)
        acc = acc * alpha

        # V tile [TILE, HEAD_BLOCK] int8 -> déquant ; PV fp32 (livré : bf16)
        v_i8 = tl.load(
            value_cache_ptr
            + blk[:, None] * stride_vc_blk
            + slot[:, None] * stride_vc_slot
            + kv_head * stride_vc_head
            + dim_offs[None, :] * stride_vc_dim,
            mask=valid[:, None] & dim_mask[None, :],
            other=0,
        )
        v_scales = tl.load(
            v_scale_cache_ptr
            + blk * stride_vs_blk
            + slot * stride_vs_slot
            + kv_head * stride_vs_head,
            mask=valid,
            other=1.0,
        )
        v_deq = v_i8.to(tl.float32) * v_scales[:, None]
        acc += tl.sum(p[:, None] * v_deq, axis=0)
        m = m_j

    attn = acc / l

    # ------------------------------------------------------------------
    # Phase 3 — épilogue σ(gate)·attn_out -> out (contrat o_proj).
    # Écart NOMMÉ 2 : σ(gate)·acc en fp32 puis cast bf16 (le livré
    # multiplie deux bf16) — meilleur d'un arrondi, jamais pire.
    # ------------------------------------------------------------------
    o = attn * tl.sigmoid(g.to(tl.float32))
    tl.store(out_base + dim_offs, o, mask=dim_mask)


# ---------------------------------------------------------------------------
# API python
# ---------------------------------------------------------------------------
_LOGGED: set[str] = set()


def _log_once(tag: str, msg: str, *args: Any) -> None:
    if tag not in _LOGGED:
        _LOGGED.add(tag)
        logger.info(msg, *args)


def attn_core_fusion_enabled() -> bool:
    """Gate INC-B ``VLLM_MOE_MEGAKERNEL_ATTN`` (défaut OFF = repli livré).

    ⚠ La variable n'est PAS enregistrée dans ``vllm.envs`` (pas de câblage
    moteur en INC-B) : le ``getattr(envs, ...)`` seul la lirait comme
    TOUJOURS False — la gate existerait mais ne s'allumerait jamais
    (piège « déclaré mais jamais consommé »).  Deux canaux, dans cet
    ordre : ``os.environ`` (canal opérateur, prépondérant) puis l'attribut
    ``envs`` (canal de test / futur enregistrement INC-D).  Même pattern
    que ``dense_mfma_enabled()`` / ``gdn_fusion_enabled()``.
    """
    raw = os.environ.get("VLLM_MOE_MEGAKERNEL_ATTN")
    if raw is not None:
        return raw.strip().lower() in ("1", "true")
    return bool(getattr(envs, "VLLM_MOE_MEGAKERNEL_ATTN", False))


def _validate_inputs(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    seq_idx: torch.Tensor,
    out: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    gate_out: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section: list[int] | tuple[int, int, int] | None,
    num_valid: int,
) -> bool:
    """Asserts nommés (fail loud) — retourne has_mrope.  Aucun silent path."""
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise AssertionError(
            f"rotary_dim doit être pair et dans (0, {head_dim}] : {rotary_dim}"
        )
    if num_q_heads % num_kv_heads != 0:
        raise AssertionError(
            f"num_q_heads={num_q_heads} doit être un multiple de "
            f"num_kv_heads={num_kv_heads} (mapping GQA)"
        )
    if q_gate.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q_gate.dtype:
        raise AssertionError(
            f"q_gate/k doivent être fp16 ou bf16 identiques : "
            f"{q_gate.dtype} et {k.dtype}"
        )
    if q_gate.dim() != 2 or q_gate.shape[1] != num_q_heads * 2 * head_dim:
        raise AssertionError(
            f"q_gate doit être [M, {num_q_heads * 2 * head_dim}] (layout "
            f"[q|gate] par tête) : {tuple(q_gate.shape)}"
        )
    M = q_gate.shape[0]
    if k.shape != (M, num_kv_heads * head_dim):
        raise AssertionError(
            f"k doit être [{M}, {num_kv_heads * head_dim}] : {tuple(k.shape)}"
        )
    for name, w in (("q_weight", q_weight), ("k_weight", k_weight)):
        if w.shape != (head_dim,) or w.stride(0) != 1:
            raise AssertionError(f"{name} doit être [{head_dim}] contigu : {w.shape}")
    if cos_sin_cache.dim() != 2 or cos_sin_cache.shape[1] != rotary_dim:
        raise AssertionError(
            f"cos_sin_cache doit être [max_pos, {rotary_dim}] : "
            f"{tuple(cos_sin_cache.shape)}"
        )
    if cos_sin_cache.stride(-1) != 1:
        raise AssertionError(f"cos_sin_cache doit être contigu : {cos_sin_cache.stride()}")
    for name, t in (("q_gate", q_gate), ("k", k)):
        if t.stride(-1) != 1:
            raise AssertionError(f"{name} doit être contigu en dernière dim")

    has_mrope = positions.ndim == 2
    if positions.ndim not in (1, 2):
        raise AssertionError(f"positions doit être 1D ou 2D : {tuple(positions.shape)}")
    if positions.shape[-1] != M:
        raise AssertionError(
            f"positions doit couvrir {M} tokens : {tuple(positions.shape)}"
        )
    if positions.dtype not in (torch.int32, torch.int64):
        raise AssertionError(f"positions doit être int32/int64 : {positions.dtype}")
    if has_mrope:
        if positions.shape[0] != 3:
            raise AssertionError(
                f"mrope positions doit être [3, {M}] : {tuple(positions.shape)}"
            )
        if mrope_section is None or len(mrope_section) != 3:
            raise AssertionError("mrope_section doit porter les 3 sections T/H/W")
        if sum(mrope_section) != rotary_dim // 2:
            raise AssertionError(
                f"mrope_section doit sommer à rotary_dim//2 = {rotary_dim // 2} : "
                f"{mrope_section}"
            )
    elif mrope_section is not None:
        raise AssertionError("mrope_section exige des positions 2D (3, M)")

    if key_cache.dim() != 4 or key_cache.dtype != torch.int8:
        raise AssertionError(
            f"key_cache doit être int8 [nb, bs, nkv, D] : {key_cache.dtype} "
            f"{tuple(key_cache.shape)}"
        )
    num_blocks, block_size, cache_kv_heads, cache_dim = key_cache.shape
    if (cache_kv_heads, cache_dim) != (num_kv_heads, head_dim):
        raise AssertionError(
            f"key_cache têtes/dim doivent être ({num_kv_heads}, {head_dim}) : "
            f"({cache_kv_heads}, {cache_dim})"
        )
    if value_cache.shape != key_cache.shape or value_cache.dtype != torch.int8:
        raise AssertionError(
            f"value_cache doit être int8 {tuple(key_cache.shape)} : "
            f"{value_cache.dtype} {tuple(value_cache.shape)}"
        )
    for name, sc in (("k_scale_cache", k_scale_cache), ("v_scale_cache", v_scale_cache)):
        if sc.dtype != torch.float32 or sc.shape != (num_blocks, block_size, num_kv_heads):
            raise AssertionError(
                f"{name} doit être fp32 [nb, bs, nkv] = "
                f"{(num_blocks, block_size, num_kv_heads)} : "
                f"{sc.dtype} {tuple(sc.shape)}"
            )
    if block_table.dtype != torch.int32 or block_table.dim() != 2:
        raise AssertionError(
            f"block_table doit être int32 [num_seqs, max_blocks] : "
            f"{block_table.dtype} {tuple(block_table.shape)}"
        )
    num_seqs, max_blocks = block_table.shape
    if seqused_k.dtype != torch.int32 or seqused_k.shape != (num_seqs,):
        raise AssertionError(
            f"seqused_k doit être int32 [{num_seqs}] : "
            f"{seqused_k.dtype} {tuple(seqused_k.shape)}"
        )
    if seq_idx.dtype != torch.int32 or seq_idx.shape != (M,) or seq_idx.stride(0) != 1:
        raise AssertionError(
            f"seq_idx doit être int32 [{M}] contigu : "
            f"{seq_idx.dtype} {tuple(seq_idx.shape)}"
        )
    if not 0 <= num_valid <= M:
        raise AssertionError(f"num_valid={num_valid} hors [0, {M}]")

    exp_q = (M, num_q_heads * head_dim)
    exp_k = (M, num_kv_heads * head_dim)
    for name, t, exp in (
        ("out", out, exp_q),
        ("q_out", q_out, exp_q),
        ("gate_out", gate_out, exp_q),
        ("k_out", k_out, exp_k),
    ):
        if t.shape != exp or t.dtype != q_gate.dtype:
            raise AssertionError(
                f"{name} doit être {q_gate.dtype} {exp} : {t.dtype} {tuple(t.shape)}"
            )
        if t.stride(-1) != 1:
            raise AssertionError(f"{name} doit être contigu en dernière dim")
    for name, t in (
        ("q_gate", q_gate),
        ("k", k),
        ("key_cache", key_cache),
        ("block_table", block_table),
        ("seqused_k", seqused_k),
        ("seq_idx", seq_idx),
        ("out", out),
    ):
        if t.device != q_gate.device:
            raise AssertionError(f"{name} sur {t.device} != q_gate sur {q_gate.device}")

    # Limites de lecture : pas d'OOB silencieux sur les tables de séquence.
    if num_valid > 0:
        rows = seq_idx[:num_valid]
        rows = rows[rows > 0]
        if rows.numel() > 0:
            lens = seqused_k[rows.long()]
            if int(lens.min()) < 1:
                raise AssertionError(
                    f"seqused_k doit être >= 1 pour toute ligne référencée : "
                    f"min={int(lens.min())}"
                )
            if int(lens.max()) > max_blocks * block_size:
                raise AssertionError(
                    f"seqused_k max={int(lens.max())} > max_blocks*block_size="
                    f"{max_blocks * block_size} : block_table trop petit"
                )
    if M > 0 and int(positions.max()) >= cos_sin_cache.shape[0]:
        raise AssertionError(
            f"positions max={int(positions.max())} hors cos_sin_cache "
            f"[{cos_sin_cache.shape[0]}, ...]"
        )
    return has_mrope


def qwen3_attn_core_fusion(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    seq_idx: torch.Tensor,
    out: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    gate_out: torch.Tensor,
    *,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    softmax_scale: float | None = None,
    norm_beta: float = 0.0,
    mrope_section: list[int] | tuple[int, int, int] | None = None,
    num_valid: int | None = None,
    # hooks de mutation (tests uniquement)
    _mut_kv_head_map: bool = False,
    _mut_no_mrope: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attention core decode FUSIONNÉE — un lancement (INC-B).

    * ``q_gate`` [M, num_q_heads*2*head_dim] bf16 : par tête ``[q|gate]``
      (sortie du QKV proj) ; ``k`` [M, num_kv_heads*head_dim] bf16 BRUT ;
    * cache KV int8 per-token-head paged : ``key_cache``/``value_cache``
      [num_blocks, block_size, num_kv_heads, head_dim] (LECTURE SEULE —
      l'écriture k/v est hors scope v0), ``k_scale_cache``/
      ``v_scale_cache`` [num_blocks, block_size, num_kv_heads] fp32,
      ``block_table`` [num_seqs, max_blocks] int32, ``seqused_k``
      [num_seqs] int32 (longueur K par séquence, >= 1) ;
    * ``seq_idx`` [M] int32 : state_idx DIRECT dans block_table/seqused_k ;
      ``<= 0`` = ligne nulle (sorties ZÉRO) ;
    * ``positions`` [M] ou [3, M] : RoPE 1D ou mrope T/H/W ;
    * sorties (buffers fournis, dtype = q_gate) : ``out`` gated
      [M, num_q_heads*head_dim] — **contrat o_proj** — ; ``q_out``/``k_out``
      post-norm+rope ; ``gate_out`` BRUT pré-sigmoid.

    ⚠ ``k_out`` est la charge utile de l'écriture cache À VENIR (INC-D) :
    le cache test est pré-rempli y compris la position courante.

    Gate ``VLLM_MOE_MEGAKERNEL_ATTN`` OFF → repli verbatim sur la chaîne
    livrée (``fused_qk_rmsnorm_rope_gate`` + ``unified_attention`` +
    ``attn_output * sigmoid(gate)``).
    """
    M = q_gate.shape[0]
    if num_valid is None:
        num_valid = M
    has_mrope = _validate_inputs(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        key_cache,
        value_cache,
        k_scale_cache,
        v_scale_cache,
        block_table,
        seqused_k,
        seq_idx,
        out,
        q_out,
        k_out,
        gate_out,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        mrope_section=mrope_section,
        num_valid=num_valid,
    )
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    if not attn_core_fusion_enabled():
        _log_once(
            "attn-core-fallback",
            "[attn-core] gate VLLM_MOE_MEGAKERNEL_ATTN OFF — repli sur la "
            "chaîne livrée (fused_qk_rmsnorm_rope_gate + unified_attention "
            "+ sigmoid gate)",
        )
        return qwen3_attn_core_fallback(
            q_gate,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            key_cache,
            value_cache,
            k_scale_cache,
            v_scale_cache,
            block_table,
            seqused_k,
            seq_idx,
            out,
            q_out,
            k_out,
            gate_out,
            eps=eps,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            softmax_scale=softmax_scale,
            norm_beta=norm_beta,
            mrope_section=mrope_section if has_mrope else None,
            num_valid=num_valid,
        )

    _log_once(
        f"attn-core-{M}x{num_q_heads}x{head_dim}",
        "[attn-core] attention core FUSIONNÉE ACTIVE "
        "(VLLM_MOE_MEGAKERNEL_ATTN=1) : M=%d H=%d HV=%d D=%d rotary=%d "
        "tile=%d nw=%d — mrope=%s",
        M,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        ATTN_KV_TILE,
        ATTN_NUM_WARPS,
        has_mrope,
    )

    half_rotary = rotary_dim // 2
    head_block = triton.next_power_of_2(head_dim)
    rot_half_block = triton.next_power_of_2(half_rotary)
    if has_mrope:
        pos_stride_m, pos_stride_t = positions.stride()
        mrope_h = mrope_section[1]
        mrope_w = mrope_section[2]
    else:
        pos_stride_m, pos_stride_t = 0, positions.stride(0)
        mrope_h, mrope_w = 0, 0

    grid = (int(num_valid), num_q_heads)
    qwen3_attn_core_fusion_kernel[grid](
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        key_cache,
        value_cache,
        k_scale_cache,
        v_scale_cache,
        block_table,
        seqused_k,
        seq_idx,
        out,
        q_out,
        k_out,
        gate_out,
        softmax_scale,
        int(num_valid),
        q_gate.stride(0),
        k.stride(0),
        out.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        gate_out.stride(0),
        cos_sin_cache.stride(0),
        pos_stride_m,
        pos_stride_t,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        value_cache.stride(3),
        k_scale_cache.stride(0),
        k_scale_cache.stride(1),
        k_scale_cache.stride(2),
        v_scale_cache.stride(0),
        v_scale_cache.stride(1),
        v_scale_cache.stride(2),
        block_table.stride(0),
        block_table.stride(1),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        half_rotary=half_rotary,
        eps=eps,
        norm_beta=norm_beta,
        BLOCK_SIZE=key_cache.shape[1],
        TILE=ATTN_KV_TILE,
        INPUT_DTYPE=tl.bfloat16 if q_gate.dtype == torch.bfloat16 else tl.float16,
        HEAD_BLOCK=head_block,
        ROT_HALF_BLOCK=rot_half_block,
        HAS_MROPE=has_mrope,
        MROPE_SECTION_H=mrope_h,
        MROPE_SECTION_W=mrope_w,
        MUT_KV_HEAD_MAP=bool(_mut_kv_head_map),
        MUT_NO_MROPE=bool(_mut_no_mrope),
        num_warps=ATTN_NUM_WARPS,
        num_stages=ATTN_NUM_STAGES,
    )
    return out, q_out, k_out, gate_out


def qwen3_attn_core_fallback(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    seq_idx: torch.Tensor,
    out: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    gate_out: torch.Tensor,
    *,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    softmax_scale: float | None = None,
    norm_beta: float = 0.0,
    mrope_section: list[int] | tuple[int, int, int] | None = None,
    num_valid: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repli = chaîne livrée VERBATIM (gate OFF) — aucune réécriture.

    ``fused_qk_rmsnorm_rope_gate`` puis ``unified_attention`` (cache
    int8_per_token_head, 1 requête/entrée de batch) puis
    ``attn_output * sigmoid(gate)``.  Deux artefacts de contrat, pas du
    calcul : (1) les sorties du livré sont copiées dans les buffers
    fournis (le livré alloue les siens) ; (2) le zéro des lignes nulles
    (``seq_idx <= 0``) est appliqué ici — le livré n'a pas la sémantique
    state_idx ; les lignes nulles ne participent à aucun calcul.
    """
    from vllm.model_executor.layers.fused_qk_norm_rope import (
        fused_qk_rmsnorm_rope_gate,
    )
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    M = q_gate.shape[0]
    if num_valid is None:
        num_valid = M
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    if M == 0:
        return out, q_out, k_out, gate_out

    q_all, k_all, gate_all = fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        eps,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        mrope_section=mrope_section,
        norm_beta=norm_beta,
    )

    # Contrat state_idx : sorties ZÉRO sur les lignes nulles.
    out[:num_valid] = 0
    q_out[:num_valid] = 0
    k_out[:num_valid] = 0
    gate_out[:num_valid] = 0

    idx = seq_idx[:num_valid]
    valid_rows = torch.nonzero(idx > 0, as_tuple=False).flatten()
    if valid_rows.numel() == 0:
        return out, q_out, k_out, gate_out

    q_out[valid_rows] = q_all[valid_rows]
    k_out[valid_rows] = k_all[valid_rows]
    gate_out[valid_rows] = gate_all[valid_rows]

    # une requête = une entrée de batch (decode), tables rassemblées par
    # token — bookkeeping d'adressage, pas du calcul.
    rows = idx[valid_rows].long()
    n = valid_rows.numel()
    q_v = q_all[valid_rows].view(n, num_q_heads, head_dim)
    attn_v = torch.zeros(
        (n, num_q_heads, head_dim), dtype=q_all.dtype, device=q_gate.device
    )
    unified_attention(
        q=q_v,
        k=key_cache,
        v=value_cache,
        out=attn_v,
        cu_seqlens_q=torch.arange(n + 1, device=q_gate.device, dtype=torch.int32),
        max_seqlen_q=1,
        seqused_k=seqused_k[rows],
        max_seqlen_k=int(seqused_k[rows].max()),
        softmax_scale=softmax_scale,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table[rows],
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
        k_scale_cache=k_scale_cache,
        v_scale_cache=v_scale_cache,
    )
    gated = attn_v * torch.sigmoid(
        gate_all[valid_rows].view(n, num_q_heads, head_dim)
    )
    out[valid_rows] = gated.view(n, num_q_heads * head_dim)
    return out, q_out, k_out, gate_out
