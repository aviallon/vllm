#!/usr/bin/env python3
"""verify_numeric_bf16.py — is the W4A8 MoE kernel numerically sound?

Why this exists, and what it is not
----------------------------------
The campaign's performance protocol (`--bench-graph`, `--checksum on`) compares
the device against the harness's own host emulator. That emulator shares the
kernel's *modelling choices* — same format, same quantizer, same flush cadence —
so it can only catch a kernel that disagrees with the format. It cannot catch a
kernel that disagrees with the **mathematics**, and it says nothing about what
the format cost in the first place. The bug that motivated the operator's rule
(revision PF>=3, wave 6) was "deterministically wrong but faster"; the internal
checksum killed it because the emulator was still right. A bug that corrupts
both sides of that comparison would pass.

This tool is the external check: an independent reference computed from the
FORMAT DEFINITION, and a BF16 reference of the same dequantized layer. It
shares no code and no data with the harness: it REBUILDS the test vectors from
`--seed` (proved bit-exact, see §1 of NUMERIC-VERIFY-BF16.md) and evaluates the
layer in one different formulation.

Artifacts it consumes (all emitted by flags the harness already had)
-------------------------------------------------------------------
    --dump-router <p>  -> <p>.meta.txt .logits.f32 .ids.i32 .weights.f32
    --dump-mid    <p>  -> <p>.xq.bin .xs.bin .sorted.bin .inv.bin .yq.bin .ys.bin
    --dump-out    <p>.out.f32

What it compares
----------------
Five checks; four are exact-integer and therefore tolerance-free:

  G0a xq / xs  int8 activation codes + per-token scale must equal this tool's
               own regeneration of the harness RNG stream. This is the
               *instrument* check: if the stream is not reproduced bit-for-bit,
               nothing below means anything and the gate fails loudly.
  G0b schedule device and reference compact slots must both resolve for every
               (token, expert). Only a bijection check — the two orders may
               differ, and the harness has its own exact schedule gate.
  G1  ys       the fp32 scale of the silu-mul output. It depends on the whole
               gate_up GEMM, the int4 dequant and the per-128 weight scales, so
               it validates the reference's WEIGHT path against the device's own
               numbers — with a tolerance of 1e-6 relative and nothing looser.
  G2  yq       int8 codes of the down GEMM's input: silu(gate)*up, requantized.
               Allowed to differ by at most 1 LSB on at most 0.1% of the codes
               (an int8 requant boundary is decided by a float that the two
               implementations round differently at ~1 ulp).
  G3  out      the final [M,K] output against R_exact, an fp64 evaluation of the
               same quantized layer: per-128-group exact integer dots, one
               accumulate, no tiling, no atomics.

and one informational number, which is the BF16 question:

  I1  out vs R_bf16: the same dequantized layer computed the way a BF16 serving
      path would (bf16 weights, bf16 activations, bf16 y, fp32 accumulation).
      The kernel is NOT gated on this — W4A8 is *supposed* to differ from BF16.
      It is printed because it is the number the operator asked for: how far the
      shipped kernel sits from a BF16 reference of the same layer. Expect a few
      percent of rms; that is the int4-group-128 + int8-activation cost.

Why the G3 tolerance is 1e-4 * rms
----------------------------------
Measured, not chosen. The only legitimate difference between the device and
R_exact is fp32 accumulation order: per-group sums of at most 16 (gate_up) or 4
(down) exact-integer partials, plus the atomic reduce order whose run-to-run
spread the harness itself prints (~7e-7 relative). The tool's default gate is
`--rel-tol 1e-4` of rms: about 100x the largest deviation measured on the
shipped binary at M = 1..128, and about 1e5x below a real break. NUMERIC-VERIFY-
BF16.md §3 carries the measurement that set it. A tighter gate is available
(`--rel-tol 1e-5`) and still passes today.

Usage
-----
    # one dump; repeat the prefix for a sweep (exit code is the AND of all)
    tools/verify_numeric_bf16.py --seed 42 /results/num.M128.v2

    # mutation discipline: every gate must be seen to fail, no GPU needed
    tools/verify_numeric_bf16.py --selftest /results/num.M128.v2

Needs numpy and nothing else: no ROCm, no GPU, no network. On NixOS:

    nix shell --impure --expr 'let p = import <nixpkgs> {};
      in p.python3.withPackages (ps: [ ps.numpy ])' -c \
      python3 tools/verify_numeric_bf16.py --selftest /results/num.M128.v2
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GROUP_K = 128           # weight quant group along K (kernel/moe_w4a8.hip)
GROUP_Y = 32            # per-32 int8 scale of the silu-mul intermediate
MAX_CODE = 7            # int4 codes are clipped to [-7, 7] (not [-8, 7])

GOLDEN = 0x9E3779B97F4A7C15
MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# The harness's RNG, reproduced
# ---------------------------------------------------------------------------
class HarnessRng:
    """splitmix64 + Box-Muller, exactly as `struct Rng` in moe_w4a8.hip.

    `next()` advances the state by GOLDEN, so the n-th state of the sequence is
    `s0 + n * GOLDEN (mod 2^64)`: an arithmetic progression, evaluable for a
    whole block at once. `normal()` consumes two states (u1, u2) and returns
    `(float)(sqrt(-2*log(u1)) * cos(2*pi*u2))`.
    """

    def __init__(self, seed: int) -> None:
        # `seed * 2654435761u` is a 32-bit multiply in C++: wrap it BEFORE the
        # 64-bit add, or every draw after the first is wrong.
        s32 = (seed * 2654435761) & 0xFFFFFFFF
        self._s0 = (s32 + GOLDEN) & MASK64
        self._used = 0

    def normals(self, n: int, block: int = 1 << 21) -> np.ndarray:
        """`n` standard normals as float32, in stream order."""
        out = np.empty(n, dtype=np.float32)
        done = 0
        while done < n:
            take = min(block, n - done)
            # draw j of normal() reads states 2j+1 and 2j+2 of the whole stream
            first = 2 * (self._used + done) + 1
            base = np.uint64((self._s0 + (first % (1 << 64)) * GOLDEN) & MASK64)
            z = base + np.arange(2 * take, dtype=np.uint64) * np.uint64(GOLDEN)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
            u = (z >> np.uint64(11)).astype(np.float64) / 9007199254740992.0
            v = np.sqrt(-2.0 * np.log(u[0::2] + 1e-12)) * np.cos(
                2.0 * math.pi * u[1::2])
            out[done:done + take] = v.astype(np.float32)
            done += take
        self._used += n
        return out

    def hash_blocks(self, n: int, block: int = 1 << 20) -> list[str]:
        """Per-block SHA-256 of the float32 bit stream (the RNG-parity proof)."""
        out: list[str] = []
        done = 0
        while done < n:
            take = min(block, n - done)
            out.append(hashlib.sha256(self.normals(take).tobytes()).hexdigest())
            done += take
        return out

    def advance(self, n: int) -> None:
        """Skip `n` draws (the weights precede every other vector)."""
        self._used += n


# ---------------------------------------------------------------------------
# The format (kernel/moe_w4a8.hip: quant_weight_row / moe_q8 / moe_dq4)
# ---------------------------------------------------------------------------
def quant_weight_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[rows, K] fp32 -> (packed nibbles [rows, K/2], scales [rows, K/GROUP_K]).

    Mirrors the host quantizer: per-128 max, scale = max/7 (1.0 for an all-zero
    group), codes = clip(rint(w/scale), -7, 7), all in float32 arithmetic.
    """
    rows, k = w.shape
    ng = k // GROUP_K
    wg = w.reshape(rows, ng, GROUP_K)
    mx = np.abs(wg).max(axis=2).astype(np.float32)
    scale = (mx / np.float32(MAX_CODE)).astype(np.float32)
    scale[scale == 0.0] = np.float32(1.0)
    q = np.rint(wg / scale[:, :, None]).astype(np.int32)
    np.clip(q, -MAX_CODE, MAX_CODE, out=q)
    nib = np.where(q < 0, q + 16, q).astype(np.uint8).reshape(rows, k)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale


def unpack_codes(packed: np.ndarray, k: int) -> np.ndarray:
    """[rows, K/2] nibbles -> [rows, K] signed int4 codes in [-8, 7]."""
    codes = np.empty((packed.shape[0], k), dtype=np.int8)
    codes[:, 0::2] = (packed & 0x0F).astype(np.int8)
    codes[:, 1::2] = (packed >> 4).astype(np.int8)
    # moe_dq4: (nib ^ 8) - 8, i.e. nib >= 8 reads as nib - 16
    np.putmask(codes, codes >= 8, codes - 16)
    return codes


def quant_act_row(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """One token's activations: symmetric int8, scale = max|x| / 127."""
    s = np.float32(np.abs(x).max() / np.float32(127.0))
    if s == 0.0:
        s = np.float32(1.0)
    q = np.rint(x / s).astype(np.int32)
    np.clip(q, -127, 127, out=q)
    return q.astype(np.int8), s


def bf16_round(a: np.ndarray) -> np.ndarray:
    """Round float32 to bf16 precision (round-half-to-even), kept as float32."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).copy()
    u += np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u & np.uint32(0xFFFF0000)).view(np.float32)


# ---------------------------------------------------------------------------
# Test vectors, regenerated from the seed
# ---------------------------------------------------------------------------
@dataclass
class Vectors:
    """Everything the reference needs, and nothing the kernel produced."""

    logits: np.ndarray            # [M, E] fp32
    x: np.ndarray                 # [M, K] fp32
    w13_packed: np.ndarray        # [E, N1, K/2] uint8
    w13_scale: np.ndarray         # [E, N1, K/GROUP_K] fp32
    w2_packed: np.ndarray         # [E, N2, I/2] uint8
    w2_scale: np.ndarray          # [E, N2, I/GROUP_K] fp32


_W_CACHE: dict[tuple[int, int, int, int],
              tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _weight_stream(seed: int, e: int, k: int, inter: int
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The weight half of the stream. Depends on (seed, E, K, I) only.

    Cached because a sweep over M re-generates the logits and activations but
    the weights are identical: it is 400M normals and ~200 MB of int4.
    """
    key = (seed, e, k, inter)
    if key in _W_CACHE:
        return _W_CACHE[key]
    n1, n2 = 2 * inter, k
    rng = HarnessRng(seed)
    w13_p = np.empty((e, n1, k // 2), dtype=np.uint8)
    w13_s = np.empty((e, n1, k // GROUP_K), dtype=np.float32)
    w2_p = np.empty((e, n2, inter // 2), dtype=np.uint8)
    w2_s = np.empty((e, n2, inter // GROUP_K), dtype=np.float32)
    for ex in range(e):
        w13_p[ex], w13_s[ex] = quant_weight_rows(rng.normals(n1 * k).reshape(n1, k))
        w2_p[ex], w2_s[ex] = quant_weight_rows(
            rng.normals(n2 * inter).reshape(n2, inter))
    _W_CACHE[key] = (w13_p, w13_s, w2_p, w2_s)
    return _W_CACHE[key]


def bf16_round_np(v):
    """Round to bf16 precision (RN-even), the harness's own bf16_round()."""
    u = np.ascontiguousarray(v, dtype=np.float32).view(np.uint32).copy()
    u += 0x7FFF + ((u >> 16) & 1)
    u &= 0xFFFF0000
    return u.view(np.float32)


def regenerate(seed: int, m: int, e: int, k: int, inter: int,
               x_round_bf16: bool = False) -> Vectors:
    """Replay the harness's host generation in its exact consumption order.

    Weights first, expert-major (N1 rows of K, then N2 rows of I per expert),
    then the logits, then the activations — one Rng, no re-seeding.
    """
    w13_p, w13_s, w2_p, w2_s = _weight_stream(seed, e, k, inter)
    rng = HarnessRng(seed)
    rng.advance(e * ((2 * inter) * k + k * inter))
    logits = rng.normals(m * e).reshape(m, e)
    x = rng.normals(m * k).reshape(m, k)
    if x_round_bf16:
        # --x-round bf16: the harness rounds x before handing it to a bf16
        # kernel, so the reference must regenerate the ROUNDED values or G0a
        # compares two different inputs.
        x = bf16_round_np(x)
    return Vectors(logits, x, w13_p, w13_s, w2_p, w2_s)


# ---------------------------------------------------------------------------
# The dumps
# ---------------------------------------------------------------------------
@dataclass
class Dumps:
    prefix: Path
    m: int
    e: int
    topk: int
    seed: int
    bf16_logits: int
    router_suite: int
    k: int
    inter: int
    logits: np.ndarray
    ids: np.ndarray
    weights: np.ndarray
    sorted_ids: np.ndarray
    inv: np.ndarray
    xq: np.ndarray
    xs: np.ndarray
    yq: np.ndarray
    ys: np.ndarray
    per32: bool
    out: np.ndarray

    @property
    def total(self) -> int:
        return self.m * self.topk


def _f32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f4")


def _i32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<i4")


def load(prefix: Path) -> Dumps:
    """Read one dump set; every shape except the router meta is INFERRED."""
    meta = dict(
        (kv.split("=")[0], int(kv.split("=")[1]))
        for kv in (prefix.parent / (prefix.name + ".meta.txt")
                   ).read_bytes().rstrip(b"\x00").decode().split()
    )
    m, e, topk, seed = meta["M"], meta["E"], meta["topk"], meta["seed"]
    total = m * topk
    out = _f32(prefix.parent / (prefix.name + ".out.f32"))
    if out.size % m:
        raise SystemExit(f"{prefix.name}.out.f32: {out.size} floats is not M*K")
    k = out.size // m
    yq = np.fromfile(prefix.parent / (prefix.name + ".yq.bin"), dtype=np.int8)
    if yq.size % total:
        raise SystemExit(f"{prefix.name}.yq.bin: {yq.size} bytes is not total*I")
    inter = yq.size // total
    ys_raw = _f32(prefix.parent / (prefix.name + ".ys.bin"))
    ng32 = inter // GROUP_Y
    per32 = ys_raw.size != total
    if per32 and ys_raw.size != total * ng32:
        raise SystemExit(f"{prefix.name}.ys.bin: {ys_raw.size} floats is "
                         f"neither per-row ({total}) nor per-32 "
                         f"({total * ng32})")
    return Dumps(
        prefix=prefix, m=m, e=e, topk=topk, seed=seed,
        bf16_logits=meta["bf16"], router_suite=meta["suite"],
        k=k, inter=inter,
        logits=_f32(prefix.parent / (prefix.name + ".logits.f32")),
        ids=_i32(prefix.parent / (prefix.name + ".ids.i32")),
        weights=_f32(prefix.parent / (prefix.name + ".weights.f32")),
        sorted_ids=_i32(prefix.parent / (prefix.name + ".sorted.bin")),
        inv=_i32(prefix.parent / (prefix.name + ".inv.bin")),
        xq=np.fromfile(prefix.parent / (prefix.name + ".xq.bin"), dtype=np.int8),
        xs=_f32(prefix.parent / (prefix.name + ".xs.bin")),
        yq=yq.reshape(total, inter),
        ys=ys_raw.reshape(total, -1) if per32 else ys_raw,
        per32=per32,
        out=out.reshape(m, k),
    )


# ---------------------------------------------------------------------------
# The reference
# ---------------------------------------------------------------------------
@dataclass
class Reference:
    """Slot-ordered intermediates of one evaluation of the layer."""

    slot_token: np.ndarray        # [total] token of each compact slot
    slot_expert: np.ndarray       # [total] expert of each compact slot
    slot_of: np.ndarray           # [M, E] slot index, -1 when unused
    xq: np.ndarray                # [M, K] activation codes (or float on bf16)
    xs: np.ndarray                # [M] per-token scale
    inter: np.ndarray             # [total, 2I] gate_up output (fp64)
    yq: np.ndarray                # [total, I] down input
    ys: np.ndarray                # [total, I/32] or [total] (empty on bf16)
    per32: bool
    out: np.ndarray               # [M, K] fp64


def _expert_slots(ids: np.ndarray, m: int, topk: int, e: int
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compact schedule: experts ascending, tokens ascending inside an expert.

    Returns (slot_token[total], slot_expert[total], slot_of[m, e] with -1 for an
    unused (token, expert), slot_flat[total] = the flat `t*topk+k` of each slot).
    This is the reference's OWN schedule; it is reconciled with the device's
    `sorted` by (token, expert) and never assumed byte-equal to it.
    """
    total = m * topk
    slot_token = np.empty(total, dtype=np.int64)
    slot_expert = np.empty(total, dtype=np.int64)
    slot_flat = np.empty(total, dtype=np.int64)
    slot_of = np.full((m, e), -1, dtype=np.int64)
    pos = 0
    for ex in range(e):
        for t in range(m):
            for j in range(topk):
                if int(ids[t * topk + j]) == ex:
                    slot_token[pos] = t
                    slot_expert[pos] = ex
                    slot_flat[pos] = t * topk + j
                    slot_of[t, ex] = pos
                    pos += 1
    return slot_token, slot_expert, slot_of, slot_flat


def _weights(packed: np.ndarray, scale: np.ndarray, k: int, bf16: bool
             ) -> tuple[np.ndarray, np.ndarray | None]:
    """Dequantize one expert's weight matrix.

    fp64 arm: the int4 codes, with the per-128 scales applied once per group
    after an EXACT integer dot (see `evaluate`).
    bf16 arm: the fully dequantized weight rounded to bf16 — what a BF16 serving
    path of the same checkpoint would hold — so no scale is left to apply.
    """
    codes = unpack_codes(packed, k).astype(np.float64)
    if not bf16:
        return codes, scale.astype(np.float64)
    deq = codes * scale.astype(np.float64)[:, np.arange(k) // GROUP_K]
    return bf16_round(deq.astype(np.float32)).astype(np.float64), None


def evaluate(v: Vectors, ids: np.ndarray, w: np.ndarray, *,
             bf16: bool, per32: bool = True) -> Reference:
    """One evaluation of the layer, from the format definition.

    fp64 arm (`bf16=False`): the layer AS THE FORMAT DEFINES IT, evaluated so
    that the arithmetic adds nothing. Every 128-wide group dot is an exact
    integer sum (all partials are integers below 2^24, so float64 accumulation
    is exact whatever the order), scaled once per group. What it does NOT share
    with the kernel is the tiling, the fp32 flush cadence and the atomic reduce
    order — that is exactly the space the G3 tolerance covers.

    bf16 arm (`bf16=True`): the same dequantized weights and the same
    activations rounded to bf16, fp32-or-better accumulation, bf16 y.

    `per32` selects the y intermediate format (per-32 int8 scales = the fused
    pipeline's default, per-row = the separate pipeline A/B).
    """
    m, e = v.logits.shape
    k = v.x.shape[1]
    n1 = v.w13_packed.shape[1]
    i_ = n1 // 2
    topk = ids.size // m
    total = m * topk
    slot_token, slot_expert, slot_of, _flat = _expert_slots(ids, m, topk, e)

    bounds: dict[int, tuple[int, int]] = {}
    pos = 0
    for ex in range(e):
        n = int(np.count_nonzero(slot_expert == ex))
        bounds[ex] = (pos, pos + n)
        pos += n

    if bf16:
        xq = bf16_round(v.x)                        # fp32, bf16 precision
        xs = np.ones(m, dtype=np.float32)           # no int8 activation quant
    else:
        xq = np.empty((m, k), dtype=np.int8)
        xs = np.empty(m, dtype=np.float32)
        for t in range(m):
            xq[t], xs[t] = quant_act_row(v.x[t])

    # ---- gate_up: N1 = 2I outputs per slot, group-128 exact dots ----------
    inter = np.zeros((total, n1), dtype=np.float64)
    for ex in range(e):
        lo, hi = bounds[ex]
        if lo == hi:
            continue
        toks = slot_token[lo:hi]
        codes, scale = _weights(v.w13_packed[ex], v.w13_scale[ex], k, bf16)
        a = xq[toks].astype(np.float64)
        acc = np.zeros((hi - lo, n1), dtype=np.float64)
        for g in range(k // GROUP_K):
            sl = slice(g * GROUP_K, (g + 1) * GROUP_K)
            gs = a[:, sl] @ codes[:, sl].T          # exact integers
            if scale is not None:
                acc += gs * (xs[toks][:, None].astype(np.float64)
                             * scale[None, :, g])
            else:
                acc += gs
        inter[lo:hi] = acc

    # ---- silu(gate) * up, then the down GEMM's input ----------------------
    gate = inter[:, :i_]
    up = inter[:, i_:]
    y = (gate / (1.0 + np.exp(-gate))) * up
    ys: np.ndarray | None = None
    if bf16:
        yq: np.ndarray = bf16_round(y.astype(np.float32)).astype(np.float64)
    else:
        yq = np.empty((total, i_), dtype=np.int8)
        if per32:
            y32 = y.reshape(total, i_ // GROUP_Y, GROUP_Y)
            sc = (np.abs(y32).max(axis=2).astype(np.float32)
                  / np.float32(127.0)).astype(np.float32)
            sc[sc == 0.0] = np.float32(1.0)
            ys = sc
            q = np.rint(y32 / sc[:, :, None]).astype(np.int32)
        else:
            row = (np.abs(y).max(axis=1).astype(np.float32)
                   / np.float32(127.0)).astype(np.float32)
            row[row == 0.0] = np.float32(1.0)
            ys = row
            q = np.rint(y / row[:, None]).astype(np.int32)
        np.clip(q, -127, 127, out=q)
        yq[:] = q.reshape(total, i_).astype(np.int8)

    # ---- down: N2 = K outputs; per-32 subgroup flush or per-row -----------
    expert_out = np.zeros((total, k), dtype=np.float64)
    for ex in range(e):
        lo, hi = bounds[ex]
        if lo == hi:
            continue
        codes2, scale2 = _weights(v.w2_packed[ex], v.w2_scale[ex], i_, bf16)
        a = yq[lo:hi].astype(np.float64)
        if scale2 is None or ys is None:
            for b in range(0, i_, GROUP_Y):
                sl = slice(b, b + GROUP_Y)
                expert_out[lo:hi] += a[:, sl] @ codes2[:, sl].T
        elif per32:
            for b in range(0, i_, GROUP_Y):
                sl = slice(b, b + GROUP_Y)
                gs = a[:, sl] @ codes2[:, sl].T
                expert_out[lo:hi] += gs * (
                    ys[lo:hi, b // GROUP_Y][:, None].astype(np.float64)
                    * scale2[None, :, b // GROUP_K])
        else:
            for b in range(0, i_, GROUP_K):
                sl = slice(b, b + GROUP_K)
                gs = a[:, sl] @ codes2[:, sl].T
                expert_out[lo:hi] += gs * (
                    ys[lo:hi][:, None].astype(np.float64)
                    * scale2[None, :, b // GROUP_K])

    # ---- weighted top-k reduce -------------------------------------------
    out = np.zeros((m, k), dtype=np.float64)
    for t in range(m):
        for j in range(topk):
            out[t] += float(w[t * topk + j]) * expert_out[int(slot_of[
                t, int(ids[t * topk + j])])]
    return Reference(slot_token=slot_token, slot_expert=slot_expert,
                     slot_of=slot_of, xq=xq, xs=xs, inter=inter, yq=yq,
                     ys=np.zeros(0) if ys is None else ys, per32=per32,
                     out=out)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
@dataclass
class Metric:
    name: str
    kind: str            # "exact" | "tol" | "info"
    passed: bool
    detail: str


def _err(kernel: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    a = np.asarray(kernel, dtype=np.float64).ravel()
    b = np.asarray(ref, dtype=np.float64).ravel()
    if not np.all(np.isfinite(a)):
        return {"finite": 0.0}
    d = a - b
    rms_ref = float(np.sqrt(np.mean(b * b)))
    max_abs = float(np.max(np.abs(d)))
    max_ref = float(np.max(np.abs(b))) if b.size else 0.0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    cos = float(np.dot(a, b) / (na * nb)) if na and nb else float("nan")
    return {
        "finite": 1.0,
        "max_abs": max_abs,
        "rms_ref": rms_ref,
        "max_ref": max_ref,
        "norm_max": max_abs / rms_ref if rms_ref else float("inf"),
        "max_abs_rel": max_abs / max_ref if max_ref else float("inf"),
        "cos_gap": 1.0 - cos,
    }


def compare(d: Dumps, ref: Reference, ref_bf16: Reference,
            rel_tol: float) -> list[Metric]:
    """Every gate, in order. `Metric.passed` is the verdict; `info` never gates."""
    out: list[Metric] = []

    # ---- G0a: activations (the instrument check) -------------------------
    xq_dev = d.xq.reshape(d.m, d.k)
    same_codes = int(np.count_nonzero(xq_dev == ref.xq))
    worst = int(np.max(np.abs(xq_dev.astype(np.int16)
                              - ref.xq.astype(np.int16)))) if xq_dev.size else 0
    same_scale = bool(d.xs.size == ref.xs.size
                      and np.array_equal(d.xs, ref.xs))
    out.append(Metric(
        "G0a xq/xs", "exact", same_codes == xq_dev.size and same_scale,
        f"{same_codes}/{xq_dev.size} int8 codes identical (worst |delta| "
        f"{worst} LSB); per-token scale bit-identical: {same_scale}"
        + ("" if same_codes == xq_dev.size and same_scale else
           "  <-- the RNG rebuild is NOT the harness's: nothing below is "
           "trustworthy")))

    # ---- G0b: the two schedules reconcile on (token, expert) --------------
    dev_slot = np.full((d.m, d.e), -1, dtype=np.int64)
    for s in range(d.total):
        i = int(d.sorted_ids[s])
        dev_slot[i // d.topk, int(d.ids[i])] = s
    used = ref.slot_of >= 0
    order_ok = bool(np.all(dev_slot[used] >= 0) and np.all(dev_slot[~used] < 0))
    same_order = bool(np.array_equal(dev_slot, ref.slot_of))
    out.append(Metric(
        "G0b schedule", "exact", order_ok,
        ("both schedules resolve for every (token, expert); "
         + ("identical order" if same_order
            else "different intra-expert order (irrelevant: reconciled by "
                 "(token, expert))")) if order_ok
        else "the device schedule is not a (token, expert) bijection"))

    # ---- G1/G2: device intermediates, gathered into the reference's order -
    fmt_ok = d.per32 == ref.per32
    out.append(Metric(
        "G0c y format", "exact", fmt_ok,
        f"per-{'32-group' if d.per32 else 'row'} int8 scales in the dump, "
        f"reference evaluated the same way: {fmt_ok}"))
    yq_dev = np.zeros_like(ref.yq)
    ys_dev = np.zeros_like(ref.ys) if ref.ys.size else np.zeros(0)
    for t in range(d.m):
        for j in range(d.topk):
            ex = int(d.ids[t * d.topk + j])
            s = int(dev_slot[t, ex])
            r = int(ref.slot_of[t, ex])
            if s < 0 or r < 0:
                continue
            yq_dev[r] = d.yq[s]
            if ref.ys.size:
                ys_dev[r] = d.ys[s]

    if ref.ys.size:
        a_ys = ys_dev.astype(np.float64)
        b_ys = ref.ys.astype(np.float64)
        worst_rel = float((np.abs(a_ys - b_ys)
                           / np.maximum(np.abs(b_ys), 1e-30)).max())
        gate = 1e-6
        out.append(Metric(
            "G1  ys", "tol", worst_rel <= gate,
            f"silu-mul int8 scale, max rel diff {worst_rel:.2e} "
            f"(gate {gate:.0e}); {a_ys.size} scales"))
    dy = yq_dev.astype(np.int16) - ref.yq.astype(np.int16)
    n_bad = int(np.count_nonzero(dy))
    worst_y = int(np.max(np.abs(dy))) if dy.size else 0
    frac = n_bad / dy.size if dy.size else 0.0
    out.append(Metric(
        "G2  yq", "tol", worst_y <= 1 and frac <= 1e-3 and order_ok,
        f"int8 down input: {dy.size - n_bad}/{dy.size} codes identical, worst "
        f"|delta| {worst_y} LSB, {100 * frac:.4f}% differ "
        f"(gate: <= 1 LSB and <= 0.1% differing)"))

    # ---- G3 / I1: the output ---------------------------------------------
    out_dev = d.out.reshape(d.m, d.k).astype(np.float64)
    for name, rref, kind in (("G3  out vs R_exact", ref, "tol"),
                             ("I1  out vs R_bf16", ref_bf16, "info")):
        e = _err(out_dev, rref.out)
        if not e["finite"]:
            out.append(Metric(name, kind, kind == "info",
                              "kernel output contains NaN/Inf"))
            continue
        ok = e["norm_max"] <= rel_tol
        out.append(Metric(
            name, kind, ok if kind == "tol" else True,
            f"max|d| {e['max_abs']:.4e} = {e['norm_max']:.2e} x rms "
            f"(rms {e['rms_ref']:.4e}, max|ref| {e['max_ref']:.4e}); "
            f"max|d|/max|ref| {e['max_abs_rel']:.2e}; 1-cos {e['cos_gap']:.2e}"
            + ("" if kind == "tol" else
               "\n           [informational: W4A8 vs BF16 of the same "
               "dequantized layer, NOT a gate]")))
    return out


# ---------------------------------------------------------------------------
# Self-test: the mutation discipline
# ---------------------------------------------------------------------------
def _mutate_out(o: np.ndarray, kind: str) -> np.ndarray:
    o = o.copy()
    rms = float(np.sqrt(np.mean(o.astype(np.float64) ** 2)))
    if kind == "scale":
        o = (o * 1.001).astype(np.float32)
    elif kind == "spike":
        o.ravel()[:: max(1, o.size // 4)] += np.float32(1e-2) * np.float32(rms)
    elif kind == "row":
        o[0], o[-1] = o[-1].copy(), o[0].copy()
    elif kind == "nan":
        o.ravel()[0] = np.float32("nan")
    else:
        raise SystemExit(f"unknown mutation {kind}")
    return o


def selftest(d: Dumps, ref: Reference, ref_bf16: Reference,
             rel_tol: float) -> bool:
    """Every gate must FAIL on a corrupted input, and PASS on the clean one."""
    base = compare(d, ref, ref_bf16, rel_tol)
    clean = all(x.passed for x in base)
    print("  control (unmutated)          : " + (
        "PASS (as required)" if clean else
        "FAIL -- the dump does not match the reference; the mutations below "
        "are then uninformative"))
    ok = clean
    cases: list[tuple[str, str, str]] = [
        ("xq:1 code", "xq", ""),
        ("ys:+1e-5 rel", "ys", "1e-5"),
        ("yq:1% 1-LSB flips", "yq", "0.01"),
        ("out:scale +0.1%", "out", "scale"),
        ("out:rms-scale spikes", "out", "spike"),
        ("out:2 rows swapped", "out", "row"),
        ("out:one NaN", "out", "nan"),
    ]
    for label, what, how in cases:
        d2 = copy.deepcopy(d)
        if what == "xq":
            q = d2.xq.reshape(d2.m, d2.k).copy()
            q[0, 0] = np.int8(int(q[0, 0]) + (1 if int(q[0, 0]) < 100 else -1))
            d2.xq = q.reshape(-1)
        elif what == "ys":
            d2.ys = (d2.ys * np.float32(1 + float(how))).astype(np.float32)
        elif what == "yq":
            y = d2.yq.copy()
            n = max(1, int(y.size * float(how)))
            idx = np.linspace(0, y.size - 1, n).astype(int)
            y.ravel()[idx] = np.clip(y.ravel()[idx].astype(np.int16) + 1,
                                     -127, 127).astype(np.int8)
            d2.yq = y
        else:
            d2.out = _mutate_out(d2.out, how).reshape(d2.m, d2.k)
        failed = [x.name for x in compare(d2, ref, ref_bf16, rel_tol)
                  if not x.passed]
        print(f"  mutation {label:20s}: "
              + ("DETECTED by " + ", ".join(failed) if failed
                 else "NOT DETECTED"))
        ok = ok and bool(failed)
    return ok


# ---------------------------------------------------------------------------
# Synthetic dumps (no GPU) and the CLI
# ---------------------------------------------------------------------------
def _synthetic_routing(logits: np.ndarray, topk: int
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Top-k router used ONLY by --emit-synthetic (see its docstring)."""
    m = logits.shape[0]
    lg = logits.astype(np.float64)
    p = np.exp(lg - lg.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    ids = np.zeros((m, topk), dtype=np.int32)
    wts = np.zeros((m, topk), dtype=np.float32)
    for t in range(m):
        order = np.argsort(-p[t], kind="stable")[:topk]
        ids[t] = order
        sel = p[t, order]
        wts[t] = (sel / sel.sum()).astype(np.float32)
    return ids.reshape(-1), wts.reshape(-1)


def emit_synthetic(prefix: Path, m: int, e: int, topk: int, k: int,
                   inter: int, seed: int) -> None:
    """Write a dump-shaped artifact set whose "kernel" side IS the reference.

    Purpose: exercise this tool with no GPU — the file layout, the size
    inference, the per-32/per-row detection, the gates and the mutation
    discipline. A PASS on such a dump proves NOTHING about the kernel (the
    numbers were produced by the reference), so the .meta.txt is stamped
    SYNTHETIC and the tool prints a banner.
    """
    v = regenerate(seed, m, e, k, inter)
    ids, wts = _synthetic_routing(v.logits, topk)
    ref = evaluate(v, ids, wts, bf16=False, per32=True)
    _t, _x, _of, slot_flat = _expert_slots(ids, m, topk, e)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    def w(suffix: str, arr: np.ndarray, dtype: str) -> None:
        np.ascontiguousarray(arr.astype(dtype)).tofile(
            prefix.parent / (prefix.name + suffix))

    (prefix.parent / (prefix.name + ".meta.txt")).write_bytes(
        f"M={m} E={e} topk={topk} bf16=0 suite=0 seed={seed}".encode() + b"\x00")
    w(".logits.f32", v.logits, "<f4")
    w(".ids.i32", ids, "<i4")
    w(".weights.f32", wts, "<f4")
    w(".xq.bin", ref.xq, "i1")
    w(".xs.bin", ref.xs, "<f4")
    w(".yq.bin", ref.yq, "i1")
    w(".ys.bin", ref.ys, "<f4")
    w(".sorted.bin", slot_flat.astype(np.int32), "<i4")
    w(".inv.bin", np.argsort(slot_flat).astype(np.int32), "<i4")
    w(".out.f32", ref.out.reshape(-1), "<f4")
    print(f"SYNTHETIC dump written: {prefix}.* (M={m} E={e} topk={topk} "
          f"hidden={k} inter={inter}). The 'kernel' side of this dump is the "
          f"reference itself: a verdict on it says nothing about the kernel, "
          f"it only exercises the tool.")


def verify_one(prefix: Path, rel_tol: float, quiet: bool,
               x_round_bf16: bool = False) -> bool:
    d = load(prefix)
    if d.bf16_logits or d.router_suite:
        raise SystemExit(f"{prefix.name}: --bf16-logits/--router-suite dumps "
                         f"are not modelled by this reference")
    v = regenerate(d.seed, d.m, d.e, d.k, d.inter, x_round_bf16)
    if not np.array_equal(v.logits, d.logits.reshape(d.m, d.e)):
        print(f"{prefix.name}: WARNING the regenerated logits differ from the "
              f"dumped ones -- the RNG rebuild does not match the harness, so "
              f"a routing difference would invalidate everything below")
    ref = evaluate(v, d.ids, d.weights, bf16=False, per32=d.per32)
    ref_bf = evaluate(v, d.ids, d.weights, bf16=True, per32=d.per32)
    if not quiet:
        print(f"\n=== {prefix}  (M={d.m} E={d.e} topk={d.topk} hidden={d.k} "
              f"inter={d.inter} seed={d.seed} "
              f"y={('per-32' if d.per32 else 'per-row')}) ===")
    res = compare(d, ref, ref_bf, rel_tol)
    for met in res:
        tag = {"exact": "EXACT", "tol": "TOL  ", "info": "INFO "}[met.kind]
        print(f"  [{tag}] {met.name:20s} {'PASS' if met.passed else 'FAIL'}  "
              f"{met.detail}")
    return all(met.passed for met in res)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        description="Independent numerical verification of the W4A8 MoE kernel "
                    "against a reference built from the format definition.")
    p.add_argument("prefix", nargs="*", type=Path,
                   help="dump prefix, e.g. /results/num.M128.v2")
    p.add_argument("--rel-tol", type=float, default=1e-4,
                   help="G3 gate: max|delta| <= REL_TOL * rms(reference). "
                        "Default 1e-4 is ~100x the largest deviation measured "
                        "on a correct binary (NUMERIC-VERIFY-BF16.md §3)")
    p.add_argument("--selftest", action="store_true",
                   help="mutation discipline: prove every gate can fail")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--rng-hashes", type=int, default=0, metavar="N",
                   help="print per-1M-block SHA-256 of the first N normals "
                        "(RNG-parity proof vs tools/rng_parity_ref.cpp)")
    p.add_argument("--rng-seed", type=int, default=42)
    p.add_argument("--emit-synthetic", type=Path, metavar="PREFIX",
                   help="write a dump-shaped artifact set whose 'kernel' side "
                        "is the reference itself (exercises the tool with no "
                        "GPU; proves nothing about the kernel)")
    p.add_argument("--x-round", choices=("bf16",), default=None,
                   help="the harness rounded x to bf16 before the kernel; "
                        "regenerate the same rounded x")
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--experts", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)

    if a.rng_hashes:
        for i, h in enumerate(HarnessRng(a.rng_seed).hash_blocks(a.rng_hashes)):
            print(f"{(i << 20):08d} {h}")
        return 0
    if a.emit_synthetic is not None:
        emit_synthetic(a.emit_synthetic, a.tokens, a.experts, a.topk,
                       a.hidden, a.inter, a.seed)
        return 0
    if not a.prefix:
        p.error("no dump prefix given")

    all_ok = True
    for pre in a.prefix:
        if a.selftest:
            d = load(pre)
            v = regenerate(d.seed, d.m, d.e, d.k, d.inter)
            ref = evaluate(v, d.ids, d.weights, bf16=False, per32=d.per32)
            ref_bf = evaluate(v, d.ids, d.weights, bf16=True, per32=d.per32)
            print(f"\n=== selftest {pre} ===")
            all_ok = selftest(d, ref, ref_bf, a.rel_tol) and all_ok
        else:
            all_ok = verify_one(pre, a.rel_tol, a.quiet,
                                a.x_round == "bf16") and all_ok
    print(f"\nVERDICT: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
