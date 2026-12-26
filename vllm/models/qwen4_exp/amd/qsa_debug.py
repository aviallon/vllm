# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Env-gated capture of the QSA sparse-attention launch (debug only).

Enabled by ``VLLM_QSA_DEBUG_DIR``: prints the tensors' shapes, strides,
offsets and pointer alignments of one Octave sparse decode launch, dumps the
first prefill call's tensors (indices, block table, positions, query, shadow
tables and the KV blocks it reads) for an offline replay, and times the op.
Nothing here runs when the variable is unset.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import torch

DIR = os.environ.get("VLLM_QSA_DEBUG_DIR") or ""
_state: dict[str, Any] = {
    "calls": 0,
    "saved": 0,
    "timed": 0,
    "small_logged": 0,
    "step": 0,
    "seen": set(),
    "experiments": 0,
}


def enabled() -> bool:
    return bool(DIR)


def log(msg: str) -> None:
    print(f"[qsa-debug] {msg}", file=sys.stderr, flush=True)


def _tinfo(t: torch.Tensor | None) -> dict[str, Any] | None:
    if t is None:
        return None
    p = int(t.data_ptr())
    info: dict[str, Any] = {
        "shape": list(t.shape),
        "stride": list(t.stride()),
        "dtype": str(t.dtype),
        "numel": int(t.numel()),
        "storage_offset": int(t.storage_offset()),
        "ptr": p,
        "ptr_mod_4096": p % 4096,
        "ptr_mod_2m": p % (2 << 20),
        "ptr_mod_128": p % 128,
        "contig": bool(t.is_contiguous()),
    }
    try:
        st = t.untyped_storage()
        info["storage_ptr"] = int(st.data_ptr())
        info["storage_nbytes"] = int(st.nbytes())
    except Exception:
        pass
    return info


def before(
    *,
    layer_name: str,
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    indices: torch.Tensor,
    mid_o: torch.Tensor,
    positions: torch.Tensor,
    wtab: torch.Tensor,
    wtags: torch.Tensor,
    stab: torch.Tensor,
    stags: torch.Tensor,
    signs: torch.Tensor,
    out: torch.Tensor,
    splits: int,
    fmt: int,
    scale: float,
    single_q: bool,
    max_query_len: int,
) -> dict[str, Any]:
    """Capture metadata (and the first prefill call's tensors)."""
    if torch.cuda.is_current_stream_capturing():
        return None
    _state["calls"] += 1
    call = _state["calls"]
    num_q = int(query.size(0))
    meta: dict[str, Any] = {
        "call": call,
        "layer": layer_name,
        "num_q": num_q,
        "splits": int(splits),
        "fmt": int(fmt),
        "scale": float(scale),
        "single_q": bool(single_q),
        "max_query_len": int(max_query_len),
        "block_size": int(cache.size(2)),
        "num_kv_heads": int(cache.size(1)),
        "num_q_heads": int(query.size(1)),
        "head_size": int(query.size(2)),
        "indices_topk": int(indices.size(1)),
        "block_table_width": int(block_table.size(1)),
        "block_table_rows": int(block_table.size(0)),
        "wtab": _tinfo(wtab),
        "wtags": _tinfo(wtags),
        "stab": _tinfo(stab),
        "stags": _tinfo(stags),
        "query": _tinfo(query),
        "cache": _tinfo(cache),
        "block_table": _tinfo(block_table),
        "token_to_req": _tinfo(token_to_req),
        "indices": _tinfo(indices),
        "mid_o": _tinfo(mid_o),
        "positions": _tinfo(positions),
        "signs": _tinfo(signs),
        "out": _tinfo(out),
    }
    large = num_q >= 4096
    new_step = layer_name in _state["seen"]
    if new_step or not _state["seen"]:
        _state["step"] = _state["step"] + 1 if new_step else 1
        _state["seen"] = set()
    _state["seen"].add(layer_name)
    meta["step"] = _state["step"]
    should_dump = (
        large and new_step and _state["saved"] < 2 and _state["step"] > 1
    )
    if should_dump:
        _state["saved"] += 1
        _dump(meta, query, cache, block_table, token_to_req, indices, positions,
              wtab, wtags, stab, stags, signs)
        log("META " + _json(meta))
    elif large:
        stats = _lite_stats(indices, positions, block_table)
        log("CALL " + _json({**meta, **stats}))
    elif _state["small_logged"] < 4:
        _state["small_logged"] += 1
        stats = _lite_stats(indices, positions, block_table)
        log("SMALL " + _json({**meta, **stats}))
    handle: dict[str, Any] = {
        "call": call,
        "num_q": num_q,
        "large": large,
        "t0": time.perf_counter(),
    }
    if should_dump:
        handle["args"] = (
            out, query, cache, block_table, token_to_req, indices, mid_o,
            signs, signs, float(scale), int(splits), int(fmt), positions,
            wtab, wtags, stab, stags, bool(single_q),
        )
    return handle


def after(handle: Any) -> None:
    """Time the op (synchronised) and print it."""
    if handle is None or torch.cuda.is_current_stream_capturing():
        return
    if handle["large"] or _state["timed"] < 24:
        _state["timed"] += 1
        torch.cuda.synchronize()
        dt = (time.perf_counter() - handle["t0"]) * 1e3
        log(
            f"TIME call={handle['call']} num_q={handle['num_q']} "
            f"ms={dt:.3f}"
        )
    if "args" in handle and _state["experiments"] < 3:
        _state["experiments"] += 1
        try:
            _experiment(handle["args"])
        except Exception as exc:  # never break the served step
            log(f"EXPERIMENT FAILED {exc!r}")


def _time_op(args: tuple[Any, ...], iters: int = 3) -> float:
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(True)
    ev1 = torch.cuda.Event(True)
    ts: list[float] = []
    fn = torch.ops._C.octave_decode_sparse
    for _ in range(iters):
        ev0.record()
        fn(*args)
        ev1.record()
        torch.cuda.synchronize()
        ts.append(float(ev0.elapsed_time(ev1)))
    ts.sort()
    return ts[len(ts) // 2]


def _experiment(args: tuple[Any, ...]) -> None:
    """Time the live op against one-variable changes, in the engine itself."""
    (
        out, query, cache, block_table, token_to_req, indices, mid_o,
        signs, _vsigns, scale, splits, fmt, positions, wtab, wtags, stab,
        stags, single_q,
    ) = args
    num_q = int(query.size(0))
    block_size = int(cache.size(2))
    slot = int(cache.size(3))
    bt_row = block_table[0]
    allv = indices[indices >= 0]
    lb = torch.div(allv, block_size, rounding_mode="floor")
    pb_used = torch.unique(bt_row[lb.clamp(max=bt_row.numel() - 1)])
    k = int(pb_used.numel())
    log(
        f"EXP base num_q={num_q} topk={int(indices.size(1))} "
        f"blk={block_size} slot={slot} kblocks={k} "
        f"cache_ptr={int(cache.data_ptr())} cache_ptr_mod_2m="
        f"{int(cache.data_ptr()) % (2 << 20)} "
        f"cache_stride0={int(cache.stride(0))} "
        f"pb={[int(x) for x in pb_used.tolist()]}"
    )
    base = _time_op(args)
    log(f"EXP real ms={base:.3f}")

    # 1. query / mid_o / out / indices / block_table / positions clones
    q2 = query.clone()
    log(f"EXP query_clone ms={_time_op((out, q2) + args[2:]):.3f}")
    del q2
    m2 = torch.empty_like(mid_o)
    log(f"EXP mid_clone ms={_time_op((out, query, cache, block_table, token_to_req, indices, m2) + args[7:]):.3f}")
    del m2
    o2 = torch.empty_like(out)
    log(f"EXP out_clone ms={_time_op((o2,) + args[1:]):.3f}")
    del o2
    i2 = indices.clone()
    log(f"EXP indices_clone ms={_time_op(args[:5] + (i2,) + args[6:]):.3f}")
    del i2
    bt2 = block_table.clone()
    log(f"EXP bt_clone ms={_time_op(args[:3] + (bt2,) + args[4:]):.3f}")
    del bt2
    p2 = positions.clone()
    log(f"EXP pos_clone ms={_time_op(args[:12] + (p2,) + args[13:]):.3f}")
    del p2

    # 2. a small pool holding the same blocks at compact ids, same strides
    num_b = int(cache.size(0))
    mapping = torch.full((num_b,), -1, dtype=torch.int32, device=cache.device)
    mapping[pb_used] = torch.arange(k, dtype=torch.int32, device=cache.device)
    blk_bytes = block_size * slot
    stride_full = int(cache.stride(0))
    pool = torch.empty((k + 1) * stride_full, dtype=torch.uint8, device=cache.device)
    for new_id, old in enumerate(pb_used.tolist()):
        raw = cache[old].contiguous().view(torch.uint8).reshape(-1)
        pool.narrow(0, new_id * stride_full, raw.numel()).copy_(raw)
    cache2 = torch.as_strided(
        pool, (k + 1, 1, block_size, slot), (stride_full, slot, slot, 1)
    )
    bt3 = block_table.clone()
    bt3[0] = mapping[bt3[0].clamp(min=0)]
    log(f"EXP compact_same_stride ms={_time_op(args[:2] + (cache2, bt3) + args[4:]):.3f}")

    # 3. compact, blocks packed at stride(0) = block_bytes (no 1 MB hole)
    pool_half = torch.empty((k + 1) * blk_bytes, dtype=torch.uint8, device=cache.device)
    for new_id, old in enumerate(pb_used.tolist()):
        raw = cache[old].contiguous().view(torch.uint8).reshape(-1)
        pool_half.narrow(0, new_id * blk_bytes, raw.numel()).copy_(raw)
    cache3 = torch.as_strided(
        pool_half, (k + 1, 1, block_size, slot), (blk_bytes, slot, slot, 1)
    )
    log(f"EXP compact_half_stride ms={_time_op(args[:2] + (cache3, bt3) + args[4:]):.3f}")

    # 4. the same blocks scattered in a larger pool (ids spread like the real
    #    cache, if the free memory allows it)
    try:
        free_b, _ = torch.cuda.mem_get_info()
        want = 400
        if free_b > (want + 16) * 2 * stride_full:
            big = torch.empty(want * stride_full, dtype=torch.uint8, device=cache.device)
            big.fill_(0x35)
            gen = torch.Generator(device="cpu").manual_seed(7)
            ids = torch.randperm(want, generator=gen)[:k].to(torch.device("cpu"))
            mapping4 = torch.full((num_b,), -1, dtype=torch.int32, device=cache.device)
            mapping4[pb_used] = ids.to(cache.device, dtype=torch.int32)
            for new_id, old in zip(ids.tolist(), pb_used.tolist()):
                raw = cache[old].contiguous().view(torch.uint8).reshape(-1)
                big.narrow(0, new_id * stride_full, raw.numel()).copy_(raw)
            cache4 = torch.as_strided(
                big, (want, 1, block_size, slot), (stride_full, slot, slot, 1)
            )
            bt4 = block_table.clone()
            bt4[0] = mapping4[bt4[0].clamp(min=0)]
            log(f"EXP scattered_400 ms={_time_op(args[:2] + (cache4, bt4) + args[4:]):.3f}")
            del big, cache4, bt4, mapping4
    except Exception as exc:
        log(f"EXP scattered skipped {exc!r}")

    # 5. synthetic uniform indices (real cache/block_table), fresh out+mid_o
    try:
        import numpy as np

        topk = int(indices.size(1))
        rng = np.random.default_rng(11)
        arr = rng.integers(0, num_q, size=(num_q, topk), dtype=np.int32)
        idx_s = torch.from_numpy(arr).to(cache.device)
        o3 = torch.empty_like(out)
        m3 = torch.empty_like(mid_o)
        log(
            "EXP synth_indices ms="
            f"{_time_op((o3, query, cache, block_table, token_to_req, idx_s, m3) + args[7:]):.3f}"
        )
        # and the synthetic indices against the compact pool
        log(
            "EXP synth_indices_compact ms="
            f"{_time_op((o3, query, cache2, bt3, token_to_req, idx_s, m3) + args[7:]):.3f}"
        )
        del idx_s, o3, m3
    except Exception as exc:
        log(f"EXP synth skipped {exc!r}")

    del pool, cache2, pool_half, cache3, bt3, mapping
    log("EXP done")

def _json(obj: Any) -> str:
    import json

    return json.dumps(obj, sort_keys=True)


def _lite_stats(indices: torch.Tensor, positions: torch.Tensor,
                block_table: torch.Tensor) -> dict[str, Any]:
    idx = indices
    n_neg = int((idx < 0).sum())
    valid = idx[idx >= 0]
    st: dict[str, Any] = {
        "idx_neg": n_neg,
        "idx_numel": int(idx.numel()),
        "idx_min": int(valid.min()) if valid.numel() else -1,
        "idx_max": int(valid.max()) if valid.numel() else -1,
        "idx_sum": int(valid.to(torch.int64).sum()),
        "pos_min": int(positions.min()),
        "pos_max": int(positions.max()),
        "t2r_min": int(block_table.min()) if block_table.numel() else 0,
    }
    return st


def _row_stats(idx: torch.Tensor, block_table: torch.Tensor,
               block_size: int, num_rows: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    row0 = idx[0]
    valid0 = row0[row0 >= 0]
    out["row0_first32"] = [int(v) for v in row0[:32].tolist()]
    # sample rows spread over the batch
    samples = sorted({0, num_rows // 4, num_rows // 2, (3 * num_rows) // 4, num_rows - 1})
    per_row = []
    for r in samples:
        row = idx[r]
        v = row[row >= 0]
        asc = (row[1:] >= row[:-1]).float().mean().item() if row.numel() > 1 else 0.0
        per_row.append({
            "row": int(r),
            "neg": int((row < 0).sum()),
            "distinct": int(torch.unique(v).numel()),
            "asc_frac": round(float(asc), 4),
            "min": int(v.min()), "max": int(v.max()),
            "first16": [int(x) for x in row[:16].tolist()],
        })
    out["rows"] = per_row
    # logical block histogram and physical blocks over the whole batch
    allv = idx[idx >= 0]
    lb = torch.div(allv, block_size, rounding_mode="floor")
    out["logical_block_max"] = int(lb.max())
    lb_counts = torch.bincount(lb, minlength=int(lb.max()) + 1)
    out["logical_block_counts"] = [int(c) for c in lb_counts.tolist()]
    bt_row = block_table[0] if block_table.dim() == 2 else block_table
    out["block_table_row0"] = [int(x) for x in bt_row.tolist()]
    if lb.max() < bt_row.numel():
        pb = bt_row[lb.clamp(max=bt_row.numel() - 1)]
        uniq, cnt = torch.unique(pb, return_counts=True)
        out["phys_blocks_used"] = [[int(u), int(c)] for u, c in zip(uniq.tolist(), cnt.tolist())]
    out["unique_tokens"] = int(torch.unique(allv).numel())
    return out


def _dump(meta, query, cache, block_table, token_to_req, indices, positions,
          wtab, wtags, stab, stags, signs) -> None:
    os.makedirs(DIR, exist_ok=True)
    idx = indices
    block_size = int(cache.size(2))
    num_rows = int(idx.size(0))
    stats = _lite_stats(idx, positions, block_table)
    rowstats = _row_stats(idx, block_table, block_size, num_rows)
    meta = {**meta, **stats, "rowstats": rowstats}
    log("ROWSTATS " + _json(rowstats))
    bt_row = block_table[0] if block_table.dim() == 2 else block_table
    allv = idx[idx >= 0]
    lb = torch.div(allv, block_size, rounding_mode="floor")
    pb = bt_row[lb.clamp(max=bt_row.numel() - 1)]
    uniq_pb = torch.unique(pb)
    blocks: dict[int, torch.Tensor] = {}
    for u in uniq_pb[:64].tolist():
        if 0 <= u < cache.size(0):
            blocks[int(u)] = cache[int(u)].contiguous().view(torch.uint8).cpu()
    payload = {
        "meta": meta,
        "indices": idx.cpu(),
        "block_table": block_table.cpu(),
        "token_to_req": token_to_req.cpu(),
        "positions": positions.cpu(),
        "query": query.cpu(),
        "signs": signs.cpu(),
        "wtab": wtab.cpu(),
        "wtags": wtags.cpu(),
        "stab": stab.cpu(),
        "stags": stags.cpu(),
        "cache_blocks": blocks,
    }
    path = os.path.join(DIR, f"call_step{meta.get('step')}_{os.getpid()}.pt")
    tmp = path + ".tmp"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
        log(
            f"DUMPED {path} bytes={os.path.getsize(path)} "
            f"blocks={len(blocks)} uniq_phys={int(uniq_pb.numel())}"
        )
    except Exception as exc:  # never fail the served step
        log(f"DUMP FAILED {exc!r}")
