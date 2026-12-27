# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Env-gated capture and experiments for the QSA sparse-attention launch.

Enabled by ``VLLM_QSA_DEBUG_DIR``. Nothing here runs when the variable is
unset. With the variable set it logs the per-call sparse-decode time; a dump
of the first prefill calls is opt-in (``VLLM_QSA_DUMP=1``) and the in-engine
experiments run once when a trigger file appears (``VLLM_QSA_TRIGGER``,
default ``$VLLM_QSA_DEBUG_DIR/experiments.request``). That split keeps a PMC
capture of a served request free of any experimental launch.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import torch

DIR = os.environ.get("VLLM_QSA_DEBUG_DIR") or ""
DUMP = os.environ.get("VLLM_QSA_DUMP", "0") == "1"
TRACE = os.environ.get("VLLM_QSA_TRACE", "1") != "0"
TRIGGER = os.environ.get(
    "VLLM_QSA_TRIGGER", os.path.join(DIR, "experiments.request") if DIR else ""
)
_LOG_PATH = os.path.join(DIR, f"qsa-debug-{os.getpid()}.log") if DIR else ""

_state: dict[str, Any] = {
    "calls": 0,
    "saved": 0,
    "timed": 0,
    "small_logged": 0,
    "step": 0,
    "seen": set(),
    "experiments": 0,
    "experiment_done": False,
    "info_logged": False,
}


def enabled() -> bool:
    return bool(DIR)


def log(msg: str) -> None:
    line = f"[qsa-debug] {msg}"
    try:
        print(line, file=sys.stderr, flush=True)
        if _LOG_PATH:
            os.makedirs(DIR, exist_ok=True)
            with open(_LOG_PATH, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:
        pass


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
    """Record launch metadata and keep the tensors for an opt-in experiment."""
    if torch.cuda.is_current_stream_capturing():
        return None
    _state["calls"] += 1
    call = _state["calls"]
    num_q = int(query.size(0))
    large = num_q >= 4096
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
    new_step = layer_name in _state["seen"]
    if new_step or not _state["seen"]:
        _state["step"] = _state["step"] + 1 if new_step else 1
        _state["seen"] = set()
    _state["seen"].add(layer_name)
    meta["step"] = _state["step"]
    should_dump = (
        DUMP and large and new_step and _state["saved"] < 2 and _state["step"] > 1
    )
    if should_dump:
        _state["saved"] += 1
        _dump(meta, query, cache, block_table, token_to_req, indices, positions,
              wtab, wtags, stab, stags, signs)
        log("META " + _json(meta))
    elif TRACE and not large and _state["small_logged"] < 8:
        _state["small_logged"] += 1
        log("SMALL " + _json({
            "call": call, "layer": layer_name, "num_q": num_q,
            "step": meta["step"], "single_q": bool(single_q),
        }))
    handle: dict[str, Any] = {
        "call": call,
        "num_q": num_q,
        "large": large,
        "layer": layer_name,
        "t0": time.perf_counter(),
    }
    if large:
        handle["args"] = (
            out, query, cache, block_table, token_to_req, indices, mid_o,
            signs, signs, float(scale), int(splits), int(fmt), positions,
            wtab, wtags, stab, stags, bool(single_q),
        )
        handle["meta"] = meta
    return handle


def after(handle: Any) -> None:
    """Log the served call's time, then run experiments if triggered."""
    if handle is None or torch.cuda.is_current_stream_capturing():
        return
    if TRACE and (handle["large"] or _state["timed"] < 24):
        _state["timed"] += 1
        torch.cuda.synchronize()
        dt = (time.perf_counter() - handle["t0"]) * 1e3
        log(
            f"TIME call={handle['call']} layer={handle['layer']} "
            f"num_q={handle['num_q']} ms={dt:.3f}"
        )
    if (
        handle["large"]
        and TRIGGER
        and not _state["experiment_done"]
        and os.path.exists(TRIGGER)
    ):
        try:
            mine = f"{TRIGGER}.{os.getpid()}"
            os.rename(TRIGGER, mine)
        except OSError:
            # The peer TP worker consumed the trigger first.
            return
        _state["experiment_done"] = True
        _state["experiments"] += 1
        try:
            _experiments(handle["args"], handle["meta"], mine)
        except Exception as exc:  # never break the served step
            log(f"EXPERIMENT FAILED {exc!r}")
        finally:
            log("EXP finished")


def _time_op(args: tuple[Any, ...], iters: int = 3) -> dict[str, float]:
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
    return {"min": ts[0], "med": ts[len(ts) // 2], "max": ts[-1],
            "all": ts}


def _fmt_t(res: dict[str, float]) -> str:
    return f"med={res['med']:.3f} min={res['min']:.3f} max={res['max']:.3f}"


def _free_gib() -> float:
    try:
        free_b, _ = torch.cuda.mem_get_info()
        return round(free_b / 2**30, 2)
    except Exception:
        return -1.0


def _process_info() -> None:
    if _state["info_logged"]:
        return
    _state["info_logged"] = True
    try:
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        free_b, total_b = torch.cuda.mem_get_info(dev)
        maps_n = 0
        with open("/proc/self/maps", encoding="utf-8") as fh:
            for _ in fh:
                maps_n += 1
        status = {}
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(("VmSize:", "VmRSS:", "Cpus_allowed_list:")):
                    k, _, v = line.partition(":")
                    status[k] = v.strip()
        info = {
            "pid": os.getpid(),
            "device": dev,
            "name": props.name,
            "cus": props.multi_processor_count,
            "l2": getattr(props, "L2_cache_size", None),
            "uuid": str(getattr(props, "uuid", "")),
            "free_gib": round(free_b / 2**30, 2),
            "total_gib": round(total_b / 2**30, 2),
            "maps": maps_n,
            "status": status,
            "hip_visible": os.environ.get("HIP_VISIBLE_DEVICES"),
            "rocp_tool_attach": os.environ.get("ROCP_TOOL_ATTACH"),
            "current_stream": int(torch.cuda.current_stream().cuda_stream),
            "allocated_gib": round(torch.cuda.memory_allocated(dev) / 2**30, 2),
            "reserved_gib": round(torch.cuda.memory_reserved(dev) / 2**30, 2),
        }
        log("PROC " + _json(info))
    except Exception as exc:
        log(f"PROC FAILED {exc!r}")


def _compact_cache(cache: torch.Tensor, indices: torch.Tensor,
                   block_table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """A small pool holding the used blocks at compact ids, live geometry."""
    block_size = int(cache.size(2))
    slot = int(cache.size(3))
    stride_full = int(cache.stride(0))
    bt_row = block_table[0]
    allv = indices[indices >= 0]
    lb = torch.div(allv, block_size, rounding_mode="floor")
    pb_used = torch.unique(bt_row[lb.clamp(max=bt_row.numel() - 1)])
    k = int(pb_used.numel())
    mapping = torch.zeros((int(cache.size(0)),), dtype=torch.int32,
                          device=cache.device)
    mapping[pb_used] = torch.arange(k, dtype=torch.int32, device=cache.device)
    bt2 = torch.where(block_table >= 0,
                      mapping[block_table.clamp(min=0)],
                      block_table)
    mb2 = 2 << 20
    raw = torch.empty((k + 2) * stride_full + 2 * mb2, dtype=torch.uint8,
                      device=cache.device)
    raw.fill_(0x35)
    off = (((int(cache.data_ptr()) % mb2) - int(raw.data_ptr())) % mb2) + mb2
    cache2 = torch.as_strided(
        raw, (k + 1, 1, block_size, slot), (stride_full, slot, slot, 1),
        storage_offset=off,
    )
    for new_id, old in enumerate(pb_used.tolist()):
        cache2[new_id].copy_(cache[int(old)].contiguous())
    return cache2, bt2, k


def _experiments(args: tuple[Any, ...], meta: dict[str, Any],
                 trigger_path: str) -> None:
    """Time the live op against one-variable changes, in the engine itself."""
    (
        out, query, cache, block_table, token_to_req, indices, mid_o,
        signs, _vsigns, scale, splits, fmt, positions, wtab, wtags, stab,
        stags, single_q,
    ) = args
    log(f"EXP start pid={os.getpid()} trigger={trigger_path} free_gib={_free_gib()}")
    torch.cuda.empty_cache()
    log(f"EXP after_empty_cache free_gib={_free_gib()}")
    _process_info()
    log("EXP meta " + _json({
        k: meta.get(k) for k in (
            "layer", "num_q", "splits", "fmt", "block_size", "num_q_heads",
            "num_kv_heads", "indices_topk", "block_table_width",
            "block_table_rows", "query", "cache", "indices", "out", "mid_o",
        )
    }))
    num_q = int(query.size(0))
    topk = int(indices.size(1))
    log(f"EXP base_real {_fmt_t(_time_op(args))}")

    # 1. fresh copies of every tensor, plus a compact cache with the same
    #    blocks (tests allocator addresses / storage spread, all at once)
    try:
        cache2, bt2, k = _compact_cache(cache, indices, block_table)
        q2 = query.clone()
        idx2 = indices.clone()
        q2r2 = token_to_req.clone()
        pos2 = positions.clone()
        signs2 = signs.clone()
        out2 = torch.empty_like(out)
        # mid_o is scratch between the sparse and reduce launches; reusing the
        # live workspace keeps the experiment inside the engine's free VRAM.
        mid2 = mid_o
        wtab2 = wtab.clone()
        wtags2 = wtags.clone()
        stab2 = stab.clone()
        stags2 = stags.clone()
        torch.cuda.synchronize()
        args2 = (out2, q2, cache2, bt2, q2r2, idx2, mid2, signs2, signs2,
                 float(scale), int(splits), int(fmt), pos2, wtab2, wtags2,
                 stab2, stags2, bool(single_q))
        log(f"EXP fresh_all_copy k={k} cache_ptr={int(cache2.data_ptr())} "
            f"cache_mod_2m={int(cache2.data_ptr()) % (2 << 20)} "
            f"cache_stride0={int(cache2.stride(0))} free_gib={_free_gib()} "
            f"{_fmt_t(_time_op(args2))}")
        del cache2, bt2, q2, idx2, q2r2, pos2, signs2, out2
        del wtab2, wtags2, stab2, stags2
        torch.cuda.empty_cache()
    except Exception as exc:
        log(f"EXP fresh_all_copy FAILED {exc!r}")

    # 2. fully synthetic fresh tensors: random query, uniform indices, fresh
    #    out/mid_o (the 30 GiB cache stays the live one)
    try:
        gen = torch.Generator(device=cache.device)
        gen.manual_seed(1234)
        q3 = torch.randn(query.shape, dtype=torch.float32,
                         device=query.device, generator=gen).to(query.dtype)
        arr = torch.randint(0, num_q, (num_q, topk), dtype=torch.int32,
                            device=cache.device, generator=gen)
        out3 = torch.empty_like(out)
        mid3 = mid_o
        args3 = (out3, q3, cache, block_table, token_to_req, arr, mid3,
                 signs, signs, float(scale), int(splits), int(fmt), positions,
                 wtab, wtags, stab, stags, bool(single_q))
        log(f"EXP fresh_synth_uniform {_fmt_t(_time_op(args3))}")
        del q3, arr, out3, mid3
        torch.cuda.empty_cache()
    except Exception as exc:
        log(f"EXP fresh_synth_uniform FAILED {exc!r}")

    # 3. single cache block (pos 0..2111): isolates compute from block spread
    try:
        gen = torch.Generator(device=cache.device)
        gen.manual_seed(5)
        one = torch.randint(0, 2112, (num_q, topk), dtype=torch.int32,
                            device=cache.device, generator=gen)
        out4 = torch.empty_like(out)
        mid4 = mid_o
        args4 = (out4, query, cache, block_table, token_to_req, one, mid4,
                 signs, signs, float(scale), int(splits), int(fmt), positions,
                 wtab, wtags, stab, stags, bool(single_q))
        log(f"EXP single_block {_fmt_t(_time_op(args4))}")
        del one, out4, mid4
        torch.cuda.empty_cache()
    except Exception as exc:
        log(f"EXP single_block FAILED {exc!r}")

    # 4. small-n scaling, slices of the live tensors (fresh out/mid_o)
    try:
        for n in (1024, 4096, 8192, 16384, num_q):
            if n > num_q:
                continue
            o5 = torch.empty_like(out[:n])
            m5 = mid_o[:n]
            a5 = (o5, query[:n], cache, block_table, token_to_req[:n],
                  indices[:n], m5, signs, signs, float(scale), int(splits),
                  int(fmt), positions[:n], wtab, wtags, stab, stags,
                  bool(single_q))
            log(f"EXP small_n n={n} free_gib={_free_gib()} {_fmt_t(_time_op(a5))}")
            del o5
        torch.cuda.empty_cache()
    except Exception as exc:
        log(f"EXP small_n FAILED {exc!r}")

    # 5. n=32768 by tiling the live rows (fresh query/indices/out/mid_o)
    try:
        if num_q < 32768 and _free_gib() < 1.35:
            log(f"EXP n32768_tiled SKIPPED free_gib={_free_gib()} < 1.35")
        elif num_q < 32768:
            n = 32768
            rep = (n + num_q - 1) // num_q
            q6 = query.repeat(rep, 1, 1)[:n].contiguous()
            idx6 = indices.repeat(rep, 1)[:n].contiguous()
            pos6 = positions.repeat(rep)[:n].contiguous()
            q2r6 = token_to_req.repeat(rep)[:n].contiguous()
            o6 = torch.empty((n,) + tuple(out.shape[1:]), dtype=out.dtype,
                             device=out.device)
            m6 = torch.empty((n,) + tuple(mid_o.shape[1:]), dtype=mid_o.dtype,
                             device=mid_o.device)
            a6 = (o6, q6, cache, block_table, q2r6, idx6, m6, signs, signs,
                  float(scale), int(splits), int(fmt), pos6, wtab, wtags,
                  stab, stags, bool(single_q))
            log(f"EXP n32768_tiled free_gib={_free_gib()} {_fmt_t(_time_op(a6))}")
            del q6, idx6, pos6, q2r6, o6, m6
            torch.cuda.empty_cache()
    except Exception as exc:
        log(f"EXP n32768_tiled FAILED {exc!r}")

    # 6. dedicated stream (fresh out/mid_o, live read-only tensors)
    try:
        o7 = torch.empty_like(out)
        m7 = mid_o
        a7 = (o7, query, cache, block_table, token_to_req, indices, m7,
              signs, signs, float(scale), int(splits), int(fmt), positions,
              wtab, wtags, stab, stags, bool(single_q))
        s = torch.cuda.Stream()
        fn = torch.ops._C.octave_decode_sparse
        with torch.cuda.stream(s):
            fn(*a7)
        s.synchronize()
        ev0 = torch.cuda.Event(True)
        ev1 = torch.cuda.Event(True)
        ts = []
        for _ in range(3):
            with torch.cuda.stream(s):
                ev0.record(s)
                fn(*a7)
                ev1.record(s)
            s.synchronize()
            ts.append(float(ev0.elapsed_time(ev1)))
        ts.sort()
        log(f"EXP new_stream med={ts[1]:.3f} min={ts[0]:.3f} max={ts[2]:.3f} all={ts}")
        del o7
        torch.cuda.empty_cache()
    except Exception as exc:
        log(f"EXP new_stream FAILED {exc!r}")

    # 7. HIP graph capture / replay vs direct launch
    try:
        o8 = torch.empty_like(out)
        m8 = mid_o
        a8 = (o8, query, cache, block_table, token_to_req, indices, m8,
              signs, signs, float(scale), int(splits), int(fmt), positions,
              wtab, wtags, stab, stags, bool(single_q))
        log(f"EXP graph_direct free_gib={_free_gib()} {_fmt_t(_time_op(a8))}")
        fn = torch.ops._C.octave_decode_sparse
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn(*a8)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            fn(*a8)
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(True)
        ev1 = torch.cuda.Event(True)
        ts = []
        for _ in range(3):
            ev0.record()
            g.replay()
            ev1.record()
            torch.cuda.synchronize()
            ts.append(float(ev0.elapsed_time(ev1)))
        ts.sort()
        log(f"EXP hip_graph_replay med={ts[1]:.3f} min={ts[0]:.3f} max={ts[2]:.3f} all={ts}")
        del g, o8
        torch.cuda.empty_cache()
    except Exception as exc:
        log(f"EXP hip_graph FAILED {exc!r}")

    log(f"EXP repeat_real {_fmt_t(_time_op(args))}")


def _json(obj: Any) -> str:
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
