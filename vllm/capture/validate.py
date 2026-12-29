# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline gate for a capture directory.

Checks manifests against the tensor files on disk, the declared byte sizes and
sha256 digests, per-role token coverage and P/D join (holes and overlaps fail),
policy/T1/T2 drop rules, per-layer/tag completeness, TP rank proofs and
failure/crash markers.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any

from vllm.capture.writer import DTYPE_ITEMSIZE

REQUIRED_FIELDS = (
    "schema_version",
    "request_id",
    "role",
    "model",
    "adapter",
    "token_index_range",
    "processed_ranges",
    "captured_ranges",
    "dropped_ranges",
    "prompt_token_ids",
    "output_token_ids",
    "output_token_indices",
    "sampling_params",
    "chat_template_kwargs",
    "logprobs",
    "top_k",
    "finish_reason",
    "timings",
    "usage",
    "capture_spec",
    "capture_policy",
    "files",
    "excluded_tags",
    "complete",
)

NORMAL_FINISH = {"stop", "length", "repetition"}


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    manifests: int = 0
    requests: int = 0
    bytes: int = 0
    tokens: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def _norm_ranges(ranges: Any) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not isinstance(ranges, list):
        raise ValueError("ranges must be a list")
    for item in ranges:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"invalid range {item!r}")
        start, end = int(item[0]), int(item[1])
        if start < 0 or end <= start:
            raise ValueError(f"invalid range [{start}, {end})")
        out.append((start, end))
    return out


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    items = sorted(ranges)
    out = [items[0]]
    for start, end in items[1:]:
        ps, pe = out[-1]
        if start <= pe:
            out[-1] = (ps, max(pe, end))
        else:
            out.append((start, end))
    return out


def _ranges_overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> bool:
    i = j = 0
    a = _merge_ranges(a)
    b = _merge_ranges(b)
    while i < len(a) and j < len(b):
        if a[i][1] <= b[j][0]:
            i += 1
        elif b[j][1] <= a[i][0]:
            j += 1
        else:
            return True
    return False


def _subtract_ranges(
    base: list[tuple[int, int]], cuts: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    result = list(base)
    for cs, ce in _merge_ranges(cuts):
        next_result: list[tuple[int, int]] = []
        for bs, be in result:
            if ce <= bs or cs >= be:
                next_result.append((bs, be))
                continue
            if bs < cs:
                next_result.append((bs, cs))
            if ce < be:
                next_result.append((ce, be))
        result = next_result
    return [
        (s, e)
        for s, e in result
        if s < e
    ]


def _ranges_equal(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> bool:
    return _merge_ranges(a) == _merge_ranges(b)


def _expand_ranges(ranges: list[tuple[int, int]], limit: int = 2_000_000) -> set[int]:
    total = sum(e - s for s, e in ranges)
    if total > limit:
        raise ValueError(f"range expansion too large ({total})")
    out: set[int] = set()
    for s, e in ranges:
        out.update(range(s, e))
    return out


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _expected_tags(manifest: dict[str, Any], errors: list[str]) -> set[str]:
    spec = manifest.get("capture_spec") or {}
    base_tags = set(spec.get("tags") or [])
    policy = manifest.get("capture_policy")
    if policy == "T0":
        return set()
    resolved = spec.get("resolved_layers")
    if resolved is None:
        if isinstance(spec.get("layers"), list):
            resolved = spec["layers"]
        else:
            errors.append(
                f"{manifest.get('role')}/{manifest.get('request_id')}: "
                "capture_spec.resolved_layers missing for layers='all'"
            )
            resolved = []
    tags: set[str] = set()
    for tag in ("embed_out", "multi_hidden", "sample_hidden_states"):
        if tag in base_tags:
            tags.add(tag)
    for layer in resolved:
        i = int(layer)
        if "multi_hidden" in base_tags:
            tags.add(f"layers.{i}.multi_hidden")
        for tag in ("attn_in", "attn_out", "mlp_in", "mlp_out"):
            if tag in base_tags:
                tags.add(f"layers.{i}.{tag}")
        if "injection" in base_tags:
            tags.add(f"layers.{i}.attn_hc.injection")
            tags.add(f"layers.{i}.mlp_hc.injection")
        if "lowrank" in base_tags:
            tags.add(f"layers.{i}.attn_hc.lowrank")
            tags.add(f"layers.{i}.mlp_hc.lowrank")
        if "router" in base_tags:
            tags.add(f"layers.{i}.router.topk_ids")
            tags.add(f"layers.{i}.router.topk_weights")
    return tags


def _dim_group(tag: str) -> str | None:
    if tag in ("embed_out", "sample_hidden_states"):
        return "single"
    if tag == "multi_hidden":
        return "multi"
    if tag.endswith((".attn_in", ".attn_out", ".mlp_in", ".mlp_out")):
        return "single"
    if tag.endswith(".multi_hidden"):
        return "multi"
    if tag.endswith(".injection"):
        return "injection"
    if tag.endswith(".lowrank"):
        return "lowrank"
    if tag.endswith(".router.topk_ids") or tag.endswith(".router.topk_weights"):
        return "router"
    return None


def _validate_manifest_files(
    manifest: dict[str, Any],
    req_dir: str,
    report: ValidationReport,
    captured: list[tuple[int, int]],
    processed: list[tuple[int, int]],
    expected_tags: set[str],
) -> dict[str, Any]:
    label = f"{manifest.get('role')}/{manifest.get('request_id')}"
    files = manifest.get("files")
    if not isinstance(files, dict):
        report.error(f"{label}: files is not an object")
        return {}
    info: dict[str, Any] = {}
    dims: dict[str, set[int]] = {}
    total_bytes = 0
    for tag, meta in files.items():
        if not isinstance(meta, dict):
            report.error(f"{label}: file metadata for {tag} is not an object")
            continue
        missing = {"path", "shape", "dtype", "sha256", "token_ranges"} - set(meta)
        if missing:
            report.error(f"{label}: {tag} missing fields {sorted(missing)}")
            continue
        rel = str(meta["path"])
        if os.path.isabs(rel) or ".." in rel.split(os.sep):
            report.error(f"{label}: {tag} path escapes request dir: {rel}")
            continue
        abs_path = os.path.join(req_dir, rel)
        if not os.path.isfile(abs_path):
            report.error(f"{label}: {tag} file missing: {rel}")
            continue
        dtype = meta["dtype"]
        if dtype not in DTYPE_ITEMSIZE:
            report.error(f"{label}: {tag} unsupported dtype {dtype}")
            continue
        shape = meta["shape"]
        if (
            not isinstance(shape, list)
            or not shape
            or any(not isinstance(d, int) or d < 0 for d in shape)
        ):
            report.error(f"{label}: {tag} invalid shape {shape!r}")
            continue
        expected_size = 1
        for dim in shape:
            expected_size *= dim
        expected_size *= DTYPE_ITEMSIZE[dtype]
        actual_size = os.path.getsize(abs_path)
        if actual_size != expected_size:
            report.error(
                f"{label}: {tag} size {actual_size} != expected {expected_size} "
                f"(shape={shape}, dtype={dtype})"
            )
        try:
            ranges = _norm_ranges(meta["token_ranges"])
        except ValueError as exc:
            report.error(f"{label}: {tag} invalid token_ranges: {exc}")
            continue
        rows = sum(e - s for s, e in ranges)
        if rows != shape[0]:
            report.error(
                f"{label}: {tag} token_ranges cover {rows} rows but shape[0]={shape[0]}"
            )
        # Token ranges must be ordered and non-overlapping.
        sorted_ranges = sorted(ranges)
        for (s1, e1), (s2, e2) in zip(sorted_ranges, sorted_ranges[1:]):
            if s2 < e1:
                report.error(f"{label}: {tag} overlapping token_ranges")
                break
        if not _is_subset(ranges, processed):
            report.error(f"{label}: {tag} token ranges fall outside processed range")
        if not tag.startswith("logits.") and not _is_subset(ranges, captured):
            report.error(
                f"{label}: {tag} token ranges fall outside manifest captured_ranges"
            )
        if tag.startswith("partial.") and not _ranges_equal(ranges, captured):
            report.error(
                f"{label}: partial file {tag} does not cover exactly captured_ranges"
            )
        digest = _sha256_file(abs_path)
        if digest != meta["sha256"]:
            report.error(
                f"{label}: {tag} sha256 mismatch on disk ({digest} != {meta['sha256']})"
            )
        total_bytes += actual_size
        group = _dim_group(tag)
        if group is not None:
            if len(shape) < 2:
                report.error(f"{label}: {tag} expected a 2-D tensor, got {shape}")
            else:
                dims.setdefault(group, set()).add(int(shape[1]))
        info[tag] = {
            "ranges": ranges,
            "shape": shape,
            "dtype": dtype,
            "sha256": digest,
            "size": actual_size,
        }
    for group, values in dims.items():
        if len(values) > 1:
            report.error(f"{label}: inconsistent {group} dimensions {sorted(values)}")

    if manifest.get("unscheduled"):
        if files:
            report.error(f"{label}: unscheduled request must not have tensor files")
        return {"files": info, "size": total_bytes}

    # Tag completeness vs the capture spec, allowing explicit partial exclusion.
    excluded = {}
    for entry in manifest.get("excluded_tags") or []:
        if isinstance(entry, dict) and "tag" in entry:
            excluded[str(entry["tag"])] = str(entry.get("reason", ""))
    partial_capture = bool(
        (manifest.get("capture_spec") or {}).get("capture_partials", False)
    )
    partial_tags = manifest.get("partial_tags") or {}
    if partial_tags and not partial_capture:
        report.error(f"{label}: partial_tags present without capture_partials")
    for tag in files:
        if tag.startswith("partial."):
            if not partial_capture:
                report.error(f"{label}: partial file {tag} without capture_partials")
            parts = tag.split(".", 2)
            base = parts[2] if len(parts) == 3 else tag
            if base not in partial_tags:
                report.error(
                    f"{label}: partial file {tag} missing from manifest partial_tags"
                )
    for tag in sorted(expected_tags):
        if tag in info:
            if not _ranges_equal(info[tag]["ranges"], captured):
                report.error(
                    f"{label}: {tag} does not cover exactly the manifest captured_ranges"
                )
            continue
        if tag in excluded:
            reason = excluded[tag]
            if "partial" not in reason and not reason.startswith("unavailable:"):
                report.error(
                    f"{label}: expected tag {tag} missing with non-partial exclusion "
                    f"{reason!r}"
                )
            continue
        if partial_capture and tag in partial_tags:
            continue
        if tag in files:
            report.error(f"{label}: expected tag {tag} has invalid/missing file")
            continue
        report.error(f"{label}: expected tag {tag} missing from files")

    # Top-k logits metadata and files.
    topk = manifest.get("logprobs")
    if topk is None:
        report.error(f"{label}: logprobs/top-k metadata missing")
    elif isinstance(topk, dict):
        vtag = topk.get("values_file")
        itag = topk.get("ids_file")
        k = int(topk.get("k", 0))
        rows = int(topk.get("rows", 0))
        if k < 1 or rows < 1:
            report.error(f"{label}: invalid top-k metadata {topk}")
        for tag, want_dtype in (
            (vtag, "float32_le"),
            (itag, "int32_le"),
        ):
            if tag not in info:
                report.error(f"{label}: top-k file {tag} missing")
                continue
            meta = info[tag]
            if meta["dtype"] != want_dtype:
                report.error(
                    f"{label}: top-k file {tag} dtype {meta['dtype']} != {want_dtype}"
                )
            if len(meta["shape"]) != 2 or meta["shape"][1] != k:
                report.error(
                    f"{label}: top-k file {tag} shape {meta['shape']} != [rows, {k}]"
                )
            if meta["shape"][0] != rows:
                report.error(
                    f"{label}: top-k file {tag} rows {meta['shape'][0]} != {rows}"
                )
    else:
        report.error(f"{label}: logprobs/top-k metadata malformed")
    return {"files": info, "size": total_bytes}


def _is_subset(
    subset: list[tuple[int, int]], superset: list[tuple[int, int]]
) -> bool:
    return not _subtract_ranges(subset, superset)


def _validate_policy_ranges(
    manifest: dict[str, Any],
    processed: list[tuple[int, int]],
    captured: list[tuple[int, int]],
    dropped_ranges: list[dict[str, Any]],
    report: ValidationReport,
) -> list[tuple[int, int]]:
    label = f"{manifest.get('role')}/{manifest.get('request_id')}"
    policy = manifest.get("capture_policy")
    try:
        dropped: list[tuple[int, int]] = []
        for entry in dropped_ranges:
            if not isinstance(entry, dict):
                raise ValueError("dropped_ranges entry must be an object")
            rng = entry.get("range")
            if not isinstance(rng, (list, tuple)) or len(rng) != 2:
                raise ValueError(f"invalid dropped range {entry!r}")
            s, e = int(rng[0]), int(rng[1])
            if s < 0 or e <= s:
                raise ValueError(f"invalid dropped range {entry!r}")
            if not entry.get("reason"):
                raise ValueError(f"dropped range without reason {entry!r}")
            dropped.append((s, e))
    except ValueError as exc:
        report.error(f"{label}: {exc}")
        dropped = []
    if policy == "T0":
        if captured or dropped_ranges:
            report.error(f"{label}: T0 must not capture or drop hidden-state ranges")
        return dropped
    if _ranges_overlap(captured, dropped):
        report.error(f"{label}: captured_ranges overlap dropped_ranges")
    if not _ranges_equal(captured + dropped, processed):
        report.error(
            f"{label}: captured_ranges + dropped_ranges != processed range "
            f"(captured={captured}, dropped={dropped}, processed={processed})"
        )
    if policy == "T2" and dropped_ranges:
        report.error(f"{label}: T2 must not drop ranges (found {len(dropped_ranges)})")
    return dropped


def _validate_request_join(
    manifests: list[dict[str, Any]], report: ValidationReport
) -> None:
    req_id = manifests[0]["request_id"]
    unscheduled = [bool(m.get("unscheduled")) for m in manifests]
    if any(unscheduled):
        if not all(unscheduled):
            report.error(f"{req_id}: mixed scheduled and unscheduled manifests")
            return
        prompts = [
            m.get("prompt_token_ids")
            for m in manifests
            if m.get("prompt_token_ids") is not None
        ]
        if not prompts:
            report.error(f"{req_id}: unscheduled manifest without prompt_token_ids")
        for m in manifests:
            if m.get("captured_ranges") or m.get("processed_ranges"):
                report.error(
                    f"{req_id}: unscheduled manifest has processed/captured ranges"
                )
        return
    roles = [m["role"] for m in manifests]
    if len(set(roles)) != len(roles):
        report.error(f"{req_id}: duplicate role manifests {roles}")
    prompts = [
        m.get("prompt_token_ids")
        for m in manifests
        if m.get("prompt_token_ids") is not None
    ]
    if not prompts:
        report.error(f"{req_id}: no prompt_token_ids in any manifest")
        prompt_len = 0
    else:
        prompt = prompts[0]
        if any(p != prompt for p in prompts[1:]):
            report.error(f"{req_id}: prompt_token_ids disagree across roles")
        prompt_len = len(prompt)
    outputs: dict[int, int] = {}
    for m in manifests:
        ids = m.get("output_token_ids") or []
        indices = m.get("output_token_indices") or []
        if len(ids) != len(indices):
            report.error(f"{req_id}: output_token_ids/indices length mismatch")
            continue
        for idx, tok in zip(indices, ids):
            idx = int(idx)
            tok = int(tok)
            if idx in outputs and outputs[idx] != tok:
                report.error(
                    f"{req_id}: conflicting output token at index {idx}: "
                    f"{outputs[idx]} vs {tok}"
                )
            outputs[idx] = tok
    if outputs:
        indices = sorted(outputs)
        expected_indices = list(range(prompt_len, prompt_len + len(indices)))
        if indices != expected_indices:
            report.error(
                f"{req_id}: output token indices are not contiguous from prompt_len "
                f"{prompt_len}: {indices[:5]}..{indices[-5:]}"
            )
    out_count = len(outputs)
    expected_end = prompt_len if out_count == 0 else prompt_len + out_count - 1
    full_len = prompt_len + out_count

    all_processed: list[tuple[int, int]] = []
    for m in manifests:
        try:
            processed = _norm_ranges(m.get("processed_ranges", []))
        except ValueError as exc:
            report.error(f"{m['role']}/{req_id}: invalid processed_ranges: {exc}")
            processed = []
        captured = _norm_ranges(m.get("captured_ranges", []))
        if any(s >= full_len or e > full_len for s, e in captured + processed):
            # The final sampled token is not processed; allow processed up to full_len.
            report.error(
                f"{m['role']}/{req_id}: token index beyond sequence length {full_len}"
            )
        if all_processed and _ranges_overlap(all_processed, processed):
            report.error(f"{req_id}: overlapping processed token ranges across roles")
        all_processed.extend(processed)
        if processed:
            try:
                token_range = m.get("token_index_range")
                if (
                    not isinstance(token_range, list)
                    or len(token_range) != 2
                    or token_range[0] != min(s for s, _ in processed)
                    or token_range[1] != max(e for _, e in processed)
                ):
                    report.error(f"{req_id}/{m['role']}: token_index_range mismatch")
            except Exception:
                report.error(f"{req_id}/{m['role']}: invalid token_index_range")
    union_processed = _merge_ranges(all_processed)
    if union_processed != [(0, expected_end)]:
        report.error(
            f"{req_id}: processed token coverage {union_processed} != [(0, {expected_end})]"
        )
    report.tokens += expected_end


def _validate_rank_proofs(
    manifest: dict[str, Any],
    manifest_dir: str,
    files_info: dict[str, Any],
    report: ValidationReport,
) -> None:
    label = f"{manifest.get('role')}/{manifest.get('request_id')}"
    proof = manifest.get("rank_proof") or {}
    tp_size = int(proof.get("tp_size", 1))
    if tp_size <= 1:
        return
    role = manifest["role"]
    role_dir = os.path.dirname(manifest_dir)
    replicated = proof.get("replicated_tags") or sorted(
        tag for tag in files_info if not tag.startswith("partial.")
    )
    entries: dict[int, dict[tuple[str, ...], list[dict[str, Any]]]] = {}
    for rank in range(tp_size):
        path = os.path.join(role_dir, "proof", f"rank{rank}.jsonl")
        if not os.path.isfile(path):
            report.error(f"{label}: missing TP proof file {path}")
            return
        per_tag: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    report.error(f"{label}: malformed proof line in {path}: {exc}")
                    continue
                if entry.get("request_id") != manifest["request_id"]:
                    continue
                if entry.get("role") != role:
                    continue
                key = (str(entry.get("tag")),)
                per_tag.setdefault(key, []).append(entry)
        entries[rank] = per_tag
    for tag in replicated:
        lists = [entries[r].get((tag,), []) for r in range(tp_size)]
        if not lists[0]:
            report.error(f"{label}: rank0 proof missing for {tag}")
            continue
        ref = [
            (
                e.get("dtype"),
                tuple(e.get("shape") or []),
                tuple(tuple(r) for r in (e.get("token_ranges") or [])),
                e.get("sha256"),
            )
            for e in lists[0]
        ]
        for rank in range(1, tp_size):
            other = [
                (
                    e.get("dtype"),
                    tuple(e.get("shape") or []),
                    tuple(tuple(r) for r in (e.get("token_ranges") or [])),
                    e.get("sha256"),
                )
                for e in lists[rank]
            ]
            if other != ref:
                report.error(
                    f"{label}: rank{rank} proof differs from rank0 for {tag}"
                )
        # Rank0 proof chunks must reconstruct the file metadata.
        meta = files_info.get(tag)
        if meta is None:
            continue
        total_rows = sum(shape[0] for _, shape, _, _ in ref)
        combined_ranges: list[tuple[int, int]] = []
        for _, _, tr, _ in ref:
            combined_ranges.extend(tr)
        if total_rows != meta["shape"][0]:
            report.error(
                f"{label}: rank0 proof rows {total_rows} != file rows {meta['shape'][0]} "
                f"for {tag}"
            )
        if not _ranges_equal(combined_ranges, meta["ranges"]):
            report.error(f"{label}: rank0 proof ranges differ from {tag} file ranges")


def _read_proof_map(
    role_dir: str, rank: int, req_id: str, role: str
) -> dict[str, list[dict[str, Any]]] | None:
    path = os.path.join(role_dir, "proof", f"rank{rank}.jsonl")
    if not os.path.isfile(path):
        return None
    out: dict[str, list[dict[str, Any]]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if entry.get("request_id") != req_id or entry.get("role") != role:
                continue
            out.setdefault(str(entry.get("tag")), []).append(entry)
    return out


def _validate_partial_sidecars(
    manifest: dict[str, Any],
    req_dir: str,
    files_info: dict[str, Any],
    report: ValidationReport,
) -> None:
    partial_tags = manifest.get("partial_tags") or {}
    if not partial_tags:
        return
    label = f"{manifest.get('role')}/{manifest.get('request_id')}"
    spec = manifest.get("capture_spec") or {}
    if not spec.get("capture_partials"):
        return
    try:
        captured = _norm_ranges(manifest.get("captured_ranges", []))
    except ValueError:
        return
    proof = manifest.get("rank_proof") or {}
    tp_size = int(proof.get("tp_size", 1))
    rank0_proof = _read_proof_map(
        os.path.dirname(req_dir), 0, manifest["request_id"], manifest["role"]
    )
    for base, info in partial_tags.items():
        if not isinstance(info, dict):
            report.error(f"{label}: invalid partial_tags entry for {base}")
            continue
        if info.get("ranks") != list(range(tp_size)):
            report.error(
                f"{label}: partial {base} ranks {info.get('ranks')} != "
                f"{list(range(tp_size))}"
            )
        tag0 = f"partial.rank0.{base}"
        if tag0 not in files_info:
            report.error(f"{label}: missing rank0 partial file for {base}")
            continue
        shape0 = files_info[tag0]["shape"]
        if rank0_proof is not None and tag0 not in rank0_proof:
            report.error(f"{label}: missing rank0 proof for {tag0}")
        for rank in range(1, tp_size):
            tag = f"partial.rank{rank}.{base}"
            sidecar_path = os.path.join(req_dir, f"partial_rank{rank}.json")
            if not os.path.isfile(sidecar_path):
                report.error(
                    f"{label}: missing partial sidecar for rank{rank} ({sidecar_path})"
                )
                continue
            try:
                with open(sidecar_path, encoding="utf-8") as fh:
                    sidecar = json.load(fh)
            except Exception as exc:
                report.error(f"{label}: cannot read {sidecar_path}: {exc}")
                continue
            if (
                sidecar.get("request_id") != manifest["request_id"]
                or sidecar.get("role") != manifest["role"]
                or int(sidecar.get("rank", -1)) != rank
                or int(sidecar.get("tp_size", -1)) != tp_size
            ):
                report.error(f"{label}: sidecar rank{rank} identity mismatch")
            if sidecar.get("complete") is not True:
                report.error(f"{label}: sidecar rank{rank} not complete")
            sidecar_files = sidecar.get("files") or {}
            if tag not in sidecar_files:
                report.error(f"{label}: sidecar rank{rank} missing {tag}")
                continue
            meta = sidecar_files[tag]
            rel = str(meta.get("path", ""))
            if os.path.isabs(rel) or ".." in rel.split(os.sep):
                report.error(f"{label}: sidecar rank{rank} {tag} path escapes")
                continue
            abs_path = os.path.join(req_dir, rel)
            if not os.path.isfile(abs_path):
                report.error(f"{label}: sidecar rank{rank} file missing {rel}")
                continue
            dtype = meta.get("dtype")
            if dtype not in DTYPE_ITEMSIZE:
                report.error(f"{label}: sidecar rank{rank} {tag} dtype {dtype}")
                continue
            shape = meta.get("shape")
            if (
                not isinstance(shape, list)
                or not shape
                or any(not isinstance(d, int) or d < 0 for d in shape)
            ):
                report.error(f"{label}: sidecar rank{rank} {tag} bad shape")
                continue
            expected_size = 1
            for dim in shape:
                expected_size *= dim
            expected_size *= DTYPE_ITEMSIZE[dtype]
            actual_size = os.path.getsize(abs_path)
            if actual_size != expected_size:
                report.error(
                    f"{label}: sidecar rank{rank} {tag} size {actual_size} != "
                    f"{expected_size}"
                )
            if _sha256_file(abs_path) != meta.get("sha256"):
                report.error(f"{label}: sidecar rank{rank} {tag} sha256 mismatch")
            try:
                ranges = _norm_ranges(meta.get("token_ranges"))
            except ValueError as exc:
                report.error(f"{label}: sidecar rank{rank} {tag} ranges: {exc}")
                continue
            if sum(e - s for s, e in ranges) != shape[0]:
                report.error(f"{label}: sidecar rank{rank} {tag} rows mismatch")
            if not _ranges_equal(ranges, captured):
                report.error(
                    f"{label}: sidecar rank{rank} {tag} ranges != captured_ranges"
                )
            if len(shape) >= 2 and len(shape0) >= 2 and shape[1:] != shape0[1:]:
                report.error(
                    f"{label}: sidecar rank{rank} {tag} dims {shape[1:]} != "
                    f"rank0 {shape0[1:]}"
                )
            # Verify rank proof chunks partition the sidecar file bytes.
            proof_map = _read_proof_map(
                os.path.dirname(req_dir), rank, manifest["request_id"], manifest["role"]
            )
            if proof_map is None or tag not in proof_map:
                report.error(f"{label}: missing rank{rank} proof for {tag}")
                continue
            entries = proof_map[tag]
            data = open(abs_path, "rb").read()
            offset = 0
            chunk_ranges: list[tuple[int, int]] = []
            for entry in entries:
                if entry.get("dtype") != dtype:
                    report.error(f"{label}: rank{rank} proof {tag} dtype mismatch")
                es = entry.get("shape") or []
                if not es or es[1:] != shape[1:]:
                    report.error(f"{label}: rank{rank} proof {tag} shape mismatch")
                    continue
                try:
                    tr = _norm_ranges(entry.get("token_ranges"))
                except ValueError as exc:
                    report.error(f"{label}: rank{rank} proof {tag} ranges: {exc}")
                    continue
                chunk_ranges.extend(tr)
                chunk_rows = int(es[0])
                row_bytes = 1
                for dim in shape[1:]:
                    row_bytes *= dim
                row_bytes *= DTYPE_ITEMSIZE[dtype]
                chunk_bytes = chunk_rows * row_bytes
                chunk = data[offset : offset + chunk_bytes]
                offset += chunk_bytes
                if hashlib.sha256(chunk).hexdigest() != entry.get("sha256"):
                    report.error(
                        f"{label}: rank{rank} proof {tag} chunk sha256 mismatch"
                    )
            if offset != len(data):
                report.error(
                    f"{label}: rank{rank} proof {tag} chunks cover {offset} bytes "
                    f"!= file {len(data)}"
                )
            if not _ranges_equal(chunk_ranges, ranges):
                report.error(
                    f"{label}: rank{rank} proof {tag} chunks ranges != file ranges"
                )


def validate_capture_dir(
    capture_dir: str, *, require_complete: bool = True
) -> ValidationReport:
    report = ValidationReport()
    if not os.path.isdir(capture_dir):
        report.error(f"capture directory does not exist: {capture_dir}")
        return report

    # Failure/crash markers and pending markers.
    for root, dirs, files in os.walk(capture_dir):
        rel_root = os.path.relpath(root, capture_dir)
        depth = 0 if rel_root == "." else rel_root.count(os.sep) + 1
        for name in files:
            if name.startswith("FAILED_") or name.startswith("WRITER_CRASH"):
                msg = f"failure marker present: {os.path.join(rel_root, name)}"
                if require_complete:
                    report.error(msg)
                else:
                    report.warn(msg)
            if name == ".pending" and require_complete:
                report.error(
                    f"pending/crashed request marker: {os.path.join(rel_root, name)}"
                )
        if depth >= 3:
            dirs[:] = []

    # Discover manifests and request directories.
    manifest_paths: list[str] = []
    for role in sorted(os.listdir(capture_dir)):
        role_dir = os.path.join(capture_dir, role)
        if not os.path.isdir(role_dir) or role in ("proof",):
            continue
        for req_name in sorted(os.listdir(role_dir)):
            if req_name == "proof":
                continue
            req_dir = os.path.join(role_dir, req_name)
            if not os.path.isdir(req_dir):
                continue
            manifest_path = os.path.join(req_dir, "manifest.json")
            if os.path.isfile(manifest_path):
                manifest_paths.append(manifest_path)
            elif require_complete:
                report.error(f"request directory has no manifest: {req_dir}")

    index_path = os.path.join(capture_dir, "index.jsonl")
    index_entries: list[dict[str, Any]] = []
    if manifest_paths:
        if not os.path.isfile(index_path):
            report.error("index.jsonl missing")
        else:
            with open(index_path, encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    try:
                        index_entries.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        report.error(f"index.jsonl:{lineno}: {exc}")
    if require_complete and not manifest_paths:
        report.error("no manifests found in capture directory")

    indexed = {entry.get("manifest") for entry in index_entries}
    manifests_by_request: dict[str, list[tuple[dict[str, Any], str]]] = {}
    seen_manifest_paths: set[str] = set()
    for manifest_path in manifest_paths:
        rel_manifest = os.path.relpath(manifest_path, capture_dir)
        seen_manifest_paths.add(rel_manifest)
        if index_entries and rel_manifest not in indexed:
            report.error(f"manifest not present in index.jsonl: {rel_manifest}")
        try:
            with open(manifest_path, encoding="utf-8") as fh:
                manifest = json.load(fh)
        except Exception as exc:
            report.error(f"{manifest_path}: cannot read manifest: {exc}")
            continue
        report.manifests += 1
        label = f"{manifest.get('role')}/{manifest.get('request_id')}"
        missing = [f for f in REQUIRED_FIELDS if f not in manifest]
        if missing:
            report.error(f"{label}: missing manifest fields {missing}")
            continue
        if require_complete:
            if manifest.get("complete") is not True:
                report.error(
                    f"{label}: complete is not true (status={manifest.get('status')})"
                )
            if manifest.get("status") != "complete":
                report.error(f"{label}: status is {manifest.get('status')!r}")
            if manifest.get("finish_reason") not in NORMAL_FINISH:
                report.error(
                    f"{label}: finish_reason {manifest.get('finish_reason')!r} not normal"
                )
        if manifest.get("capture_policy") not in ("T0", "T1", "T2"):
            report.error(f"{label}: invalid capture_policy")
        try:
            processed = _norm_ranges(manifest.get("processed_ranges", []))
            captured = _norm_ranges(manifest.get("captured_ranges", []))
        except ValueError as exc:
            report.error(f"{label}: invalid token ranges: {exc}")
            processed = []
            captured = []
        dropped = _validate_policy_ranges(
            manifest,
            processed,
            captured,
            manifest.get("dropped_ranges", []),
            report,
        )
        _ = dropped
        expected_tags = _expected_tags(manifest, report.errors)
        req_dir = os.path.dirname(manifest_path)
        file_result = _validate_manifest_files(
            manifest, req_dir, report, captured, processed, expected_tags
        )
        report.bytes += file_result.get("size", 0)
        _validate_rank_proofs(
            manifest, req_dir, file_result.get("files", {}), report
        )
        _validate_partial_sidecars(
            manifest, req_dir, file_result.get("files", {}), report
        )
        manifests_by_request.setdefault(manifest["request_id"], []).append(
            (manifest, manifest_path)
        )
        if manifest.get("complete") is True:
            for entry in index_entries:
                if entry.get("manifest") == rel_manifest:
                    if entry.get("status") != "complete":
                        report.error(
                            f"{label}: index status {entry.get('status')!r} disagrees"
                        )
                    break

    for entry in index_entries:
        rel = entry.get("manifest")
        if rel is not None and rel not in seen_manifest_paths:
            report.error(f"index.jsonl references missing manifest: {rel}")

    for req_id, items in manifests_by_request.items():
        report.requests += 1
        _validate_request_join([m for m, _ in items], report)

    return report
