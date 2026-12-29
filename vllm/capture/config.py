# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Environment/spec parsing and validation for hidden-state capture."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

GIB = 1 << 30

MODEL_TAGS = ("embed_out", "multi_hidden", "sample_hidden_states")
LAYER_TAGS = (
    "multi_hidden",
    "attn_in",
    "attn_out",
    "mlp_in",
    "mlp_out",
    "injection",
    "lowrank",
    "router",
)
KNOWN_TAGS = frozenset((*MODEL_TAGS, *LAYER_TAGS))
DEFAULT_T1_LAYERS = (0, 10, 20, 30, 39)
DEFAULT_T1_TAGS = ("multi_hidden", "sample_hidden_states", "mlp_in", "router")
DEFAULT_T2_TAGS = (*MODEL_TAGS, *LAYER_TAGS)
POLICIES = ("T0", "T1", "T2")
ROLES = ("auto", "prefill", "decode")


@dataclass(frozen=True)
class CaptureConfig:
    capture_dir: str
    policy: str = "T1"
    layers: tuple[int, ...] | None = None  # None means all layers
    tags: frozenset[str] = frozenset(DEFAULT_T1_TAGS)
    top_k: int = 20
    disk_budget_bytes: int = 50 * GIB
    max_queue_items: int = 2048
    max_queue_bytes: int = 256 * (1 << 20)
    max_tokens_per_request: int = 8192
    t1_tail: int = 96
    t1_head: int = 0
    t1_max_output_tokens: int = 512
    keep_ranges: tuple[tuple[int, int], ...] = ()
    request_keep_ranges: tuple[
        tuple[str, tuple[tuple[int, int], ...]], ...
    ] = ()
    request_id_regex: str | None = None
    request_ids: frozenset[str] | None = None
    adapter_filter: str | None = None
    max_requests: int | None = None
    role: str = "auto"
    capture_partials: bool = False
    spec_raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.capture_dir:
            raise ValueError("capture_dir must not be empty")
        if self.policy not in POLICIES:
            raise ValueError(f"unknown capture policy {self.policy!r}")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.disk_budget_bytes < 1:
            raise ValueError("disk_budget_bytes must be >= 1")
        if self.max_queue_items < 1:
            raise ValueError("max_queue_items must be >= 1")
        if self.max_queue_bytes < 1:
            raise ValueError("max_queue_bytes must be >= 1")
        if self.max_tokens_per_request < 1:
            raise ValueError("max_tokens_per_request must be >= 1")
        if self.role not in ROLES:
            raise ValueError(f"unknown capture role {self.role!r}")
        if self.layers is not None and any(layer < 0 for layer in self.layers):
            raise ValueError("layers must be non-negative")
        unknown = set(self.tags) - KNOWN_TAGS
        if unknown:
            raise ValueError(f"unknown capture tags: {sorted(unknown)}")
        if self.request_id_regex is not None:
            re.compile(self.request_id_regex)
        if self.max_requests is not None and self.max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        for start, end in self.keep_ranges:
            if start < 0 or end < start:
                raise ValueError(f"invalid keep range [{start}, {end})")
        for pattern, ranges in self.request_keep_ranges:
            re.compile(pattern)
            for start, end in ranges:
                if start < 0 or end < start:
                    raise ValueError(
                        f"invalid keep range [{start}, {end}) for {pattern!r}"
                    )

    def layer_selected(self, layer: int) -> bool:
        return self.layers is None or layer in self.layers

    def matches_request(self, request_id: str, adapter: str | None) -> bool:
        if self.request_ids is not None and request_id not in self.request_ids:
            return False
        if self.request_id_regex is not None and not re.search(
            self.request_id_regex, request_id
        ):
            return False
        if self.adapter_filter is not None and adapter != self.adapter_filter:
            return False
        return True

    def tag_selected(self, full_tag: str, layer: int | None = None) -> bool:
        base = full_tag
        if full_tag.startswith("layers."):
            rest = full_tag.split(".", 2)
            if len(rest) != 3:
                return False
            if layer is None:
                try:
                    layer = int(rest[1])
                except ValueError:
                    return False
            if not self.layer_selected(layer):
                return False
            suffix = rest[2]
            base = _layer_suffix_to_tag(suffix)
        return base in self.tags

    def in_keep_ranges(self, token_index: int) -> bool:
        return any(start <= token_index < end for start, end in self.keep_ranges)

    def keep_ranges_for(self, request_id: str) -> tuple[tuple[int, int], ...]:
        for pattern, ranges in self.request_keep_ranges:
            if pattern == request_id or re.fullmatch(pattern, request_id):
                return ranges
        return ()

    def token_policy(
        self, token_index: int, prompt_len: int
    ) -> tuple[bool, str | None, str | None]:
        """Return ``(keep, dropped_reason, failure_reason)`` for one token.

        ``failure_reason`` is set when the policy cannot capture the request
        without truncating it (e.g. T2 over the per-request token cap).
        """
        if self.policy == "T0":
            return False, None, None
        if self.policy == "T2":
            if token_index >= self.max_tokens_per_request:
                return False, None, "FAILED_BUDGET"
            return True, None, None
        # T1
        if self.in_keep_ranges(token_index):
            return True, None, None
        if token_index < prompt_len:
            keep = token_index < self.t1_head or (
                token_index >= max(0, prompt_len - self.t1_tail)
            )
        else:
            keep = (token_index - prompt_len) < self.t1_max_output_tokens
        return (True, None, None) if keep else (False, "policy_T1_window", None)


def _layer_suffix_to_tag(suffix: str) -> str:
    if suffix in ("attn_hc.lowrank", "mlp_hc.lowrank", "final_hc.lowrank"):
        return "lowrank"
    if suffix in ("attn_hc.injection", "mlp_hc.injection"):
        return "injection"
    if suffix in ("router.topk_ids", "router.topk_weights"):
        return "router"
    return suffix


def _as_tags(value: Any, default: tuple[str, ...]) -> frozenset[str]:
    if value is None:
        return frozenset(default)
    if isinstance(value, str):
        if value == "all":
            return frozenset(KNOWN_TAGS)
        value = [v.strip() for v in value.split(",") if v.strip()]
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"tags must be 'all' or a list, got {type(value).__name__}")
    return frozenset(str(v) for v in value)


def _as_layers(value: Any, policy: str) -> tuple[int, ...] | None:
    if value is None:
        if policy == "T1":
            return DEFAULT_T1_LAYERS
        if policy == "T0":
            return ()
        return None
    if isinstance(value, str):
        if value == "all":
            return None
        value = [v.strip() for v in value.split(",") if v.strip()]
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"layers must be 'all' or a list, got {type(value).__name__}")
    return tuple(int(v) for v in value)


def _as_ranges(value: Any) -> tuple[tuple[int, int], ...]:
    if value is None:
        return ()
    ranges: list[tuple[int, int]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"keep range must be [start, end], got {item!r}")
        ranges.append((int(item[0]), int(item[1])))
    return tuple(ranges)


def parse_capture_spec(raw: dict[str, Any], capture_dir: str) -> CaptureConfig:
    policy = str(raw.get("policy", "T1")).upper()
    t1 = dict(raw.get("t1") or {})
    filt = dict(raw.get("filter") or {})

    tags_raw = raw.get("tags")
    if tags_raw is None:
        if policy == "T0":
            tags_raw = []
        elif policy == "T2":
            tags_raw = list(DEFAULT_T2_TAGS)
        else:
            tags_raw = list(DEFAULT_T1_TAGS)

    layers_raw = raw.get("layers")
    if policy == "T0" and layers_raw is None:
        layers = ()
    else:
        layers = _as_layers(layers_raw, policy)

    keep_ranges = _as_ranges(raw.get("keep_ranges", t1.get("keep_ranges")))
    request_keep_raw = raw.get("request_keep_ranges")
    request_keep: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    if request_keep_raw is not None:
        if isinstance(request_keep_raw, dict):
            items = request_keep_raw.items()
        else:
            items = ((str(item[0]), item[1]) for item in request_keep_raw)
        for pattern, ranges in items:
            request_keep.append((str(pattern), _as_ranges(ranges)))

    regex = filt.get("request_regex", raw.get("request_regex"))
    request_ids = filt.get("request_ids", raw.get("request_ids"))
    if isinstance(request_ids, str):
        request_ids = [request_ids]
    if request_ids is not None:
        request_ids = frozenset(str(v) for v in request_ids)

    max_requests = filt.get("max_requests", raw.get("max_requests"))
    adapter = filt.get("adapter", raw.get("adapter"))
    top_k = raw.get("top_k", raw.get("logits_top_k", 20))

    return CaptureConfig(
        capture_dir=capture_dir,
        policy=policy,
        layers=layers,
        tags=_as_tags(
            tags_raw,
            DEFAULT_T1_TAGS
            if policy == "T1"
            else (DEFAULT_T2_TAGS if policy == "T2" else ()),
        ),
        top_k=int(top_k),
        disk_budget_bytes=int(raw.get("disk_budget_bytes", 50 * GIB)),
        max_queue_items=int(raw.get("max_queue_items", 2048)),
        max_queue_bytes=int(
            raw.get("max_queue_bytes", 256 * (1 << 20))
        ),
        max_tokens_per_request=int(
            raw.get(
                "max_tokens_per_request",
                raw.get("t2_max_tokens", 8192),
            )
        ),
        t1_tail=int(t1.get("tail", raw.get("t1_tail", 96))),
        t1_head=int(t1.get("head", raw.get("t1_head", 0))),
        t1_max_output_tokens=int(
            t1.get("max_output_tokens", raw.get("t1_max_output_tokens", 512))
        ),
        keep_ranges=keep_ranges,
        request_keep_ranges=tuple(request_keep),
        request_id_regex=None if regex is None else str(regex),
        request_ids=request_ids,
        adapter_filter=None if adapter is None else str(adapter),
        max_requests=None if max_requests is None else int(max_requests),
        role=str(raw.get("role", "auto")).lower(),
        capture_partials=bool(raw.get("capture_partials", False)),
        spec_raw=dict(raw),
    )


def _load_spec(raw_value: str | None) -> dict[str, Any]:
    if raw_value is None or not raw_value.strip():
        return {}
    text = raw_value.strip()
    if not text.startswith("{"):
        if os.path.isfile(text):
            with open(text, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if not isinstance(loaded, dict):
                raise ValueError("VLLM_CAPTURE_SPEC file must hold a JSON object")
            return loaded
        raise ValueError(
            "VLLM_CAPTURE_SPEC must be a JSON object or a path to a JSON file"
        )
    loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError("VLLM_CAPTURE_SPEC must hold a JSON object")
    return loaded


def capture_env_enabled() -> bool:
    return bool(os.environ.get("VLLM_CAPTURE_DIR", "").strip())


def capture_config_from_env() -> CaptureConfig | None:
    capture_dir = os.environ.get("VLLM_CAPTURE_DIR", "").strip()
    if not capture_dir:
        return None
    spec = _load_spec(os.environ.get("VLLM_CAPTURE_SPEC"))
    role_override = os.environ.get("VLLM_CAPTURE_ROLE", "").strip().lower()
    if role_override:
        spec["role"] = role_override
    return parse_capture_spec(spec, capture_dir)


def validate_capture_startup(vllm_config: Any) -> CaptureConfig | None:
    """Refuse capture with active CUDA/HIP graphs or unsupported modes.

    Python forward hooks do not run on graph replay, so a graph-enabled engine
    would silently produce an empty/incomplete capture.  Capture therefore
    requires eager execution (``enforce_eager`` or ``cudagraph_mode=NONE``).
    """
    cfg = capture_config_from_env()
    if cfg is None:
        return None

    model_config = getattr(vllm_config, "model_config", None)
    compilation_config = getattr(vllm_config, "compilation_config", None)
    enforce_eager = bool(getattr(model_config, "enforce_eager", False))
    cudagraph_mode = getattr(compilation_config, "cudagraph_mode", None)
    mode_name = getattr(cudagraph_mode, "name", str(cudagraph_mode))
    compile_mode = getattr(compilation_config, "mode", None)
    compile_mode_name = getattr(compile_mode, "name", str(compile_mode))

    cache_config = getattr(vllm_config, "cache_config", None)
    if getattr(cache_config, "enable_prefix_caching", False):
        raise RuntimeError(
            "VLLM_CAPTURE_DIR is set but prefix caching is enabled; cached "
            "tokens are never processed by the model and would create gaps in "
            "captured token ranges. Start the engine with "
            "--no-enable-prefix-caching."
        )
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is not None:
        raise RuntimeError(
            "VLLM_CAPTURE_DIR is set but speculative decoding/MTP is enabled; "
            "multi-token logits/sampled-token mapping is not supported by "
            "capture. Disable speculative_config for capture runs."
        )
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel_config, "enable_batch_sharded_sampling", False):
        raise RuntimeError(
            "VLLM_CAPTURE_DIR is set but batch-sharded sampling is enabled; "
            "it bypasses compute_logits and top-k capture. Disable "
            "enable_batch_sharded_sampling for capture runs."
        )
    if not enforce_eager and (
        mode_name != "NONE" or compile_mode_name != "NONE"
    ):
        raise RuntimeError(
            "VLLM_CAPTURE_DIR is set but CUDA/HIP graphs or torch.compile are "
            f"active (enforce_eager={enforce_eager}, "
            f"cudagraph_mode={mode_name}, compilation_mode={compile_mode_name}). "
            "Capture hooks cannot observe graph replay and must not fall into "
            "Dynamo; start the engine with --enforce-eager (or explicitly set "
            "compilation mode NONE and cudagraph_mode NONE)."
        )
    return cfg


def assert_capture_eager(cudagraph_mode: Any) -> None:
    """Second fail-loud gate once the final graph mode is resolved."""
    cfg = capture_config_from_env()
    if cfg is None:
        return
    mode_name = getattr(cudagraph_mode, "name", str(cudagraph_mode))
    if mode_name != "NONE":
        raise RuntimeError(
            "VLLM_CAPTURE_DIR is set but the resolved cudagraph_mode is "
            f"{mode_name}; capture requires NONE (--enforce-eager)."
        )
