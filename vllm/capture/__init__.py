# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in capture of hidden states, router routing and top-k logits.

Activated only when ``VLLM_CAPTURE_DIR`` is set.  When it is absent every
hook is a single ``None`` check and no tensor is cloned, copied or written.

Preconditions enforced fail-loud at startup: ``enforce_eager`` (or compilation
mode NONE and cudagraph_mode NONE), prefix caching disabled, no speculative
decoding/MTP, and no batch-sharded sampling.  Capture is a debug facility; the
weight-0 slot's performance is not measured with capture enabled.  On slot B,
indexing against the real ``GPUInputBatch`` (query_start_loc/num_computed_tokens/
padding) is a mandatory smoke test before trusting a manifest.

Environment variables
---------------------
``VLLM_CAPTURE_DIR``
    Root directory of a capture run.  Unset/empty disables capture.
``VLLM_CAPTURE_SPEC``
    JSON object (inline or path to a JSON file) configuring the capture:
    ``policy`` (``T0``/``T1``/``T2``), ``layers`` (``"all"`` or list),
    ``tags`` (``"all"`` or list), ``top_k``, ``disk_budget_bytes``,
    ``max_queue_items``/``max_queue_bytes`` (bounded host queue, fail-loud
    backpressure), ``max_tokens_per_request``, ``t1`` settings
    (``tail``/``head``/``max_output_tokens``/``keep_ranges``), ``filter``
    (``request_ids``/``request_regex``/``adapter``/``max_requests``),
    ``role`` (``auto``/``prefill``/``decode``) and ``capture_partials``.
``VLLM_CAPTURE_ROLE``
    Overrides the P/D role label (``prefill``/``decode``); ``auto`` derives
    the role from the token index relative to the prompt length.

Layout of a capture run::

    <capture_dir>/index.jsonl
    <capture_dir>/<role>/<request_id>/manifest.json
    <capture_dir>/<role>/<request_id>/<tag>.bf16        # or .f32/.i32
    <capture_dir>/<role>/proof/rank<r>.jsonl
    <capture_dir>/<role>/FAILED_<STATUS>.json           # on failure
"""

from vllm.capture.config import (
    CaptureConfig,
    capture_config_from_env,
    validate_capture_startup,
)
from vllm.capture.runtime import (
    CaptureRuntime,
    capture_begin_step,
    capture_emit,
    capture_enabled,
    capture_end_step,
    capture_exclude,
    capture_finish_requests,
    capture_logits,
    capture_record_sampled,
    get_capture_runtime,
    init_capture,
    reset_capture_for_tests,
    shutdown_capture,
)

__all__ = [
    "CaptureConfig",
    "CaptureRuntime",
    "capture_config_from_env",
    "capture_begin_step",
    "capture_emit",
    "capture_enabled",
    "capture_end_step",
    "capture_exclude",
    "capture_finish_requests",
    "capture_logits",
    "capture_record_sampled",
    "get_capture_runtime",
    "init_capture",
    "reset_capture_for_tests",
    "shutdown_capture",
    "validate_capture_startup",
]
