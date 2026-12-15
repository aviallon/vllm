# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The engine's output schema is positional, so its field order is a contract.

`EngineCoreOutput` is a msgspec `array_like` struct: a field's ordinal is its
wire position, and every reader decodes it by index (`rust/src/engine-core-client/
src/protocol/output.rs` does exactly that, and upstream's #56533 exists to let
such a reader tolerate fields *appended* to the end). Inserting a field in the
middle silently redefines every field after it: a first revision of this work put
`num_computed_tokens` and `num_cached_tokens` after `prefill_stats`, which is
where the Rust decoder reads `routed_experts` and `num_nans_in_logits: u32`, so
every engine output failed to decode and the Rust frontend died on the first
request. These two tests are the guard for both halves of that contract: the
order is pinned, and new fields ride at the end.
"""

import msgspec

from vllm.v1.engine import EngineCoreOutput

# Wire order. Extending this list at the end is the only allowed change; any
# other edit breaks positional readers.
WIRE_FIELDS = [
    "request_id",
    "new_token_ids",
    "new_logprobs",
    "new_prompt_logprobs_tensors",
    "pooling_output",
    "finish_reason",
    "stop_reason",
    "events",
    "kv_transfer_params",
    "ec_transfer_params",
    "trace_headers",
    "prefill_stats",
    "routed_experts",
    "num_nans_in_logits",
    "mm_cache_miss_hashes",
    "new_sampling_mask",
    "spec_decode_metrics",
    "prompt_token_id_logprobs",
    "error",
    "watermarking",
    "num_computed_tokens",
    "num_cached_tokens",
]


def test_engine_core_output_fields_only_grow_at_the_end():
    assert list(EngineCoreOutput.__struct_fields__) == WIRE_FIELDS


def test_progress_fields_are_the_last_slots_on_the_wire():
    output = EngineCoreOutput(
        request_id="req-1",
        new_token_ids=[7],
        num_computed_tokens=1024,
        num_cached_tokens=512,
    )
    encoded = msgspec.msgpack.decode(msgspec.msgpack.encode(output))
    assert len(encoded) == len(WIRE_FIELDS)
    assert encoded[-2:] == [1024, 512]
    # Unset progress is nil in those two slots, not a shifted payload.
    default = msgspec.msgpack.decode(
        msgspec.msgpack.encode(EngineCoreOutput(request_id="req-2", new_token_ids=[8]))
    )
    assert default[-2:] == [None, None]
