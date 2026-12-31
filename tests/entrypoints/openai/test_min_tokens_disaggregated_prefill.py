# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""``min_tokens`` on the prefill leg of a disaggregated P/D request.

A P/D router rewrites the client's request into a prefill leg carrying
``do_remote_decode`` and ``max_tokens: 1`` (the engine only populates the KV
cache; its sampled token is discarded) while forwarding the client's
``min_tokens`` untouched. That pair is unsatisfiable, ``SamplingParams``
rejects the prefill request, the KV is never published and the decode leg hangs
until the connector times out (``Timeout waiting for P side ready``).

llm-d's NIXL connector pins ``min_tokens`` to 1 on the prefill leg for exactly
this reason; its Mooncake connector does not. These tests pin the invariant on
the vLLM side, so the server no longer depends on every router getting it right.
"""

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
)
from vllm.exceptions import VLLMValidationError

PREFILL_KV_PARAMS = {
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "transfer_id": "xfer-1",
}

DECODE_KV_PARAMS = {
    "do_remote_decode": False,
    "do_remote_prefill": True,
    "transfer_id": "xfer-1",
    "remote_engine_id": "engine-0",
    "remote_bootstrap_addr": "10.42.0.199:8998",
}


def make_chat_request(**kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        **kwargs,
    )


def make_completion_request(**kwargs) -> CompletionRequest:
    return CompletionRequest(model="test-model", prompt="hello", **kwargs)


class TestPrefillLegIgnoresClientMinTokens:
    """The prefill leg generates one token, so min_tokens cannot apply to it."""

    def test_chat_prefill_leg_accepts_min_tokens_above_max_tokens(self):
        """min_tokens=8 with the router's max_tokens=1 must not be rejected."""
        request = make_chat_request(min_tokens=8, kv_transfer_params=PREFILL_KV_PARAMS)

        sampling_params = request.to_sampling_params(
            max_tokens=1, default_sampling_params={}
        )

        assert sampling_params.min_tokens == 0
        assert sampling_params.max_tokens == 1

    def test_completion_prefill_leg_accepts_min_tokens_above_max_tokens(self):
        request = make_completion_request(
            min_tokens=2048, kv_transfer_params=PREFILL_KV_PARAMS
        )

        sampling_params = request.to_sampling_params(
            max_tokens=1, default_sampling_params={}
        )

        assert sampling_params.min_tokens == 0
        assert sampling_params.max_tokens == 1

    def test_prefill_leg_notes_transfer_id(self):
        """The neutralisation must not disturb the handoff it belongs to."""
        request = make_chat_request(min_tokens=8, kv_transfer_params=PREFILL_KV_PARAMS)

        sampling_params = request.to_sampling_params(
            max_tokens=1, default_sampling_params={}
        )

        assert sampling_params.extra_args["kv_transfer_params"] == PREFILL_KV_PARAMS


class TestDecodeLegKeepsClientMinTokens:
    """The decode leg is what the client is waiting on; it keeps min_tokens."""

    def test_chat_decode_leg_keeps_min_tokens(self):
        request = make_chat_request(
            min_tokens=8, max_tokens=64, kv_transfer_params=DECODE_KV_PARAMS
        )

        sampling_params = request.to_sampling_params(
            max_tokens=64, default_sampling_params={}
        )

        assert sampling_params.min_tokens == 8
        assert sampling_params.max_tokens == 64

    def test_completion_decode_leg_keeps_min_tokens(self):
        request = make_completion_request(
            min_tokens=2048, max_tokens=2048, kv_transfer_params=DECODE_KV_PARAMS
        )

        sampling_params = request.to_sampling_params(
            max_tokens=2048, default_sampling_params={}
        )

        assert sampling_params.min_tokens == 2048

    def test_no_kv_transfer_params_keeps_min_tokens(self):
        """A plain request is untouched by this rule."""
        request = make_chat_request(min_tokens=8, max_tokens=64)

        sampling_params = request.to_sampling_params(
            max_tokens=64, default_sampling_params={}
        )

        assert sampling_params.min_tokens == 8


class TestClientGuardIsNotWeakened:
    """min_tokens > max_tokens is still a client error outside the prefill leg."""

    def test_plain_request_with_min_tokens_above_max_tokens_is_rejected(self):
        request = make_chat_request(min_tokens=8)

        with pytest.raises(
            VLLMValidationError, match="min_tokens must be less than or equal"
        ):
            request.to_sampling_params(max_tokens=1, default_sampling_params={})

    def test_decode_leg_with_min_tokens_above_max_tokens_is_rejected(self):
        request = make_chat_request(
            min_tokens=8, max_tokens=1, kv_transfer_params=DECODE_KV_PARAMS
        )

        with pytest.raises(
            VLLMValidationError, match="min_tokens must be less than or equal"
        ):
            request.to_sampling_params(max_tokens=1, default_sampling_params={})
