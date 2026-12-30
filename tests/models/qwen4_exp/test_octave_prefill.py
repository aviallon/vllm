# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Octave sparse prefill tier selection."""

import pytest

import vllm.envs as envs
from vllm.models.qwen4_exp.common.qsa import octave_single_int8_enabled


@pytest.mark.cpu_test
def test_octave_single_int8_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_QWEN4_OCTAVE_SINGLE_INT8", raising=False)
    envs.disable_envs_cache()
    try:
        assert envs.VLLM_QWEN4_OCTAVE_SINGLE_INT8 is False
        assert octave_single_int8_enabled(4096) is False
        assert octave_single_int8_enabled(129) is False
    finally:
        envs.disable_envs_cache()


@pytest.mark.cpu_test
def test_octave_single_int8_ab_switch_restores_prefill_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_QWEN4_OCTAVE_SINGLE_INT8", "1")
    envs.disable_envs_cache()
    try:
        assert envs.VLLM_QWEN4_OCTAVE_SINGLE_INT8 is True
        assert octave_single_int8_enabled(129) is True
        assert octave_single_int8_enabled(128) is False
        # Decode keeps the hi+lo path even when the A/B switch is on.
        assert octave_single_int8_enabled(1) is False
    finally:
        envs.disable_envs_cache()
