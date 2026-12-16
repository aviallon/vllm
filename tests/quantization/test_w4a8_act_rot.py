# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The activation-rotation contract of a ConvRot-like W4A8 checkpoint.

The failure mode this guards is not a crash: rotated expert weights served with
an unrotated activation produce plausible-looking garbage, and so does the
reverse. Every inconsistency therefore has to throw at load, and the checks
below are the ones that would otherwise be silent.
"""

import pytest

from vllm.model_executor.layers.fused_moe.experts import w4a8_act_rot as act_rot

SIGNS = "80000000" * 4  # one sign per word, easy to reason about


@pytest.fixture(autouse=True)
def _clean_module_state(monkeypatch):
    act_rot._reset_for_tests()
    monkeypatch.delenv("VLLM_W4A8_ACT_ROT", raising=False)
    yield
    act_rot._reset_for_tests()


def _cfg(signs=SIGNS, block=128):
    return {"quant_method": "compressed-tensors",
            "act_rotation": {"block": block, "signs": signs}}


def _record(signs=SIGNS, block=128):
    """The `act_rotation` RECORD, which is what `parse_act_rotation` takes.

    `configure()` takes the quantization config and resolves the record out of
    it itself; the two levels are distinct on purpose, and the tests below were
    passing the config to the record-level parser (four failures this file had
    never been run against -- found by the release pipeline on 2026-12-16).
    """
    return _cfg(signs=signs, block=block)["act_rotation"]


def test_no_record_means_no_rotation():
    assert act_rot.parse_act_rotation(None) is None
    assert act_rot.parse_act_rotation({}) is None
    act_rot.configure({"quant_method": "compressed-tensors"})
    assert act_rot.current() is None


def test_signs_are_decoded_bit_for_bit():
    rot = act_rot.parse_act_rotation(_record())
    assert rot is not None and rot.block == 128
    # 0x80000000 four times = bit 31 of each word = columns 31, 63, 95, 127
    bits = sum(w << (32 * i) for i, w in enumerate(rot.signs))
    assert bits == sum(1 << (31 + 32 * i) for i in range(4))


def test_int32_words_are_signed_for_torch():
    """torch has no uint32 op schema: 0x80000000 must arrive as -2**31."""
    rot = act_rot.parse_act_rotation(_record())
    words = rot.as_int32
    assert all(-(1 << 31) <= w < (1 << 31) for w in words)
    # SIGNS is `80000000` four times, i.e. one set bit per word: EVERY word has
    # its top bit set, so every word must arrive as -2**31. (This used to assert
    # the last three words were 0, which is not what that sign pattern means.)
    assert words == [-(1 << 31)] * 4


def test_signs_tensor_is_cached_per_device():
    act_rot.configure(_cfg())
    a = act_rot.signs_tensor("cpu")
    b = act_rot.signs_tensor("cpu")
    assert a is b and str(a.dtype) == "torch.int32" and a.numel() == 4


def test_rotated_checkpoint_with_rotation_disabled_throws(monkeypatch):
    """Serving rotated weights unrotated is silently wrong: refuse."""
    monkeypatch.setenv("VLLM_W4A8_ACT_ROT", "0")
    with pytest.raises(ValueError, match="ARE rotated"):
        act_rot.configure(_cfg())


def test_unrotated_checkpoint_with_rotation_forced_throws(monkeypatch):
    monkeypatch.setenv("VLLM_W4A8_ACT_ROT", "1")
    with pytest.raises(ValueError, match="declares none"):
        act_rot.configure({"quant_method": "compressed-tensors"})


def test_unknown_block_size_throws():
    with pytest.raises(ValueError, match="block"):
        act_rot.parse_act_rotation(_record(block=64))


@pytest.mark.parametrize("signs", ["", "zz", SIGNS[:-1], SIGNS + "0", 17, None])
def test_malformed_signs_throw(signs):
    with pytest.raises(ValueError):
        act_rot.parse_act_rotation({"block": 128, "signs": signs})


def test_env_switch_rejects_a_non_switch(monkeypatch):
    monkeypatch.setenv("VLLM_W4A8_ACT_ROT", "yes")
    with pytest.raises(ValueError, match="not a switch"):
        act_rot.configure(_cfg())


def test_an_unconfigured_process_refuses_to_answer():
    """None is the right answer for an unrotated checkpoint and the WRONG one for
    a rotated one, and the op cannot tell them apart: a process that never
    resolved the record must raise instead of returning None.

    Measured 2026-12-16: the tensor-parallel workers under `spawn` rebuilt the
    quant config instead of parsing it, so they never ran `from_config`'s
    resolution; they passed `rot=None` to a kernel whose weights WERE rotated and
    the model answered `A1 A1 A1 ...` with no error anywhere.
    """
    act_rot._reset_for_tests()
    with pytest.raises(RuntimeError, match="never configured"):
        act_rot.signs_tensor("cpu")


def test_reconfiguring_the_same_checkpoint_keeps_the_cached_tensor():
    """`get_quant_method` configures once per layer (40 of them): a second call
    with the same record must not rebuild -- or drop -- the device tensor."""
    act_rot.configure(_cfg())
    first = act_rot.signs_tensor("cpu")
    act_rot.configure(_cfg())
    assert act_rot.signs_tensor("cpu") is first
    # a different checkpoint does replace it
    act_rot.configure(_cfg(signs="0" * 32))
    assert act_rot.signs_tensor("cpu") is not first


def test_configure_is_idempotent_and_reports():
    assert act_rot.configure(_cfg()) is not None
    assert act_rot.activated() and act_rot.current() is not None
    # a second engine with a plain checkpoint clears it again
    assert act_rot.configure({"quant_method": "compressed-tensors"}) is None
    assert act_rot.current() is None
