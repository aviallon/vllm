# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Activation rotation for a ConvRot-like (QuaRot-style) W4A8 checkpoint.

A checkpoint can be quantised with the routed experts' weights multiplied by a
block-diagonal signed Hadamard ``R = blockdiag(H * signs) / sqrt(128)`` on the
weight scale group (128), i.e. ``W_q = quant(W @ R)``. Serving it requires the
*same* rotation on the activation — ``(x R)(W R)^T = x W^T`` — which the gfx90a
kernel applies in-register inside its per-token quantizer (no extra launch; see
``moe_quant_row`` in ``csrc/rocm/moe_w4a8_gfx90a_kernel.hip``).

Where the metadata lives
------------------------
``quantization_config["act_rotation"]`` in the checkpoint's ``config.json``::

    "act_rotation": {"block": 128, "signs": "<32 hex chars, 128 sign bits>"}

That dict is the one ``QuantizationConfig.from_config`` already receives, so the
engine can see the rotation without a model path. The converter that writes the
checkpoint (``dev/qwen4/quantize_experts.py``) writes the same record, plus a
fuller one, into ``quant_extra.json``.

Fail loud, never silently wrong
-------------------------------
An unrotated activation against rotated weights produces plausible-looking
garbage (no shape error, no NaN), and so does the reverse. Every inconsistency
therefore raises at model load:

* rotated checkpoint, rotation switched off by ``VLLM_W4A8_ACT_ROT=0`` -> raise;
* ``VLLM_W4A8_ACT_ROT=1`` on a checkpoint without the record -> raise;
* any block size other than 128, or a malformed ``signs`` string -> raise.

``VLLM_W4A8_ACT_ROT=1`` exists for the A/B arm (same checkpoint, rotation forced
on/off): it can only ever *contradict* the checkpoint, never silently repair it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# The weight scale group the rotation is built on (the converter's block).
ACT_ROT_BLOCK = 128
_SIGN_HEX_CHARS = ACT_ROT_BLOCK // 4  # one hex digit per 4 sign bits
_ENV = "VLLM_W4A8_ACT_ROT"


@dataclass(frozen=True)
class ActRotation:
    """The validated activation rotation of a checkpoint."""

    block: int
    signs: tuple[int, int, int, int]  # 4 x uint32, bit k = sign of column k

    @property
    def as_int32(self) -> list[int]:
        """The 4 words as *signed* int32 (torch has no uint32 op schema)."""
        return [w - (1 << 32) if w >= (1 << 31) else w for w in self.signs]


def _env_switch() -> bool | None:
    raw = os.environ.get(_ENV)
    if raw is None or raw == "":
        return None
    if raw in ("1", "true", "True"):
        return True
    if raw in ("0", "false", "False"):
        return False
    raise ValueError(
        f"{_ENV}={raw!r} is not a switch: use 1 (force on) or 0 (force off)."
    )


def parse_act_rotation(record: object) -> ActRotation | None:
    """Validate one ``act_rotation`` record -> ActRotation | None.

    ``None`` or an empty record means "this checkpoint is not rotated".
    """
    if record is None:
        return None
    if not isinstance(record, dict):
        raise ValueError(
            f"quantization_config.act_rotation must be an object, got {type(record)}"
        )
    if not record:
        return None
    block = record.get("block")
    if block != ACT_ROT_BLOCK:
        raise ValueError(
            f"act_rotation.block={block!r} is not supported: the fused kernel "
            f"rotates {ACT_ROT_BLOCK}-element blocks (one weight scale group)."
        )
    signs_hex = record.get("signs")
    if not isinstance(signs_hex, str) or len(signs_hex) != _SIGN_HEX_CHARS:
        raise ValueError(
            "act_rotation.signs must be a "
            f"{_SIGN_HEX_CHARS}-hex-digit string ({ACT_ROT_BLOCK} sign bits), "
            f"got {signs_hex!r}"
        )
    try:
        bits = int(signs_hex, 16)
    except ValueError as exc:  # non-hex character
        raise ValueError(f"act_rotation.signs={signs_hex!r} is not hex") from exc
    signs = (
        bits & 0xFFFFFFFF,
        (bits >> 32) & 0xFFFFFFFF,
        (bits >> 64) & 0xFFFFFFFF,
        (bits >> 96) & 0xFFFFFFFF,
    )
    return ActRotation(block=ACT_ROT_BLOCK, signs=signs)


def resolve(quantization_config: dict | None) -> ActRotation | None:
    """Decide the rotation for a checkpoint, honouring the A/B switch.

    Raises on any inconsistency between the checkpoint and the environment.
    """
    record = None
    if isinstance(quantization_config, dict):
        record = quantization_config.get("act_rotation")
    rotation = parse_act_rotation(record)
    forced = _env_switch()
    if forced is True and rotation is None:
        raise ValueError(
            f"{_ENV}=1 asks for the activation rotation, but this checkpoint "
            "declares none (quantization_config.act_rotation is absent): its "
            "routed-expert weights are NOT rotated, so rotating the activation "
            "would silently compute the wrong product."
        )
    if forced is False and rotation is not None:
        raise ValueError(
            f"{_ENV}=0 disables the activation rotation, but this checkpoint "
            "declares one (block "
            f"{rotation.block}): its routed-expert weights ARE rotated, so "
            "serving it unrotated would silently compute the wrong product."
        )
    return rotation


# --------------------------------------------------------------- model scope
#
# The rotation is a property of the CHECKPOINT, not of a layer, and one engine
# serves one checkpoint: it is resolved once, when the quantization config is
# parsed, and every W4A8 MoE layer of that model reads the same value. Keeping
# it module-level is what lets the exemption-free plumbing stay in the two
# places that already handle the quant config (CompressedTensorsConfig.from_config
# and the experts' apply) instead of being threaded through the oracle, the
# method and the layer.
_ACTIVE: ActRotation | None = None
_CONFIGURED = False
# One device tensor per device: the op wants 4 int32 words, and rebuilding (and
# re-uploading) them on every MoE layer call would be a per-step H2D copy for a
# constant. The value never changes for a given engine.
_TENSORS: dict[str, torch.Tensor] = {}


def configure(quantization_config: dict | None) -> ActRotation | None:
    """Resolve the checkpoint's rotation once, in the process that serves it.

    Called twice on purpose: `from_config` runs where the quant config is
    PARSED (the engine's main process), and `get_quant_method` runs in every
    process that CONSTRUCTS a layer -- the tensor-parallel workers under
    `spawn` rebuild the config object instead of parsing it, so the first call
    never reaches them. Measured 2026-12-16: without the second one the workers
    served rotated weights with an unrotated activation, and the model answered
    plausible-looking garbage (`A1 A1 A1 ...`) with no error anywhere.
    """
    global _ACTIVE, _CONFIGURED
    rotation = resolve(quantization_config)
    if _CONFIGURED and rotation == _ACTIVE:
        return _ACTIVE                      # same checkpoint, keep the cached tensor
    _ACTIVE = rotation
    _CONFIGURED = True
    _TENSORS.clear()
    if _ACTIVE is not None:
        logger.info(
            "W4A8 act rotation: fused %d-point block Hadamard enabled for the "
            "routed experts (checkpoint declares it)",
            _ACTIVE.block,
        )
    return _ACTIVE


def activated() -> bool:
    return _CONFIGURED


def current() -> ActRotation | None:
    return _ACTIVE


def signs_tensor(device: torch.device | str) -> torch.Tensor | None:
    """The kernel's ``rot_signs`` argument, or None when nothing is rotated.

    An UNCONFIGURED process raises instead of returning None: None is the
    correct answer for an unrotated checkpoint and the silent-garbage answer
    for a rotated one, and the op cannot tell them apart.
    """
    if not _CONFIGURED:
        raise RuntimeError(
            "w4a8_act_rot was never configured in this process, so the "
            "checkpoint's act rotation is unknown here. Serving a rotated "
            "checkpoint from it would quantize an UNROTATED activation and "
            "compute a wrong product without any error; the resolution has to "
            "run in every process that builds a layer (CompressedTensorsConfig"
            ".get_quant_method does it)."
        )
    rot = _ACTIVE
    if rot is None:
        return None
    key = str(device)
    t = _TENSORS.get(key)
    if t is None:
        t = torch.tensor(rot.as_int32, dtype=torch.int32, device=device)
        _TENSORS[key] = t
    return t


def _reset_for_tests() -> None:
    global _ACTIVE, _CONFIGURED
    _ACTIVE = None
    _CONFIGURED = False
    _TENSORS.clear()
