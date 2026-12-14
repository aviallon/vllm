# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The weight contract an experts class imposes on its quantization method.

A quantization method creates the weight and scale parameters and packs them
after loading, but the layout it must produce belongs to the kernel that will
read them. Declaring it on the experts class (see
`FusedMoEExperts.weight_contract`) lets the method read it instead of assuming
which class its platform will select, so an out-of-tree kernel registered
through `register_oot_moe_backend` brings its own contract and the method stays
unaware of any particular backend.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MoEExpertsWeightContract:
    """What an experts class requires of the weights it consumes.

    A method that finds no contract (`weight_contract is None`) applies its own
    defaults, which is the historical behavior of every in-tree method.

    Attributes:
        weight_dtype: dtype the loader fills the weight parameters with, i.e.
            the quantization codes before the kernel's own packing.
        group_size: quantization group size along K the kernel is built for, or
            None when the kernel takes whatever the checkpoint uses.
        scale_dtype: dtype the kernel reads the weight scales in, or None for
            the quantization method's default.
        supports_bias: whether the kernel can consume expert biases.
        separate_weight_scales: whether the kernel reads the weight scales as
            tensors of their own, installed under their parameter names and
            handed to the quant config, instead of having them folded into the
            packed weights.

    """

    weight_dtype: torch.dtype
    group_size: int | None = None
    scale_dtype: torch.dtype | None = None
    supports_bias: bool = False
    separate_weight_scales: bool = False
