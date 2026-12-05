# Copyright (c) MONAI Consortium, for the Dice loss code adapted from MONAI.
# SPDX-License-Identifier: Apache-2.0
# Extracted from BSA-Seg's edge.py (original author: zhouz).
# Modified to use PyTorch directly and validate volumetric inputs.
"""Dice and narrow-band loss for BSA-Seg training."""

from typing import Callable
from warnings import warn

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DiceNBLoss(nn.Module):
    """Dice loss plus a weighted penalty on both sides of the target boundary.

    `input` has shape [B, C, D, H, W]. Use `softmax=True` for mutually exclusive
    class logits, or `sigmoid=True` for binary or multilabel logits. With no
    activation selected, pass probabilities directly.

    `target` has the same shape as `input`, or [B, 1, D, H, W] with class
    indices when `to_onehot_y=True`. `erode_depth` sets the pooling radius in
    voxels in D, H, W order. `ratio` is the weight of the narrow-band term.

    `batch=True` pools statistics across the batch before calculating the loss.
    `reduction='none'` retains the batch and channel dimensions that were not
    pooled, with three trailing singleton spatial dimensions.
    """

    def __init__(
        self,
        include_background: bool = True,
        to_onehot_y: bool = False,
        sigmoid: bool = False,
        softmax: bool = False,
        other_act: Callable[[Tensor], Tensor] | None = None,
        squared_pred: bool = False,
        jaccard: bool = False,
        reduction: str = "mean",
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
        batch: bool = False,
        erode_depth: tuple[int, int, int] = (1, 1, 1),
        ratio: float = 1,
    ):
        super().__init__()
        if other_act is not None and not callable(other_act):
            raise TypeError("other_act must be callable or None.")
        if int(sigmoid) + int(softmax) + int(other_act is not None) > 1:
            raise ValueError("Choose at most one of sigmoid, softmax, and other_act.")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum', or 'none'.")
        if len(erode_depth) != 3 or any(depth < 0 for depth in erode_depth):
            raise ValueError("erode_depth must contain three non-negative voxel radii.")

        self.include_background = include_background
        self.to_onehot_y = to_onehot_y
        self.sigmoid = sigmoid
        self.softmax = softmax
        self.other_act = other_act
        self.squared_pred = squared_pred
        self.jaccard = jaccard
        self.reduction = reduction
        self.smooth_nr = float(smooth_nr)
        self.smooth_dr = float(smooth_dr)
        self.batch = batch
        self.erode_depth = erode_depth
        self.ratio = ratio

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if input.ndim != 5 or target.ndim != 5:
            raise ValueError("DiceNBLoss expects 5D input and target in [B, C, D, H, W] order.")

        channels = input.shape[1]
        if self.sigmoid:
            input = input.sigmoid()
        elif self.softmax:
            if channels == 1:
                warn("softmax=True is ignored for single-channel input.", stacklevel=2)
            else:
                input = input.softmax(dim=1)
        elif self.other_act is not None:
            input = self.other_act(input)

        if self.to_onehot_y:
            if channels == 1:
                warn("to_onehot_y=True is ignored for single-channel input.", stacklevel=2)
            else:
                expected = (input.shape[0], 1, *input.shape[2:])
                if target.shape != expected:
                    raise ValueError(f"Class-index target must have shape {expected}; got {tuple(target.shape)}.")
                one_hot = target.new_zeros(input.shape, dtype=torch.float32)
                target = one_hot.scatter_(1, target.long(), 1)

        if target.shape != input.shape:
            raise ValueError(f"Target shape {tuple(target.shape)} must match input shape {tuple(input.shape)}.")
        if not self.include_background:
            if channels == 1:
                warn("include_background=False is ignored for single-channel input.", stacklevel=2)
            else:
                input, target = input[:, 1:], target[:, 1:]

        axes = (0, 2, 3, 4) if self.batch else (2, 3, 4)

        # Pooling gives grayscale dilation; max-pooling the negated target gives erosion.
        radius = tuple(int(depth) for depth in self.erode_depth)
        kernel = tuple(2 * depth + 1 for depth in radius)
        band_target = target if target.is_floating_point() else target.float()
        eroded = -F.max_pool3d(-band_target, kernel, stride=1, padding=radius)
        dilated = F.max_pool3d(band_target, kernel, stride=1, padding=radius)
        inner_band = band_target - eroded
        outer_band = dilated - band_target
        inner_probability = (input * inner_band).sum(dim=axes) / (inner_band.sum(dim=axes) + 1e-4)
        outer_probability = (input * outer_band).sum(dim=axes) / (outer_band.sum(dim=axes) + 1e-4)

        intersection = (target * input).sum(dim=axes)
        if self.squared_pred:
            target, input = target.square(), input.square()
        denominator = target.sum(dim=axes) + input.sum(dim=axes)
        if self.jaccard:
            denominator = 2.0 * (denominator - intersection)
        dice = 1.0 - (2.0 * intersection + self.smooth_nr) / (denominator + self.smooth_dr)
        loss = dice + self.ratio * (1.0 - inner_probability + outer_probability)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss.reshape(*loss.shape, 1, 1, 1)
