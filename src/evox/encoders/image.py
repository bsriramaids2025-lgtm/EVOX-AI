"""Lightweight convolutional image encoder."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from evox.encoders.base import BaseImageEncoder


class ImageEncoder(nn.Module, BaseImageEncoder):
    """Encode RGB or configured-channel image batches into fixed features.

    Input is float32 ``(B,C,H,W)``; output is float32 ``(B,feature_dim)``.
    The configured input spatial size is checked so preprocessing/model config
    mismatches fail immediately. Spatial aggregation uses adaptive pooling.
    """

    def __init__(
        self,
        input_channels: int = 3,
        input_size: tuple[int, int] = (224, 224),
        channels: Sequence[int] = (32, 64, 128),
        feature_dim: int = 128,
    ) -> None:
        nn.Module.__init__(self)
        BaseImageEncoder.__init__(self, feature_dim)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (input_channels, feature_dim)):
            raise ValueError("input_channels and feature_dim must be positive integers.")
        if not isinstance(input_size, (tuple, list)) or len(input_size) != 2 or any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in input_size
        ):
            raise ValueError("input_size must contain two positive integers.")
        if not isinstance(channels, Sequence) or isinstance(channels, (str, bytes)) or not channels or any(
            isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in channels
        ):
            raise ValueError("channels must contain positive integers.")
        self.input_channels = input_channels
        self.input_size = tuple(input_size)
        self.channels = tuple(channels)

        layers: list[nn.Module] = []
        in_channels = input_channels
        for out_channels in self.channels:
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                    nn.GELU(),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_channels, feature_dim)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 4:
            raise ValueError("Image input must be a tensor with shape (B,C,H,W).")
        if inputs.dtype != torch.float32:
            raise ValueError("Image input must have dtype torch.float32.")
        if inputs.shape[0] < 1 or inputs.shape[1] != self.input_channels:
            raise ValueError(f"Expected a non-empty batch with {self.input_channels} image channels.")
        if tuple(inputs.shape[-2:]) != self.input_size:
            raise ValueError(f"Expected image size {self.input_size}, got {tuple(inputs.shape[-2:])}.")
        if not torch.isfinite(inputs).all():
            raise ValueError("Image input must contain only finite values.")
        features = self.features(inputs)
        return self.head(self.pool(features).flatten(1))

    forward = encode
