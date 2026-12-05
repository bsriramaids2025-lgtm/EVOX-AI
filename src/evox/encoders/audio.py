"""Mask-aware lightweight 1D convolutional waveform encoder."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from evox.encoders.base import BaseAudioEncoder


class AudioEncoder(nn.Module, BaseAudioEncoder):
    """Encode ``(B,C,T)`` float32 waveforms with right-padding masks.

    The boolean mask has shape ``(B,T)`` and marks valid samples. Invalid tail
    positions are zeroed after every convolution and excluded from temporal
    pooling, so padding is not counted as signal.
    """

    def __init__(
        self,
        input_channels: int = 1,
        channels: Sequence[int] = (16, 32, 64),
        feature_dim: int = 128,
    ) -> None:
        nn.Module.__init__(self)
        BaseAudioEncoder.__init__(self, feature_dim)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (input_channels, feature_dim)):
            raise ValueError("input_channels and feature_dim must be positive integers.")
        if not isinstance(channels, Sequence) or isinstance(channels, (str, bytes)) or not channels or any(
            isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in channels
        ):
            raise ValueError("channels must contain positive integers.")
        self.input_channels = input_channels
        blocks: list[nn.Module] = []
        in_channels = input_channels
        for out_channels in channels:
            blocks.append(nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=2, padding=2))
            blocks.append(nn.GELU())
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(in_channels, feature_dim)

    @staticmethod
    def _downsample_lengths(lengths: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        kernel = conv.kernel_size[0]
        stride = conv.stride[0]
        padding = conv.padding[0]
        dilation = conv.dilation[0]
        return torch.div(
            lengths + 2 * padding - dilation * (kernel - 1) - 1,
            stride,
            rounding_mode="floor",
        ) + 1

    def encode(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 3:
            raise ValueError("Audio input must have shape (B,C,T).")
        if inputs.dtype != torch.float32:
            raise ValueError("Audio input must have dtype torch.float32.")
        batch, channels, samples = inputs.shape
        if batch < 1 or channels != self.input_channels or samples < 1:
            raise ValueError(f"Expected non-empty audio (B,{self.input_channels},T).")
        if attention_mask is None:
            attention_mask = torch.ones((batch, samples), dtype=torch.bool, device=inputs.device)
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.shape != (batch, samples)
            or attention_mask.dtype != torch.bool
            or attention_mask.device != inputs.device
        ):
            raise ValueError("Audio attention_mask must be bool (B,T) on the input device.")
        if not attention_mask.any(dim=1).all():
            raise ValueError("Every audio example must contain at least one valid sample.")
        if (attention_mask[:, 1:] & ~attention_mask[:, :-1]).any():
            raise ValueError("Audio masks must mark valid samples before right padding.")
        if not torch.isfinite(inputs).all():
            raise ValueError("Audio input must contain only finite values.")

        lengths = attention_mask.sum(dim=1)
        x = inputs.masked_fill(~attention_mask[:, None, :], 0.0)
        for layer in self.blocks:
            x = layer(x)
            if isinstance(layer, nn.Conv1d):
                lengths = self._downsample_lengths(lengths, layer).clamp(min=1, max=x.shape[-1])
                valid = torch.arange(x.shape[-1], device=x.device)[None, :] < lengths[:, None]
                x = x.masked_fill(~valid[:, None, :], 0.0)
        valid = torch.arange(x.shape[-1], device=x.device)[None, :] < lengths[:, None]
        pooled = (x * valid[:, None, :]).sum(dim=-1) / lengths.to(x.dtype).unsqueeze(1)
        return self.head(pooled)

    def forward(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.encode(inputs, attention_mask)
