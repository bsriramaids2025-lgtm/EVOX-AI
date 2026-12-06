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


class _ResidualConv2dAudioBlock(nn.Module):
    """Residual 3x3 Conv2d block with BatchNorm2d and GELU for spectrograms."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(x + out)


class MultiScaleResNetAudioEncoder(nn.Module, BaseAudioEncoder):
    """Multi-scale residual 2D CNN over log-mel spectrograms."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 64,
        channels: Sequence[int] = (32, 64, 128),
        feature_dim: int = 128,
    ) -> None:
        nn.Module.__init__(self)
        BaseAudioEncoder.__init__(self, feature_dim)
        import torchaudio.transforms as AT

        self.mel = AT.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.channels = tuple(channels)
        self.stem = nn.Sequential(
            nn.Conv2d(1, self.channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.GELU(),
        )
        self.stages = nn.ModuleList()
        in_ch = self.channels[0]
        for idx, out_ch in enumerate(self.channels):
            stride = 1 if idx == 0 else 2
            self.stages.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.GELU(),
                    _ResidualConv2dAudioBlock(out_ch),
                )
            )
            in_ch = out_ch
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(sum(self.channels), feature_dim)

    def encode(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 3:
            raise ValueError("Audio input must have shape (B, C, T).")
        if attention_mask is not None:
            inputs = inputs.masked_fill(~attention_mask[:, None, :], 0.0)
        mono = inputs.mean(dim=1, keepdim=True)
        mel = self.mel(mono).clamp_min(1e-6).log()
        mean = mel.mean(dim=(-2, -1), keepdim=True)
        std = mel.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        x = self.stem((mel - mean) / std)
        scale_feats = []
        for stage in self.stages:
            x = stage(x)
            scale_feats.append(self.pool(x).flatten(1))
        return self.head(torch.cat(scale_feats, dim=1))

    forward = encode


class AdvancedAudioAugmenter(nn.Module):
    """Training-time waveform augmentation (gain, noise, time-shift)."""

    def __init__(self, gain_range: tuple[float, float] = (0.7, 1.3), noise_std: float = 0.015, max_shift: int = 800) -> None:
        super().__init__()
        self.gain_range = gain_range
        self.noise_std = noise_std
        self.max_shift = max_shift

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        b = x.shape[0]
        lo, hi = self.gain_range
        gain = lo + (hi - lo) * torch.rand(b, 1, 1, device=x.device)
        out = x * gain + self.noise_std * torch.randn_like(x)
        if self.max_shift > 0 and x.shape[-1] > self.max_shift:
            shift = int(torch.randint(-self.max_shift, self.max_shift + 1, (1,)).item())
            out = torch.roll(out, shifts=shift, dims=-1)
        return out


class LogMelAudioEncoder(nn.Module, BaseAudioEncoder):
    """Log-mel spectrogram + 2D CNN audio encoder with BatchNorm2d."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 64,
        channels: Sequence[int] = (32, 64, 128),
        feature_dim: int = 128,
    ) -> None:
        nn.Module.__init__(self)
        BaseAudioEncoder.__init__(self, feature_dim)
        import torchaudio.transforms as AT

        self.mel = AT.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch in channels:
            layers.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.GELU(),
                ]
            )
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_ch, feature_dim)

    def encode(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 3:
            raise ValueError("Audio input must have shape (B,C,T).")
        if attention_mask is not None:
            inputs = inputs.masked_fill(~attention_mask[:, None, :], 0.0)
        mono = inputs.mean(dim=1, keepdim=True)
        mel = self.mel(mono).clamp_min(1e-6).log()
        mean = mel.mean(dim=(-2, -1), keepdim=True)
        std = mel.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        norm_mel = (mel - mean) / std
        feats = self.pool(self.conv(norm_mel)).flatten(1)
        return self.head(feats)

    def forward(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.encode(inputs, attention_mask)


class _ResidualConv2dAudioBlock(nn.Module):
    """Residual 3x3 Conv2d block with BatchNorm2d and GELU for spectrograms."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(x + out)


class MultiScaleResNetAudioEncoder(nn.Module, BaseAudioEncoder):
    """Multi-scale residual 2D CNN over log-mel spectrograms."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 64,
        channels: Sequence[int] = (32, 64, 128),
        feature_dim: int = 128,
    ) -> None:
        nn.Module.__init__(self)
        BaseAudioEncoder.__init__(self, feature_dim)
        import torchaudio.transforms as AT

        self.mel = AT.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.channels = tuple(channels)
        self.stem = nn.Sequential(
            nn.Conv2d(1, self.channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.GELU(),
        )
        self.stages = nn.ModuleList()
        in_ch = self.channels[0]
        for idx, out_ch in enumerate(self.channels):
            stride = 1 if idx == 0 else 2
            self.stages.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.GELU(),
                    _ResidualConv2dAudioBlock(out_ch),
                )
            )
            in_ch = out_ch
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(sum(self.channels), feature_dim)

    def encode(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 3:
            raise ValueError("Audio input must have shape (B, C, T).")
        if attention_mask is not None:
            inputs = inputs.masked_fill(~attention_mask[:, None, :], 0.0)
        mono = inputs.mean(dim=1, keepdim=True)
        mel = self.mel(mono).clamp_min(1e-6).log()
        mean = mel.mean(dim=(-2, -1), keepdim=True)
        std = mel.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        x = self.stem((mel - mean) / std)
        scale_feats = []
        for stage in self.stages:
            x = stage(x)
            scale_feats.append(self.pool(x).flatten(1))
        return self.head(torch.cat(scale_feats, dim=1))

    forward = encode


class AdvancedAudioAugmenter(nn.Module):
    """Training-time waveform augmentation (gain, noise, time-shift)."""

    def __init__(self, gain_range: tuple[float, float] = (0.7, 1.3), noise_std: float = 0.015, max_shift: int = 800) -> None:
        super().__init__()
        self.gain_range = gain_range
        self.noise_std = noise_std
        self.max_shift = max_shift

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        b = x.shape[0]
        lo, hi = self.gain_range
        gain = lo + (hi - lo) * torch.rand(b, 1, 1, device=x.device)
        out = x * gain + self.noise_std * torch.randn_like(x)
        if self.max_shift > 0 and x.shape[-1] > self.max_shift:
            shift = int(torch.randint(-self.max_shift, self.max_shift + 1, (1,)).item())
            out = torch.roll(out, shifts=shift, dims=-1)
        return out
