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
        use_batchnorm: bool = False,
        use_residual: bool = False,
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
            conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=not use_batchnorm)
            block: list[nn.Module] = [conv]
            if use_batchnorm:
                block.append(nn.BatchNorm2d(out_channels))
            block.append(nn.GELU())
            if use_residual:
                block.append(
                    _ResidualConv2dBlock(out_channels, use_batchnorm=use_batchnorm)
                )
            layers.extend(block)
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


class _ResidualConv2dBlock(nn.Module):
    """Lightweight residual 3x3 Conv2d block preserving spatial dimensions."""

    def __init__(self, channels: int, use_batchnorm: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        self.bn1 = nn.BatchNorm2d(channels) if use_batchnorm else nn.Identity()
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        self.bn2 = nn.BatchNorm2d(channels) if use_batchnorm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(x + out)


class ImageAugmenter(nn.Module):
    """Training-time random crop (with reflection/zero padding) and horizontal flip."""

    def __init__(self, padding: int = 4, flip_prob: float = 0.5) -> None:
        super().__init__()
        self.padding = padding
        self.flip_prob = flip_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        b, c, h, w = x.shape
        if self.padding > 0:
            padded = nn.functional.pad(x, (self.padding, self.padding, self.padding, self.padding), mode="reflect")
            top = torch.randint(0, 2 * self.padding + 1, (1,)).item()
            left = torch.randint(0, 2 * self.padding + 1, (1,)).item()
            x = padded[:, :, top : top + h, left : left + w]
        if self.flip_prob > 0.0 and torch.rand(1).item() < self.flip_prob:
            x = torch.flip(x, dims=[-1])
        return x


class MultiScaleResNetImageEncoder(nn.Module, BaseImageEncoder):
    """Multi-scale residual CNN encoder with BatchNorm2d and global average pooling."""

    def __init__(
        self,
        input_channels: int = 3,
        input_size: tuple[int, int] = (32, 32),
        channels: Sequence[int] = (32, 64, 128),
        feature_dim: int = 128,
    ) -> None:
        nn.Module.__init__(self)
        BaseImageEncoder.__init__(self, feature_dim)
        self.input_channels = input_channels
        self.input_size = tuple(input_size)
        self.channels = tuple(channels)

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, self.channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.GELU(),
        )
        self.stages = nn.ModuleList()
        in_ch = self.channels[0]
        for idx, out_ch in enumerate(self.channels):
            stride = 1 if idx == 0 else 2
            stage = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
                _ResidualConv2dBlock(out_ch, use_batchnorm=True),
            )
            self.stages.append(stage)
            in_ch = out_ch

        self.pool = nn.AdaptiveAvgPool2d(1)
        total_ms_dim = sum(self.channels)
        self.head = nn.Linear(total_ms_dim, feature_dim)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 4:
            raise ValueError("Image input must have shape (B, C, H, W).")
        x = self.stem(inputs)
        scale_feats: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            scale_feats.append(self.pool(x).flatten(1))
        combined = torch.cat(scale_feats, dim=1)
        return self.head(combined)

    forward = encode


class AdvancedImageAugmenter(nn.Module):
    """Configurable training/eval image augmentation pipeline using torchvision.transforms.v2."""

    def __init__(
        self,
        size: tuple[int, int] = (32, 32),
        flip_prob: float = 0.5,
        color_jitter: float = 0.2,
        grayscale_prob: float = 0.1,
        erase_prob: float = 0.1,
    ) -> None:
        super().__init__()
        import torchvision.transforms.v2 as T

        self.train_transform = T.Compose(
            [
                T.RandomResizedCrop(size, scale=(0.7, 1.0), antialias=True),
                T.RandomHorizontalFlip(p=flip_prob),
                T.ColorJitter(brightness=color_jitter, contrast=color_jitter, saturation=color_jitter),
                T.RandomGrayscale(p=grayscale_prob),
                T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
                T.RandomErasing(p=erase_prob, scale=(0.02, 0.15)),
            ]
        )
        self.eval_transform = T.Resize(size, antialias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.train_transform(x) if self.training else self.eval_transform(x)
