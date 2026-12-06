"""Frame-shared video encoder with valid-frame aggregation."""

from __future__ import annotations

import torch
from torch import nn

from evox.encoders.base import BaseVideoEncoder
from evox.encoders.image import ImageEncoder


class VideoEncoder(nn.Module, BaseVideoEncoder):
    """Apply one CNN to valid frames and mean-pool only those frame features.

    Input is float32 ``(B,F,C,H,W)`` and a required bool valid-frame mask
    ``(B,F)``. Every sample must have at least one valid frame. Output is
    ``(B,feature_dim)``.
    """

    def __init__(self, frame_encoder: ImageEncoder, temporal_modeling: bool = False) -> None:
        nn.Module.__init__(self)
        BaseVideoEncoder.__init__(self, frame_encoder.embedding_dim)
        self.frame_encoder = frame_encoder
        self.temporal_conv: nn.Module | None = None
        if temporal_modeling:
            self.temporal_conv = nn.Sequential(
                nn.Conv1d(self.embedding_dim, self.embedding_dim, kernel_size=3, padding=1),
                nn.GELU(),
            )

    def encode(self, inputs: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 5:
            raise ValueError("Video input must have shape (B,F,C,H,W).")
        if inputs.dtype != torch.float32:
            raise ValueError("Video input must have dtype torch.float32.")
        batch, frames, channels, height, width = inputs.shape
        if batch < 1 or frames < 1 or channels != self.frame_encoder.input_channels:
            raise ValueError("Video input has an empty batch/sequence or unexpected channel count.")
        if (height, width) != self.frame_encoder.input_size:
            raise ValueError(
                f"Expected video frames of size {self.frame_encoder.input_size}, got {(height, width)}."
            )
        if (
            not isinstance(frame_mask, torch.Tensor)
            or frame_mask.shape != (batch, frames)
            or frame_mask.dtype != torch.bool
            or frame_mask.device != inputs.device
        ):
            raise ValueError("frame_mask must be bool (B,F) on the video device.")
        counts = frame_mask.sum(dim=1)
        if not counts.gt(0).all():
            raise ValueError("Every video example must contain at least one valid frame.")

        flat_mask = frame_mask.reshape(-1)
        valid_frames = inputs.reshape(batch * frames, channels, height, width)[flat_mask]
        encoded = self.frame_encoder(valid_frames)
        scattered = encoded.new_zeros((batch * frames, self.embedding_dim))
        scattered[flat_mask] = encoded
        by_frame = scattered.view(batch, frames, self.embedding_dim)
        if self.temporal_conv is not None:
            t_in = by_frame.transpose(1, 2)
            t_out = self.temporal_conv(t_in).transpose(1, 2)
            by_frame = (by_frame + t_out) * frame_mask.unsqueeze(-1).to(by_frame.dtype)
        return by_frame.sum(dim=1) / counts.to(by_frame.dtype).unsqueeze(1)

    def forward(self, inputs: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        return self.encode(inputs, frame_mask)


class TemporalTransformerVideoEncoder(nn.Module, BaseVideoEncoder):
    """Spatial frame encoder + Temporal Transformer with positional embeddings and masking."""

    def __init__(
        self,
        frame_encoder: nn.Module,
        feature_dim: int = 128,
        max_frames: int = 16,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        nn.Module.__init__(self)
        BaseVideoEncoder.__init__(self, feature_dim)
        self.frame_encoder = frame_encoder
        emb_dim = frame_encoder.embedding_dim
        self.pos_embedding = nn.Embedding(max_frames, emb_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=num_heads,
            dim_feedforward=emb_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.temporal_transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers, norm=nn.LayerNorm(emb_dim), enable_nested_tensor=False
        )
        self.head = nn.Linear(emb_dim, feature_dim)

    def encode(self, inputs: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        b, f, c, h, w = inputs.shape
        counts = frame_mask.sum(dim=1)
        if not counts.gt(0).all():
            raise ValueError("Every video example must contain at least one valid frame.")

        flat_mask = frame_mask.reshape(-1)
        valid_frames = inputs.reshape(b * f, c, h, w)[flat_mask]
        encoded = self.frame_encoder(valid_frames)
        scattered = encoded.new_zeros((b * f, encoded.shape[-1]))
        scattered[flat_mask] = encoded
        seq = scattered.view(b, f, -1)

        pos = torch.arange(f, device=inputs.device).unsqueeze(0)
        seq = seq + self.pos_embedding(pos)
        seq = self.temporal_transformer(seq, src_key_padding_mask=~frame_mask)
        weights = frame_mask.unsqueeze(-1).to(seq.dtype)
        pooled = (seq * weights).sum(dim=1) / counts.to(seq.dtype).unsqueeze(1)
        return self.head(pooled)

    forward = encode


class AdvancedVideoAugmenter(nn.Module):
    """Training-time spatial/temporal video clip augmentation."""

    def __init__(self, flip_prob: float = 0.5, noise_std: float = 0.03) -> None:
        super().__init__()
        self.flip_prob = flip_prob
        self.noise_std = noise_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        out = x.clone()
        if torch.rand(1).item() < self.flip_prob:
            out = torch.flip(out, dims=[-1])
        return (out + self.noise_std * torch.randn_like(out)).clamp(0.0, 1.0)
