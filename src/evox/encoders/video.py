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
