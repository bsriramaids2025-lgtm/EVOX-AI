"""Abstract base interfaces for modality-specific encoders in EVOX-AI."""

from abc import ABC, abstractmethod
from typing import Any

import torch


class BaseModalityEncoder(ABC):
    """Base contract for all modality-specific encoders.

    Subclasses must define ``modality`` and implement ``encode`` to map
    modality-specific inputs into a consistent ``torch.Tensor`` representation
    of shape ``(batch_size, embedding_dim)``.
    """

    modality: str

    def __init__(self, embedding_dim: int) -> None:
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}.")
        self.embedding_dim = embedding_dim

    @abstractmethod
    def encode(self, inputs: Any) -> torch.Tensor:
        """Encode modality inputs into a fixed-dimensional embedding tensor.

        Args:
            inputs: Modality-specific batch input.

        Returns:
            Tensor of shape ``(batch_size, embedding_dim)``.
        """


class BaseImageEncoder(BaseModalityEncoder, ABC):
    """Abstract interface for image encoders.

    Expected input:
        ``torch.Tensor`` of shape ``(B, C, H, W)`` (e.g., float32 in ``[0, 1]``).
    Expected output:
        ``torch.Tensor`` of shape ``(B, embedding_dim)``.
    """

    modality: str = "image"

    @abstractmethod
    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode a batch of images into ``(B, embedding_dim)`` embeddings."""


class BaseAudioEncoder(BaseModalityEncoder, ABC):
    """Abstract interface for audio encoders.

    Expected input:
        ``torch.Tensor`` waveform of shape ``(B, T)`` or ``(B, C, T)``, or
        spectrogram tensor of shape ``(B, F, T)``.
    Expected output:
        ``torch.Tensor`` of shape ``(B, embedding_dim)``.
    """

    modality: str = "audio"

    @abstractmethod
    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode a batch of audio signals into ``(B, embedding_dim)`` embeddings."""


class BaseTextEncoder(BaseModalityEncoder, ABC):
    """Abstract interface for text encoders.

    Expected input:
        Sequence of strings (``list[str]``) or tokenized tensor/mapping.
    Expected output:
        ``torch.Tensor`` of shape ``(B, embedding_dim)``.
    """

    modality: str = "text"

    @abstractmethod
    def encode(self, inputs: list[str] | torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode a batch of text inputs into ``(B, embedding_dim)`` embeddings."""


class BaseVideoEncoder(BaseModalityEncoder, ABC):
    """Abstract interface for video encoders.

    Expected input:
        ``torch.Tensor`` of shape ``(B, T, C, H, W)`` or ``(B, C, T, H, W)``.
    Expected output:
        ``torch.Tensor`` of shape ``(B, embedding_dim)``.
    """

    modality: str = "video"

    @abstractmethod
    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode a batch of video clips into ``(B, embedding_dim)`` embeddings."""
