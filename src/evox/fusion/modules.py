"""Mask-aware fusion modules over projected modality features."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import torch
from torch import nn


class BaseFusion(nn.Module, ABC):
    """Interface for fusion over dense ``(B,D)`` tensors and a bool ``(B,M)`` mask."""

    @abstractmethod
    def forward(
        self,
        embeddings: Mapping[str, torch.Tensor],
        presence: torch.Tensor,
        modalities: Sequence[str],
    ) -> torch.Tensor:
        """Return a fused ``(B,D)`` tensor without using absent modalities."""


def _validate(
    embeddings: Mapping[str, torch.Tensor],
    presence: torch.Tensor,
    modalities: Sequence[str],
) -> tuple[int, int]:
    if not modalities or len(set(modalities)) != len(modalities):
        raise ValueError("modalities must be a non-empty unique sequence.")
    if not isinstance(presence, torch.Tensor) or presence.dtype != torch.bool or presence.ndim != 2:
        raise ValueError("presence must be a bool tensor with shape (B,M).")
    batch, count = presence.shape
    if batch < 1 or count != len(modalities):
        raise ValueError("presence dimensions do not match the modality order.")
    if not presence.any(dim=1).all():
        raise ValueError("Every sample must have at least one present modality.")
    if set(embeddings) != set(modalities):
        raise ValueError("embeddings keys must match the configured modality order.")
    dims: set[int] = set()
    for index, modality in enumerate(modalities):
        value = embeddings[modality]
        if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[0] != batch:
            raise ValueError(f"{modality} embedding must have shape (B,D).")
        if value.device != presence.device or value.dtype != torch.float32:
            raise ValueError("Fusion inputs and presence must share device; embeddings must be float32.")
        if not torch.isfinite(value[presence[:, index]]).all():
            raise ValueError(f"Present {modality} embeddings must be finite.")
        dims.add(value.shape[1])
    if len(dims) != 1:
        raise ValueError("All projected modality embeddings must share dimension D.")
    return batch, next(iter(dims))


class ConcatenationFusion(BaseFusion):
    """Concatenate mask-zeroed vectors plus presence bits, then learn a projection."""

    def __init__(
        self,
        modalities: Sequence[str],
        embedding_dim: int,
        dropout: float = 0.1,
        normalization: str = "layernorm",
    ) -> None:
        super().__init__()
        if not modalities or embedding_dim <= 0:
            raise ValueError("modalities and embedding_dim must be non-empty/positive.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1).")
        if normalization not in ("layernorm", "none"):
            raise ValueError("normalization must be 'layernorm' or 'none'.")
        if normalization == "layernorm" and embedding_dim < 2:
            raise ValueError("embedding_dim must be at least 2 when LayerNorm is enabled.")
        self.modalities = tuple(modalities)
        self.embedding_dim = embedding_dim
        self.projection = nn.Linear(len(self.modalities) * embedding_dim + len(self.modalities), embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.normalization = nn.LayerNorm(embedding_dim) if normalization == "layernorm" else nn.Identity()

    def forward(self, embeddings, presence, modalities) -> torch.Tensor:
        batch, dim = _validate(embeddings, presence, modalities)
        if tuple(modalities) != self.modalities or dim != self.embedding_dim:
            raise ValueError("Fusion call does not match its configured modalities or embedding_dim.")
        masked = [
            torch.where(
                presence[:, i].unsqueeze(1),
                embeddings[name],
                torch.zeros_like(embeddings[name]),
            )
            for i, name in enumerate(self.modalities)
        ]
        joined = torch.cat([*masked, presence.to(masked[0].dtype)], dim=1)
        return self.normalization(self.dropout(self.projection(joined)))


class NormalizedConcatFusion(ConcatenationFusion):
    """L2-normalize each present modality embedding before concatenation fusion."""

    def forward(self, embeddings, presence, modalities) -> torch.Tensor:
        normed = {
            name: nn.functional.normalize(emb, p=2, dim=-1)
            for name, emb in embeddings.items()
        }
        return super().forward(normed, presence, modalities)


class WeightedFusion(BaseFusion):
    """Learned scalar-gated weighted average over present modality embeddings."""

    def __init__(self, modalities: Sequence[str], embedding_dim: int, normalization: str = "layernorm") -> None:
        super().__init__()
        if not modalities or embedding_dim <= 0:
            raise ValueError("modalities and embedding_dim must be non-empty/positive.")
        self.modalities = tuple(modalities)
        self.embedding_dim = embedding_dim
        self.gates = nn.Parameter(torch.zeros(len(self.modalities)))
        self.normalization = nn.LayerNorm(embedding_dim) if normalization == "layernorm" else nn.Identity()

    def forward(self, embeddings, presence, modalities) -> torch.Tensor:
        batch, dim = _validate(embeddings, presence, modalities)
        if tuple(modalities) != self.modalities or dim != self.embedding_dim:
            raise ValueError("Fusion call does not match its configured modalities or embedding_dim.")
        raw_weights = torch.exp(self.gates).unsqueeze(0).expand(batch, -1)
        masked_weights = raw_weights * presence.to(raw_weights.dtype)
        denom = masked_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        norm_weights = masked_weights / denom
        stacked = torch.stack([embeddings[name] for name in self.modalities], dim=1)
        fused = (stacked * norm_weights.unsqueeze(-1)).sum(dim=1)
        return self.normalization(fused)


class LateFusionHead(nn.Module):
    """Mask-aware late fusion over per-modality classification logits."""

    def __init__(self, modalities: Sequence[str], num_classes: int) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.num_classes = num_classes
        self.logits_weights = nn.Parameter(torch.zeros(len(self.modalities)))

    def forward(
        self,
        logits_by_modality: Mapping[str, torch.Tensor],
        presence: torch.Tensor,
    ) -> torch.Tensor:
        if not presence.any(dim=1).all():
            raise ValueError("Every sample must have at least one present modality.")
        weights = torch.exp(self.logits_weights).unsqueeze(0) * presence.to(torch.float32)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        stacked = torch.stack([logits_by_modality[m] for m in self.modalities], dim=1)
        return (stacked * weights.unsqueeze(-1)).sum(dim=1)


class MaskedMeanFusion(BaseFusion):
    """Average only present projected modality vectors; absent vectors add nothing."""

    def __init__(self, modalities: Sequence[str], embedding_dim: int, normalization: str = "layernorm") -> None:
        super().__init__()
        if not modalities or embedding_dim <= 0:
            raise ValueError("modalities and embedding_dim must be non-empty/positive.")
        if normalization not in ("layernorm", "none"):
            raise ValueError("normalization must be 'layernorm' or 'none'.")
        if normalization == "layernorm" and embedding_dim < 2:
            raise ValueError("embedding_dim must be at least 2 when LayerNorm is enabled.")
        self.modalities = tuple(modalities)
        self.embedding_dim = embedding_dim
        self.normalization = nn.LayerNorm(embedding_dim) if normalization == "layernorm" else nn.Identity()

    def forward(self, embeddings, presence, modalities) -> torch.Tensor:
        _, dim = _validate(embeddings, presence, modalities)
        if tuple(modalities) != self.modalities or dim != self.embedding_dim:
            raise ValueError("Fusion call does not match its configured modalities or embedding_dim.")
        stacked = torch.stack([embeddings[name] for name in self.modalities], dim=1)
        weights = presence.unsqueeze(-1)
        masked = torch.where(weights, stacked, torch.zeros_like(stacked))
        mean = masked.sum(dim=1) / weights.sum(dim=1).clamp_min(1).to(stacked.dtype)
        return self.normalization(mean)
