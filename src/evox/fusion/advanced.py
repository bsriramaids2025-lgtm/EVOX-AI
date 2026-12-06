"""Advanced multimodal fusion and reasoning modules for EVOX-AI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch import nn

from evox.fusion.modules import BaseFusion, _validate


class CrossAttentionFusion(BaseFusion):
    """Mask-aware cross-modal multi-head attention fusion over modality tokens."""

    def __init__(
        self,
        modalities: Sequence[str],
        embedding_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.embedding_dim = embedding_dim
        self.attn = nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        embeddings: Mapping[str, torch.Tensor],
        presence: torch.Tensor,
        modalities: Sequence[str],
    ) -> torch.Tensor:
        batch, dim = _validate(embeddings, presence, modalities)
        tokens = torch.stack([embeddings[m] for m in self.modalities], dim=1)  # (B, M, D)
        key_padding_mask = ~presence  # True = ignored
        attn_out, _ = self.attn(tokens, tokens, tokens, key_padding_mask=key_padding_mask)
        fused_tokens = self.norm(tokens + attn_out)
        weights = presence.unsqueeze(-1).to(fused_tokens.dtype)
        return (fused_tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class GatedMultimodalFusion(BaseFusion):
    """Dynamic input-dependent gated fusion with mask-aware normalization."""

    def __init__(self, modalities: Sequence[str], embedding_dim: int) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.embedding_dim = embedding_dim
        self.gate_net = nn.Sequential(
            nn.Linear(embedding_dim * len(self.modalities), len(self.modalities)),
        )
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        embeddings: Mapping[str, torch.Tensor],
        presence: torch.Tensor,
        modalities: Sequence[str],
    ) -> torch.Tensor:
        batch, dim = _validate(embeddings, presence, modalities)
        masked = [
            torch.where(presence[:, i].unsqueeze(1), embeddings[m], torch.zeros_like(embeddings[m]))
            for i, m in enumerate(self.modalities)
        ]
        gate_logits = self.gate_net(torch.cat(masked, dim=1))
        gate_logits = gate_logits.masked_fill(~presence, float("-inf"))
        gates = torch.softmax(gate_logits, dim=-1)  # (B, M)
        stacked = torch.stack(masked, dim=1)  # (B, M, D)
        fused = (stacked * gates.unsqueeze(-1)).sum(dim=1)
        return self.norm(fused)


class TransformerMultimodalFusion(BaseFusion):
    """Transformer encoder over modality tokens with learnable modality embeddings."""

    def __init__(
        self,
        modalities: Sequence[str],
        embedding_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.embedding_dim = embedding_dim
        self.modality_embeddings = nn.Parameter(torch.randn(1, len(self.modalities), embedding_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, norm=nn.LayerNorm(embedding_dim), enable_nested_tensor=False
        )

    def forward(
        self,
        embeddings: Mapping[str, torch.Tensor],
        presence: torch.Tensor,
        modalities: Sequence[str],
    ) -> torch.Tensor:
        batch, dim = _validate(embeddings, presence, modalities)
        tokens = torch.stack([embeddings[m] for m in self.modalities], dim=1) + self.modality_embeddings
        out = self.encoder(tokens, src_key_padding_mask=~presence)
        weights = presence.unsqueeze(-1).to(out.dtype)
        return (out * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


@dataclass(frozen=True)
class AdvancedFusionConfig:
    """YAML configuration for Phase 22 advanced multimodal reasoning and fusion."""

    seed: int = 2026
    modalities: tuple[str, ...] = ("image", "text")
    embedding_dim: int = 64
    num_heads: int = 4
    transformer_depth: int = 2
    dropout: float = 0.1
    batch_size: int = 64
    epochs: int = 8
    learning_rate: float = 2e-3
    checkpoint_dir: str = "experiments/phase22/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/advanced_multimodal_fusion.yaml") -> "AdvancedFusionConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Advanced fusion config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(
            seed=int(raw.get("seed", 2026)),
            modalities=tuple(raw.get("modalities", ["image", "text"])),
            embedding_dim=int(raw.get("embedding_dim", 64)),
            num_heads=int(raw.get("num_heads", 4)),
            transformer_depth=int(raw.get("transformer_depth", 2)),
            dropout=float(raw.get("dropout", 0.1)),
            batch_size=int(raw.get("batch_size", 64)),
            epochs=int(raw.get("epochs", 8)),
            learning_rate=float(raw.get("learning_rate", 2e-3)),
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase22/checkpoints")),
        )
