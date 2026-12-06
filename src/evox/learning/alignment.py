"""Cross-modal representation alignment, CLIP-style contrastive loss, and retrieval."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch.nn import functional as F

ALIGNMENT_MODALITIES = ("image", "audio", "text", "video")


class CrossModalAlignmentModel(nn.Module):
    """Project modality-specific features into a shared L2-normalized embedding space."""

    def __init__(
        self,
        input_dims: Mapping[str, int],
        shared_dim: int = 128,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        if shared_dim <= 0 or temperature <= 0:
            raise ValueError("shared_dim and temperature must be positive.")
        self.shared_dim = shared_dim
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / temperature)))
        self.projections = nn.ModuleDict(
            {
                mod: nn.Sequential(
                    nn.Linear(dim, shared_dim),
                    nn.GELU(),
                    nn.Linear(shared_dim, shared_dim),
                )
                for mod, dim in input_dims.items()
                if mod in ALIGNMENT_MODALITIES
            }
        )

    def project(self, modality: str, features: torch.Tensor) -> torch.Tensor:
        if modality not in self.projections:
            raise KeyError(f"Modality {modality!r} not configured in CrossModalAlignmentModel.")
        return F.normalize(self.projections[modality](features), p=2, dim=-1)

    def forward(self, features_by_modality: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {mod: self.project(mod, feat) for mod, feat in features_by_modality.items()}


def clip_contrastive_loss(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    logit_scale: torch.Tensor | float = 14.2857,
) -> torch.Tensor:
    """Symmetric CLIP-style contrastive loss over genuinely paired embeddings (B, D)."""
    if emb_a.shape != emb_b.shape or emb_a.ndim != 2 or emb_a.shape[0] < 2:
        raise ValueError("emb_a and emb_b must have identical shape (B, D) with B >= 2.")
    a = F.normalize(emb_a, p=2, dim=-1)
    b = F.normalize(emb_b, p=2, dim=-1)
    scale = logit_scale.exp() if isinstance(logit_scale, torch.Tensor) else float(logit_scale)
    logits = scale * torch.matmul(a, b.T)
    targets = torch.arange(a.shape[0], device=a.device)
    loss_ab = F.cross_entropy(logits, targets)
    loss_ba = F.cross_entropy(logits.T, targets)
    return 0.5 * (loss_ab + loss_ba)


class CrossModalRetriever:
    """Cosine-similarity cross-modal retrieval and ranking evaluation."""

    def __init__(self, gallery_embeddings: torch.Tensor, gallery_ids: list[str]) -> None:
        if gallery_embeddings.ndim != 2 or len(gallery_ids) != gallery_embeddings.shape[0]:
            raise ValueError("gallery_embeddings (N, D) must match length of gallery_ids.")
        self.gallery = F.normalize(gallery_embeddings.detach(), p=2, dim=-1)
        self.gallery_ids = list(gallery_ids)

    def retrieve(self, query_embeddings: torch.Tensor, top_k: int = 5) -> list[list[tuple[str, float]]]:
        q = F.normalize(query_embeddings.detach(), p=2, dim=-1)
        sims = torch.matmul(q, self.gallery.T)
        k = min(top_k, len(self.gallery_ids))
        vals, idxs = torch.topk(sims, k=k, dim=-1)
        results: list[list[tuple[str, float]]] = []
        for row_vals, row_idxs in zip(vals.tolist(), idxs.tolist()):
            results.append([(self.gallery_ids[i], float(v)) for i, v in zip(row_idxs, row_vals)])
        return results

    @staticmethod
    def evaluate_retrieval(emb_a: torch.Tensor, emb_b: torch.Tensor) -> dict[str, float]:
        """Compute Recall@1/5/10, MRR, and Median Rank for paired (N, D) embeddings."""
        a = F.normalize(emb_a.detach(), p=2, dim=-1)
        b = F.normalize(emb_b.detach(), p=2, dim=-1)
        sims = torch.matmul(a, b.T)
        n = sims.shape[0]
        ranks: list[int] = []
        for i in range(n):
            order = torch.argsort(sims[i], descending=True)
            rank = int((order == i).nonzero(as_tuple=True)[0].item()) + 1
            ranks.append(rank)
        r_t = torch.tensor(ranks, dtype=torch.float32)
        return {
            "recall_at_1": float((r_t <= 1).float().mean().item()),
            "recall_at_5": float((r_t <= 5).float().mean().item()),
            "recall_at_10": float((r_t <= 10).float().mean().item()),
            "mrr": float((1.0 / r_t).mean().item()),
            "median_rank": float(r_t.median().item()),
        }


@dataclass(frozen=True)
class CrossModalAlignmentConfig:
    """YAML configuration for Phase 21 cross-modal alignment."""

    seed: int = 2026
    modalities: tuple[str, ...] = ("image", "text")
    shared_dim: int = 64
    temperature: float = 0.07
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 2e-3
    checkpoint_dir: str = "experiments/phase21/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/cross_modal_alignment.yaml") -> "CrossModalAlignmentConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Cross-modal alignment config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(
            seed=int(raw.get("seed", 2026)),
            modalities=tuple(raw.get("modalities", ["image", "text"])),
            shared_dim=int(raw.get("shared_dim", 64)),
            temperature=float(raw.get("temperature", 0.07)),
            batch_size=int(raw.get("batch_size", 64)),
            epochs=int(raw.get("epochs", 10)),
            learning_rate=float(raw.get("learning_rate", 2e-3)),
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase21/checkpoints")),
        )
