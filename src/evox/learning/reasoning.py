"""Advanced multimodal reasoning and cross-modal consistency engine for EVOX-AI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from evox.fusion.advanced import CrossAttentionFusion
from evox.learning.alignment import ALIGNMENT_MODALITIES, CrossModalAlignmentModel


class MultimodalReasoningEngine(nn.Module):
    """Unified cross-modal alignment, mask-aware fusion, and semantic consistency engine."""

    def __init__(
        self,
        input_dims: Mapping[str, int],
        shared_dim: int = 128,
        num_classes: int | None = None,
        num_heads: int = 4,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.modalities: tuple[str, ...] = tuple(
            m for m in ALIGNMENT_MODALITIES if m in input_dims
        )
        if not self.modalities:
            raise ValueError("At least one supported modality must be configured.")
        self.shared_dim = shared_dim
        self.alignment = CrossModalAlignmentModel(
            input_dims={m: input_dims[m] for m in self.modalities},
            shared_dim=shared_dim,
            temperature=temperature,
        )
        self.fusion = CrossAttentionFusion(
            modalities=self.modalities,
            embedding_dim=shared_dim,
            num_heads=num_heads,
            dropout=0.0,
        )
        self.classifier = nn.Linear(shared_dim, num_classes) if num_classes is not None else None

    def encode_modalities(
        self, features_by_modality: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if not features_by_modality:
            raise ValueError("features_by_modality must not be empty.")
        projected: dict[str, torch.Tensor] = {}
        for mod, feat in features_by_modality.items():
            if mod not in self.modalities:
                raise KeyError(f"Unsupported or unconfigured modality: {mod!r}.")
            if not torch.isfinite(feat).all():
                raise ValueError(f"Non-finite values detected in modality {mod!r}.")
            projected[mod] = self.alignment.project(mod, feat)
        return projected

    def fuse(self, embeddings_by_modality: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if not embeddings_by_modality:
            raise ValueError("embeddings_by_modality must not be empty.")
        sample = next(iter(embeddings_by_modality.values()))
        batch_size = sample.shape[0]
        device = sample.device
        dtype = sample.dtype

        full_embeddings: dict[str, torch.Tensor] = {}
        presence_cols: list[torch.Tensor] = []
        for mod in self.modalities:
            if mod in embeddings_by_modality:
                full_embeddings[mod] = embeddings_by_modality[mod]
                presence_cols.append(torch.ones(batch_size, dtype=torch.bool, device=device))
            else:
                full_embeddings[mod] = torch.zeros(
                    batch_size, self.shared_dim, dtype=dtype, device=device
                )
                presence_cols.append(torch.zeros(batch_size, dtype=torch.bool, device=device))

        presence = torch.stack(presence_cols, dim=1)
        return self.fusion(full_embeddings, presence, self.modalities)

    @staticmethod
    def compare_modalities(
        embeddings_by_modality: Mapping[str, torch.Tensor],
    ) -> dict[str, float]:
        mods = sorted(embeddings_by_modality.keys())
        similarities: dict[str, float] = {}
        for i, m1 in enumerate(mods):
            e1 = F.normalize(embeddings_by_modality[m1], p=2, dim=-1)
            for m2 in mods[i + 1 :]:
                e2 = F.normalize(embeddings_by_modality[m2], p=2, dim=-1)
                sim = (e1 * e2).sum(dim=-1).mean().item()
                similarities[f"{m1}-{m2}"] = float(sim)
        return similarities

    def reason(self, features_by_modality: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        shared = self.encode_modalities(features_by_modality)
        fused = self.fuse(shared)
        pairwise = self.compare_modalities(shared)
        consistency = (
            sum(pairwise.values()) / len(pairwise) if pairwise else 1.0
        )
        available = [m for m in self.modalities if m in shared]
        missing = [m for m in self.modalities if m not in shared]

        result: dict[str, Any] = {
            "shared_embeddings": shared,
            "fused_embedding": fused,
            "pairwise_similarity": pairwise,
            "cross_modal_consistency": float(consistency),
            "available_modalities": available,
            "missing_modalities": missing,
        }
        if self.classifier is not None:
            logits = self.classifier(fused)
            probs = torch.softmax(logits, dim=-1)
            conf, pred = torch.max(probs, dim=-1)
            result["logits"] = logits
            result["predicted_class"] = pred
            result["confidence"] = conf
        return result
