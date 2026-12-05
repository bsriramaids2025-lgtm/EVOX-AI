"""Task-specific classification heads kept separate from the backbone."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from evox.models import MultimodalModel, MultimodalOutput
from evox.training.config import TrainingConfig


@dataclass
class ClassificationOutput:
    """Logits and source indices corresponding to classification targets."""

    logits: torch.Tensor
    target_indices: torch.Tensor
    model_output: MultimodalOutput


class ClassificationTaskModel(nn.Module):
    """Add a task-local linear classifier to a multimodal feature backbone.

    A modality target reads only that modality's compact projected embeddings.
    A fused target is allowed only with explicit alignment configuration and
    runtime alignment metadata on every sample.
    """

    def __init__(self, backbone: MultimodalModel, config: TrainingConfig) -> None:
        super().__init__()
        if not isinstance(backbone, MultimodalModel):
            raise TypeError("backbone must be a MultimodalModel.")
        if backbone.config != config.model:
            raise ValueError("Training and backbone model configurations do not match.")
        self.backbone = backbone
        self.config = config
        self.classifier = nn.Linear(backbone.embedding_dim, config.num_classes)

    def forward(self, batch: Mapping[str, Any]) -> ClassificationOutput:
        features = self.backbone(batch)
        if self.config.target_source == "fused":
            if not self.config.aligned_multimodal:
                raise ValueError("Fused classification requires aligned_multimodal=true.")
            if not features.modality_presence.all(dim=1).all():
                raise ValueError("Fused classification requires every configured modality for every sample.")
            metadata = batch.get("metadata")
            if (
                not isinstance(metadata, (list, tuple))
                or len(metadata) != features.modality_presence.shape[0]
                or any(
                    not isinstance(item, dict)
                    or item.get("alignment_verified") is not True
                    or not isinstance(item.get("alignment_id"), str)
                    or not item["alignment_id"].strip()
                    for item in metadata
                )
            ):
                raise ValueError(
                    "Fused classification requires per-sample metadata with alignment_verified=true "
                    "and a non-empty alignment_id."
                )
            target_indices = torch.arange(
                features.fused_embedding.shape[0], device=features.fused_embedding.device
            )
            vectors = features.fused_embedding
        else:
            modality = self.config.target_source
            vectors = features.projected_embeddings.get(modality)
            target_indices = features.modality_indices.get(modality)
            if vectors is None or target_indices is None:
                raise ValueError(f"No present {modality!r} examples are available for this task.")
        logits = self.classifier(vectors)
        if logits.ndim != 2 or logits.shape != (target_indices.numel(), self.config.num_classes):
            raise RuntimeError("Classification head returned an invalid logits shape.")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Classification head produced non-finite logits.")
        return ClassificationOutput(logits, target_indices, features)
