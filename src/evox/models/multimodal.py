"""Configurable multimodal encoders, projections, and masked fusion."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from evox.encoders import AudioEncoder, ImageEncoder, TextEncoder, VideoEncoder
from evox.fusion.modules import BaseFusion, ConcatenationFusion, MaskedMeanFusion
from evox.models.config import MODEL_MODALITIES, ModelConfig


@dataclass
class MultimodalOutput:
    """Structured model result.

    Per-modality maps store only rows where the modality is present;
    ``modality_indices[name]`` maps those rows back to the original batch.
    ``fused_embedding`` is full-batch ``(B,D)``. ``modality_presence`` is bool
    ``(B,M)`` in ``modalities`` order.
    """

    modality_embeddings: dict[str, torch.Tensor]
    projected_embeddings: dict[str, torch.Tensor]
    modality_indices: dict[str, torch.Tensor]
    modality_presence: torch.Tensor
    modalities: tuple[str, ...]
    fused_embedding: torch.Tensor
    embedding_dim: int
    diagnostics: dict[str, Any]


class ModalityProjection(nn.Module):
    """Map one encoder's feature size into the common embedding space."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float, normalization: str) -> None:
        super().__init__()
        if any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in (input_dim, output_dim)):
            raise ValueError("Projection dimensions must be positive integers.")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1).")
        if normalization not in ("layernorm", "none"):
            raise ValueError("normalization must be 'layernorm' or 'none'.")
        if normalization == "layernorm" and output_dim < 2:
            raise ValueError("output_dim must be at least 2 when LayerNorm is enabled.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.linear = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim) if normalization == "layernorm" else nn.Identity()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Projection input must have shape (B,{self.input_dim}).")
        if features.dtype != torch.float32 or not torch.isfinite(features).all():
            raise ValueError("Projection input must be finite float32 features.")
        return self.norm(self.dropout(self.linear(features)))


class MultimodalModel(nn.Module):
    """Encode Phase 06 batches and fuse only modalities present per sample.

    The forward input is the mapping returned by Phase 06 collation, containing
    ``modalities``, ``masks`` and ``modality_presence``. Model inputs must be on
    the same device as model parameters. Phase 06 masks/presence may remain on
    CPU; they are moved to the data device inside the forward pass.
    """

    def __init__(self, config: ModelConfig | dict[str, Any]) -> None:
        super().__init__()
        self.config = config if isinstance(config, ModelConfig) else ModelConfig.from_dict(config)
        self.modalities = tuple(self.config.modalities)
        self.embedding_dim = self.config.embedding_dim
        self.encoders = nn.ModuleDict()
        self.projections = nn.ModuleDict()

        feature_dims = {
            "image": self.config.image_feature_dim,
            "audio": self.config.audio_feature_dim,
            "text": self.config.text_feature_dim,
            "video": self.config.video_feature_dim,
        }
        for modality in self.modalities:
            if modality == "image":
                encoder = ImageEncoder(
                    self.config.image_input_channels,
                    self.config.image_input_size,
                    self.config.image_channels,
                    self.config.image_feature_dim,
                )
            elif modality == "audio":
                encoder = AudioEncoder(
                    self.config.audio_input_channels,
                    self.config.audio_channels,
                    self.config.audio_feature_dim,
                )
            elif modality == "text":
                encoder = TextEncoder(
                    vocab_size=self.config.text_vocab_size,
                    embedding_dim=self.config.text_embedding_dim,
                    feature_dim=self.config.text_feature_dim,
                    max_length=self.config.text_max_length,
                    num_heads=self.config.text_num_heads,
                    num_layers=self.config.text_num_layers,
                    feedforward_dim=self.config.text_feedforward_dim,
                    dropout=self.config.dropout,
                    pad_token_id=self.config.text_pad_token_id,
                )
            elif modality == "video":
                frame_encoder = ImageEncoder(
                    self.config.video_input_channels,
                    self.config.video_input_size,
                    self.config.video_channels,
                    self.config.video_feature_dim,
                )
                encoder = VideoEncoder(frame_encoder)
            else:  # ModelConfig validates this; retain a defensive guard.
                raise ValueError(f"Unsupported modality {modality!r}.")
            self.encoders[modality] = encoder
            self.projections[modality] = ModalityProjection(
                feature_dims[modality],
                self.config.embedding_dim,
                self.config.dropout,
                self.config.normalization,
            )

        if self.config.fusion == "concat":
            self.fusion: BaseFusion = ConcatenationFusion(
                self.modalities,
                self.config.embedding_dim,
                self.config.dropout,
                self.config.normalization,
            )
        else:
            self.fusion = MaskedMeanFusion(
                self.modalities, self.config.embedding_dim, self.config.normalization
            )

    @staticmethod
    def _mapping(batch: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        value = batch.get(key)
        if not isinstance(value, Mapping):
            raise ValueError(f"Model input must contain a '{key}' mapping.")
        return value

    def forward(self, batch: Mapping[str, Any]) -> MultimodalOutput:
        if not isinstance(batch, Mapping):
            raise ValueError("MultimodalModel expects a Phase 06 batch mapping.")
        inputs = self._mapping(batch, "modalities")
        masks = self._mapping(batch, "masks")
        supplied_presence = self._mapping(batch, "modality_presence")
        if not inputs:
            raise ValueError("Batch contains no modalities.")
        unexpected = set(inputs) - set(MODEL_MODALITIES)
        if unexpected:
            raise ValueError(f"Batch contains unknown modalities: {sorted(unexpected)}.")
        disabled = set(inputs) - set(self.modalities)
        if disabled:
            raise ValueError(f"Batch contains modalities disabled in model config: {sorted(disabled)}.")
        unexpected_presence = set(supplied_presence) - set(self.modalities)
        if unexpected_presence:
            raise ValueError(
                f"Batch contains presence indicators for disabled modalities: {sorted(unexpected_presence)}."
            )

        first = next(iter(inputs.values()))
        if not isinstance(first, torch.Tensor) or first.ndim < 2 or first.shape[0] < 1:
            raise ValueError("Each modality batch must be a non-empty tensor with a batch dimension.")
        batch_size = first.shape[0]
        model_device = next(self.parameters()).device
        data_device = first.device
        if data_device != model_device:
            raise ValueError(f"Model parameters are on {model_device}, but batch tensors are on {data_device}.")

        presence_columns: list[torch.Tensor] = []
        encoded: dict[str, torch.Tensor] = {}
        projected: dict[str, torch.Tensor] = {}
        row_indices: dict[str, torch.Tensor] = {}
        dense_projected: dict[str, torch.Tensor] = {}

        for modality, tensor in inputs.items():
            if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2 or tensor.shape[0] != batch_size:
                raise ValueError(f"{modality} input must be a tensor with batch size {batch_size}.")
            if tensor.device != data_device:
                raise ValueError("All modality tensors must be on the same device.")
        for modality in self.modalities:
            presence_value = supplied_presence.get(modality)
            if modality in inputs and presence_value is None:
                raise ValueError(f"Batch is missing modality_presence[{modality!r}].")
            if presence_value is None:
                present = torch.zeros(batch_size, dtype=torch.bool, device=data_device)
            else:
                if (
                    not isinstance(presence_value, torch.Tensor)
                    or presence_value.shape != (batch_size,)
                    or presence_value.dtype != torch.bool
                ):
                    raise ValueError(f"modality_presence[{modality!r}] must be bool (B,).")
                present = presence_value.to(device=data_device)
            presence_columns.append(present)

            if modality not in inputs or not bool(present.any()):
                continue
            indices = present.nonzero(as_tuple=False).squeeze(1)
            value = inputs[modality].index_select(0, indices)
            if modality == "audio":
                mask = masks.get("audio")
                features = self.encoders[modality](value, self._select_mask(mask, indices, batch_size, data_device, "audio"))
            elif modality == "text":
                mask = masks.get("text")
                features = self.encoders[modality](value, self._select_mask(mask, indices, batch_size, data_device, "text"))
            elif modality == "video":
                mask = masks.get("video")
                features = self.encoders[modality](value, self._select_mask(mask, indices, batch_size, data_device, "video"))
            else:
                features = self.encoders[modality](value)
            if features.ndim != 2 or features.shape != (indices.numel(), self.encoders[modality].embedding_dim):
                raise ValueError(f"{modality} encoder returned an invalid feature shape {tuple(features.shape)}.")
            if not torch.isfinite(features).all():
                raise ValueError(f"{modality} encoder produced non-finite features.")
            # Keep the public embedding/fusion contract float32 even when the
            # encoder and linear projection execute under CUDA autocast.
            features = features.float()
            projected_features = self.projections[modality](features).float()
            if not torch.isfinite(projected_features).all():
                raise ValueError(f"{modality} projection produced non-finite features.")
            encoded[modality] = features
            projected[modality] = projected_features
            row_indices[modality] = indices
            dense = projected_features.new_zeros((batch_size, self.embedding_dim))
            dense = dense.index_copy(0, indices, projected_features)
            dense_projected[modality] = dense

        presence_matrix = torch.stack(presence_columns, dim=1)
        if not presence_matrix.any(dim=1).all():
            raise ValueError("Every batch sample must have at least one available enabled modality.")
        # Dense zero placeholders exist only inside the fusion call and are
        # always paired with false mask bits; output embeddings stay compact.
        for modality in self.modalities:
            if modality not in dense_projected:
                dense_projected[modality] = torch.zeros(
                    (batch_size, self.embedding_dim), device=data_device, dtype=torch.float32
                )
        fused = self.fusion(dense_projected, presence_matrix, self.modalities).float()
        if fused.shape != (batch_size, self.embedding_dim) or not torch.isfinite(fused).all():
            raise ValueError("Fusion returned invalid shape or non-finite values.")
        return MultimodalOutput(
            modality_embeddings=encoded,
            projected_embeddings=projected,
            modality_indices=row_indices,
            modality_presence=presence_matrix,
            modalities=self.modalities,
            fused_embedding=fused,
            embedding_dim=self.embedding_dim,
            diagnostics={"present_counts": presence_matrix.sum(dim=0)},
        )

    @staticmethod
    def _select_mask(
        mask: Any,
        indices: torch.Tensor,
        batch_size: int,
        device: torch.device,
        modality: str,
    ) -> torch.Tensor:
        if (
            not isinstance(mask, torch.Tensor)
            or mask.ndim != 2
            or mask.shape[0] != batch_size
            or mask.dtype != torch.bool
        ):
            raise ValueError(f"masks[{modality!r}] must be a bool (B,L/F) tensor.")
        return mask.to(device=device).index_select(0, indices)
