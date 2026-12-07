"""Unified public EVOX-AI multimodal model interface."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from evox.encoders.audio import LogMelAudioEncoder
from evox.encoders.image import ImageEncoder
from evox.encoders.text import TextEncoder
from evox.encoders.video import VideoEncoder
from evox.fusion import (
    CrossAttentionFusion,
    GatedMultimodalFusion,
    NormalizedConcatFusion,
    TransformerMultimodalFusion,
)
from evox.utils.device import select_device
from evox.vision import (
    ImageCalibration,
    ImageClassificationPrediction,
    load_cifar10_checkpoint,
    load_image_calibration,
    predict_cifar10,
)


@dataclass(frozen=True)
class EVOXPrediction:
    """Structured prediction output from EVOX.predict()."""

    predictions: list[int]
    confidences: list[float]
    used_modalities: tuple[str, ...]
    latency_ms: float
    checkpoint_loaded: bool
    is_ood: list[bool] = None  # type: ignore[assignment]


class EVOX(nn.Module):
    """Unified EVOX-AI system connecting encoders, fusion, and prediction head."""

    def __init__(
        self,
        *,
        modalities: tuple[str, ...] = ("image", "text"),
        embedding_dim: int = 64,
        num_classes: int = 4,
        fusion_type: str = "transformer",
        image_size: tuple[int, int] = (64, 64),
        vocab_size: int = 5000,
        max_length: int = 32,
        device: str = "cpu",
        checkpoint_loaded: bool = False,
        image_classifier: nn.Module | None = None,
        image_calibration: ImageCalibration | None = None,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.fusion_type = fusion_type
        self.target_device = select_device(device)
        self.checkpoint_loaded = checkpoint_loaded
        self.temperature = 1.0
        self.ood_threshold = 0.4
        # Keep the task-specific image head outside the generic multimodal
        # state_dict so legacy EVOX checkpoints retain their exact schema.
        object.__setattr__(self, "image_classifier", image_classifier)
        object.__setattr__(self, "image_calibration", image_calibration)

        self.encoders = nn.ModuleDict()
        if "image" in self.modalities:
            self.encoders["image"] = ImageEncoder(
                input_size=image_size, channels=(16, 32, 64), feature_dim=embedding_dim, use_batchnorm=True
            )
        if "audio" in self.modalities:
            self.encoders["audio"] = LogMelAudioEncoder(channels=(16, 32, 64), feature_dim=embedding_dim)
        if "text" in self.modalities:
            self.encoders["text"] = TextEncoder(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
                feature_dim=embedding_dim,
                max_length=max_length,
                num_heads=4,
                num_layers=2,
                feedforward_dim=embedding_dim * 2,
            )
        if "video" in self.modalities:
            frame_enc = ImageEncoder(
                input_size=image_size, channels=(16, 32), feature_dim=embedding_dim, use_batchnorm=True
            )
            self.encoders["video"] = VideoEncoder(frame_enc, temporal_modeling=True)

        if fusion_type == "transformer":
            self.fusion: nn.Module = TransformerMultimodalFusion(self.modalities, embedding_dim)
        elif fusion_type == "cross_attention":
            self.fusion = CrossAttentionFusion(self.modalities, embedding_dim)
        elif fusion_type == "gated":
            self.fusion = GatedMultimodalFusion(self.modalities, embedding_dim)
        else:
            self.fusion = NormalizedConcatFusion(self.modalities, embedding_dim)

        self.head = nn.Linear(embedding_dim, num_classes)
        self.to(self.target_device)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/evox.yaml",
        *,
        checkpoint_path: str | Path | None = None,
        strict_checkpoint: bool = False,
    ) -> "EVOX":
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"EVOX config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        ckpt_loaded = False
        model = cls(
            modalities=tuple(raw.get("modalities", ["image", "text"])),
            embedding_dim=int(raw.get("embedding_dim", 64)),
            num_classes=int(raw.get("num_classes", 4)),
            fusion_type=str(raw.get("fusion_type", "transformer")),
            image_size=tuple(raw.get("image_size", [64, 64])),
            vocab_size=int(raw.get("vocab_size", 5000)),
            max_length=int(raw.get("max_length", 32)),
            device=str(raw.get("device", "cpu")),
            checkpoint_loaded=False,
        )
        ckpt = checkpoint_path or raw.get("checkpoint_path")
        if ckpt:
            ckpt_file = Path(ckpt)
            if ckpt_file.is_file():
                state = torch.load(ckpt_file, map_location=model.target_device, weights_only=True)
                model.load_state_dict(state)
                ckpt_loaded = True
            elif strict_checkpoint:
                raise FileNotFoundError(f"Required EVOX checkpoint not found: '{ckpt_file}'.")
        model.checkpoint_loaded = ckpt_loaded
        image_ckpt = raw.get("image_checkpoint_path")
        if image_ckpt and Path(image_ckpt).is_file():
            classifier, _ = load_cifar10_checkpoint(image_ckpt, device=model.target_device)
            object.__setattr__(model, "image_classifier", classifier)
            calibration_path = raw.get("image_calibration_path")
            if calibration_path and Path(calibration_path).is_file():
                calibration = load_image_calibration(calibration_path, checkpoint_path=image_ckpt)
                object.__setattr__(model, "image_calibration", calibration)
        return model

    def predict_image(self, image: torch.Tensor) -> ImageClassificationPrediction:
        """Classify one image with the trained CIFAR-10 head, if configured."""
        if self.image_classifier is None:
            raise RuntimeError("No trained CIFAR-10 checkpoint is loaded into EVOX.")
        return predict_cifar10(
            self.image_classifier,
            image,
            device=self.target_device,
            calibration=self.image_calibration,
        )

    @torch.no_grad()
    def predict(
        self,
        *,
        image: torch.Tensor | None = None,
        audio: torch.Tensor | None = None,
        text: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        video: torch.Tensor | None = None,
        video_mask: torch.Tensor | None = None,
    ) -> EVOXPrediction:
        self.eval()
        t0 = time.perf_counter()
        provided: dict[str, Any] = {
            "image": image,
            "audio": audio,
            "text": text,
            "video": video,
        }
        present_mods = [m for m in self.modalities if provided.get(m) is not None]
        if not present_mods:
            raise ValueError("At least one configured modality tensor must be provided to predict().")

        batch_size = provided[present_mods[0]].shape[0]
        embs: dict[str, torch.Tensor] = {}
        presence = torch.zeros((batch_size, len(self.modalities)), dtype=torch.bool, device=self.target_device)

        for idx, mod in enumerate(self.modalities):
            val = provided.get(mod)
            if val is None:
                embs[mod] = torch.zeros((batch_size, self.embedding_dim), device=self.target_device)
                continue
            presence[:, idx] = True
            t_val = val.to(self.target_device)
            if mod == "text":
                mk = text_mask.to(self.target_device) if text_mask is not None else None
                embs[mod] = self.encoders[mod](t_val, mk)
            elif mod == "video":
                mk = (
                    video_mask.to(self.target_device)
                    if video_mask is not None
                    else torch.ones(t_val.shape[:2], dtype=torch.bool, device=self.target_device)
                )
                embs[mod] = self.encoders[mod](t_val, mk)
            else:
                embs[mod] = self.encoders[mod](t_val)

        fused = self.fusion(embs, presence, self.modalities)
        logits = self.head(fused) / max(self.temperature, 1e-4)
        probs = torch.softmax(logits, dim=-1)
        confs, preds = probs.max(dim=-1)
        conf_list = [float(c) for c in confs.cpu().tolist()]
        return EVOXPrediction(
            predictions=preds.cpu().tolist(),
            confidences=conf_list,
            used_modalities=tuple(present_mods),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            checkpoint_loaded=self.checkpoint_loaded,
            is_ood=[c < self.ood_threshold for c in conf_list],
        )
