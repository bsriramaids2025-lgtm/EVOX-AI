"""CIFAR-10 image classification, preprocessing, and checkpoint inference."""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"
)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def split_cifar10_training_indices(
    labels: list[int] | torch.Tensor,
    *,
    validation_per_class: int = 500,
    calibration_per_class: int = 500,
    seed: int = 2027,
) -> tuple[list[int], list[int], list[int]]:
    """Create deterministic, stratified, pairwise-disjoint train/val/cal splits."""
    label_values = torch.as_tensor(labels, dtype=torch.long)
    if label_values.ndim != 1 or not len(label_values) or (label_values < 0).any() or (label_values >= 10).any():
        raise ValueError("CIFAR-10 labels must be a non-empty vector containing class IDs 0..9.")
    for name, value in (("validation_per_class", validation_per_class), ("calibration_per_class", calibration_per_class)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    rng = torch.Generator().manual_seed(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    calibration_indices: list[int] = []
    for class_id in range(10):
        indices = torch.where(label_values == class_id)[0]
        needed = validation_per_class + calibration_per_class
        if len(indices) <= needed:
            raise ValueError(f"Class {class_id} needs more than {needed} examples to leave a training example.")
        shuffled = indices[torch.randperm(len(indices), generator=rng)].tolist()
        validation_indices.extend(shuffled[:validation_per_class])
        calibration_indices.extend(shuffled[validation_per_class:needed])
        train_indices.extend(shuffled[needed:])
    return train_indices, validation_indices, calibration_indices


class CIFAR10Classifier(nn.Module):
    """Small convolutional network trained from scratch for CIFAR-10 RGB images."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        if num_classes != len(CIFAR10_CLASSES):
            raise ValueError("CIFAR-10 classifier requires exactly 10 classes.")
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1:] != (3, 32, 32):
            raise ValueError("Expected normalized RGB images with shape (B, 3, 32, 32).")
        return self.classifier(self.features(inputs))


def preprocess_image(image: Any) -> torch.Tensor:
    """Convert an uploaded image or PIL image to normalized RGB ``(1,3,32,32)``."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        image = io.BytesIO(image)
    try:
        with Image.open(image) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
            array = np.array(rgb, dtype=np.float32, copy=True) / 255.0
    except Exception as exc:
        raise ValueError(f"Could not decode uploaded image: {exc}") from exc
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


@dataclass(frozen=True)
class ImageClassificationPrediction:
    class_id: int
    predicted_class: str
    confidence: float
    top5: tuple[dict[str, float | int | str], ...]
    latency_ms: float
    checkpoint_loaded: bool
    calibrated_confidence: float | None = None
    temperature: float | None = None
    is_ood: bool | None = None
    ood_threshold: float | None = None


@dataclass(frozen=True)
class ImageCalibration:
    """Temperature and confidence threshold fitted on held-out CIFAR-10 calibration data."""

    temperature: float
    ood_threshold: float
    target_id_coverage: float = 0.95
    checkpoint_sha256: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Calibration temperature must be positive and finite.")
        if not math.isfinite(self.ood_threshold) or not 0 <= self.ood_threshold <= 1:
            raise ValueError("OOD confidence threshold must be finite and within [0,1].")
        if not 0 < self.target_id_coverage < 1:
            raise ValueError("target_id_coverage must be within (0,1).")


class CalibrationArtifactError(ValueError):
    """Raised when calibration metadata is invalid or bound to other weights."""


def _validate_logits_labels(logits: torch.Tensor, labels: torch.Tensor) -> None:
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError("logits must have shape (N, C) with N > 0 and C >= 2.")
    if labels.ndim != 1 or len(labels) != len(logits) or labels.dtype not in (
        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
    ):
        raise ValueError("labels must be an integer tensor with shape (N,).")
    if not torch.isfinite(logits).all() or (labels < 0).any() or (labels >= logits.shape[1]).any():
        raise ValueError("logits must be finite and labels must be valid class indices.")


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, *, max_iter: int = 100) -> float:
    """Fit a positive scalar temperature by minimizing calibration-set NLL."""
    _validate_logits_labels(logits, labels)
    scaled_logits = logits.detach().to(dtype=torch.float64, device="cpu")
    targets = labels.detach().to(dtype=torch.long, device="cpu")
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.cross_entropy(scaled_logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(0.05, 20.0).item())


def expected_calibration_error(logits: torch.Tensor, labels: torch.Tensor, *, bins: int = 15) -> float:
    """Compute equal-width top-label ECE over ``bins`` confidence intervals."""
    _validate_logits_labels(logits, labels)
    if bins < 1:
        raise ValueError("bins must be positive.")
    probabilities = torch.softmax(logits.detach().float(), dim=1)
    confidence, prediction = probabilities.max(dim=1)
    correct = prediction.eq(labels.to(prediction.device)).float()
    edges = torch.linspace(0, 1, bins + 1, device=confidence.device)
    ece = torch.zeros((), device=confidence.device)
    for index in range(bins):
        mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if mask.any():
            ece += mask.float().mean() * (correct[mask].mean() - confidence[mask].mean()).abs()
    return float(ece.item())


def multiclass_brier_score(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean per-example multiclass Brier score (sum of squared class errors)."""
    _validate_logits_labels(logits, labels)
    probabilities = torch.softmax(logits.detach().float(), dim=1)
    targets = F.one_hot(labels.to(probabilities.device).long(), num_classes=logits.shape[1]).float()
    return float((probabilities - targets).square().sum(dim=1).mean().item())


def confidence_metrics(logits: torch.Tensor, labels: torch.Tensor, *, bins: int = 15) -> dict[str, float]:
    """Return NLL, top-1 accuracy, mean confidence, ECE, and Brier score."""
    _validate_logits_labels(logits, labels)
    probabilities = torch.softmax(logits.detach().float(), dim=1)
    return {
        "nll": float(F.cross_entropy(logits.detach().float(), labels.to(logits.device).long()).item()),
        "accuracy": float((probabilities.argmax(1) == labels.to(probabilities.device)).float().mean().item()),
        "mean_max_confidence": float(probabilities.max(1).values.mean().item()),
        "ece": expected_calibration_error(logits, labels, bins=bins),
        "brier_score": multiclass_brier_score(logits, labels),
    }


def ood_metrics(
    id_confidence: torch.Tensor | np.ndarray,
    ood_confidence: torch.Tensor | np.ndarray,
    *,
    threshold: float,
) -> dict[str, float | int]:
    """Evaluate low max-softmax confidence as the OOD score and decision rule."""
    id_values = np.asarray(torch.as_tensor(id_confidence).detach().cpu(), dtype=np.float64).reshape(-1)
    ood_values = np.asarray(torch.as_tensor(ood_confidence).detach().cpu(), dtype=np.float64).reshape(-1)
    if not len(id_values) or not len(ood_values) or not np.isfinite(id_values).all() or not np.isfinite(ood_values).all():
        raise ValueError("ID and OOD confidence values must be non-empty and finite.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be within [0,1].")
    labels = np.concatenate((np.zeros(len(id_values), dtype=np.int8), np.ones(len(ood_values), dtype=np.int8)))
    scores = np.concatenate((-id_values, -ood_values))
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "id_false_ood_rate": float(np.mean(id_values < threshold)),
        "ood_detection_rate": float(np.mean(ood_values < threshold)),
        "id_examples": int(len(id_values)),
        "ood_examples": int(len(ood_values)),
        "confidence_threshold": float(threshold),
    }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_image_calibration(
    path: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
) -> ImageCalibration:
    """Load calibration metadata and optionally bind it to model weights."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("format_version") != 1
            or payload.get("method") != "temperature_scaling"
        ):
            raise CalibrationArtifactError("Unsupported image calibration artifact.")
        calibration = ImageCalibration(
            temperature=float(payload["temperature"]),
            ood_threshold=float(payload["ood_threshold"]),
            target_id_coverage=float(payload.get("target_id_coverage", 0.95)),
            checkpoint_sha256=str(payload.get("checkpoint_sha256", "")),
        )
    except CalibrationArtifactError:
        raise
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise CalibrationArtifactError("Invalid image calibration artifact.") from exc
    if checkpoint_path is not None:
        observed = file_sha256(checkpoint_path)
        if not calibration.checkpoint_sha256 or calibration.checkpoint_sha256 != observed:
            raise CalibrationArtifactError("Calibration artifact does not match the configured CIFAR-10 checkpoint.")
    return calibration


def load_cifar10_checkpoint(path: str | Path, *, device: str | torch.device = "cpu") -> tuple[CIFAR10Classifier, dict[str, Any]]:
    """Load a Phase 26 state-dict checkpoint, validating its task and class order."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CIFAR-10 checkpoint not found: '{checkpoint_path}'.")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("dataset") != "cifar10" or payload.get("classes") != list(CIFAR10_CLASSES):
        raise ValueError("Checkpoint is not a compatible EVOX CIFAR-10 classifier checkpoint.")
    model = CIFAR10Classifier()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, payload


def predict_cifar10(
    model: CIFAR10Classifier,
    image: torch.Tensor,
    *,
    device: str | torch.device | None = None,
    checkpoint_loaded: bool = True,
    calibration: ImageCalibration | None = None,
) -> ImageClassificationPrediction:
    """Return the top prediction and up to five ranked probabilities."""
    if image.ndim != 4 or image.shape[1:] != (3, 32, 32) or image.shape[0] != 1:
        raise ValueError("Image inference expects one preprocessed image with shape (1, 3, 32, 32).")
    if not torch.isfinite(image).all():
        raise ValueError("Image input must contain only finite values.")
    target = torch.device(device) if device is not None else next(model.parameters()).device
    model = model.to(target).eval()
    if target.type == "cuda":
        torch.cuda.synchronize(target)
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(image.to(target))
        original_probabilities = torch.softmax(logits, dim=-1)[0]
        calibrated_probabilities = (
            torch.softmax(logits / calibration.temperature, dim=-1)[0]
            if calibration is not None else original_probabilities
        )
        raw_confidence = original_probabilities.max()
        calibrated_confidence = calibrated_probabilities.max()
        values, indices = torch.topk(calibrated_probabilities, k=5)
    if target.type == "cuda":
        torch.cuda.synchronize(target)
    latency = (time.perf_counter() - started) * 1000.0
    top5 = tuple(
        {"class_id": int(index), "class_name": CIFAR10_CLASSES[int(index)], "confidence": float(value)}
        for value, index in zip(values.cpu(), indices.cpu(), strict=True)
    )
    return ImageClassificationPrediction(
        class_id=int(indices[0]), predicted_class=CIFAR10_CLASSES[int(indices[0])],
        confidence=float(raw_confidence), top5=top5, latency_ms=latency,
        checkpoint_loaded=checkpoint_loaded,
        calibrated_confidence=float(calibrated_confidence) if calibration is not None else None,
        temperature=calibration.temperature if calibration is not None else None,
        is_ood=(float(calibrated_confidence) < calibration.ood_threshold) if calibration is not None else None,
        ood_threshold=calibration.ood_threshold if calibration is not None else None,
    )
