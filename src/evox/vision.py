"""CIFAR-10 image classification, preprocessing, and checkpoint inference."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"
)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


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
        probabilities = torch.softmax(logits, dim=-1)[0]
        values, indices = torch.topk(probabilities, k=5)
    if target.type == "cuda":
        torch.cuda.synchronize(target)
    latency = (time.perf_counter() - started) * 1000.0
    top5 = tuple(
        {"class_id": int(index), "class_name": CIFAR10_CLASSES[int(index)], "confidence": float(value)}
        for value, index in zip(values.cpu(), indices.cpu(), strict=True)
    )
    return ImageClassificationPrediction(
        class_id=int(indices[0]), predicted_class=CIFAR10_CLASSES[int(indices[0])],
        confidence=float(values[0]), top5=top5, latency_ms=latency,
        checkpoint_loaded=checkpoint_loaded,
    )
