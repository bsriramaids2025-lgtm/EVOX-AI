"""Unified inference engine and deployment configuration for EVOX-AI."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from evox.utils.device import select_device


@dataclass(frozen=True)
class DeploymentConfig:
    """YAML configuration for EVOX-AI deployment and inference."""

    device: str = "cpu"
    batch_size: int = 32
    precision: str = "float32"
    quantization: str = "dynamic"
    compile_model: bool = False
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    checkpoint_dir: str = "experiments/phase23/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/deployment.yaml") -> "DeploymentConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Deployment config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        api = raw.get("api", {})
        return cls(
            device=str(raw.get("device", "cpu")),
            batch_size=int(raw.get("batch_size", 32)),
            precision=str(raw.get("precision", "float32")),
            quantization=str(raw.get("quantization", "dynamic")),
            compile_model=bool(raw.get("compile_model", False)),
            api_host=str(api.get("host", "127.0.0.1")),
            api_port=int(api.get("port", 8000)),
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase23/checkpoints")),
        )


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output from InferenceEngine."""

    predicted_classes: list[int]
    confidences: list[float]
    latency_ms: float


class InferenceEngine:
    """Unified inference engine supporting unimodal and multimodal models."""

    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        self.device = select_device(device)
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, *inputs: Any) -> PredictionResult:
        t0 = time.perf_counter()
        moved = [x.to(self.device) if isinstance(x, torch.Tensor) else x for x in inputs]
        logits = self.model(*moved)
        if not isinstance(logits, torch.Tensor):
            raise ValueError("Model must return a logits tensor.")
        probs = torch.softmax(logits, dim=-1)
        confs, preds = probs.max(dim=-1)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            predicted_classes=preds.cpu().tolist(),
            confidences=[float(c) for c in confs.cpu().tolist()],
            latency_ms=latency_ms,
        )
