"""Validated experiment and training configuration."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from evox.models.config import MODEL_MODALITIES, ModelConfig


class TrainingConfigError(ValueError):
    """Raised when training or task configuration is invalid."""


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for one dataset/task experiment."""

    dataset_name: str
    task_name: str
    num_classes: int
    model: ModelConfig
    target_source: str = "image"
    class_to_index: dict[int | str, int] | None = None
    aligned_multimodal: bool = False
    epochs: int = 10
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False
    drop_last: bool = False
    optimizer: str = "adamw"
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    optimizer_momentum: float = 0.9
    scheduler: str = "none"
    scheduler_step_size: int = 10
    scheduler_gamma: float = 0.1
    scheduler_min_lr: float = 0.0
    scheduler_patience: int = 2
    scheduler_monitor: str = "loss"
    loss: str = "cross_entropy"
    gradient_clip_norm: float | None = 1.0
    mixed_precision: bool = False
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0
    monitor_metric: str = "f1"
    metric_average: str = "macro"
    checkpoint_dir: str = "experiments/checkpoints"
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise TrainingConfigError("dataset_name must be a non-empty string.")
        if not isinstance(self.task_name, str) or not self.task_name.strip():
            raise TrainingConfigError("task_name must be a non-empty string.")
        for name, value, minimum in (
            ("num_classes", self.num_classes, 2),
            ("epochs", self.epochs, 1),
            ("batch_size", self.batch_size, 1),
            ("num_workers", self.num_workers, 0),
            ("seed", self.seed, 0),
            ("scheduler_step_size", self.scheduler_step_size, 1),
            ("scheduler_patience", self.scheduler_patience, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise TrainingConfigError(f"{name} must be an integer >= {minimum}.")
        for name, value, minimum, inclusive in (
            ("learning_rate", self.learning_rate, 0.0, False),
            ("weight_decay", self.weight_decay, 0.0, True),
            ("optimizer_momentum", self.optimizer_momentum, 0.0, True),
            ("scheduler_gamma", self.scheduler_gamma, 0.0, False),
            ("scheduler_min_lr", self.scheduler_min_lr, 0.0, True),
            ("early_stopping_min_delta", self.early_stopping_min_delta, 0.0, True),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise TrainingConfigError(f"{name} must be a finite number.")
            if value < minimum or (not inclusive and value == minimum):
                relation = "non-negative" if inclusive else "positive"
                raise TrainingConfigError(f"{name} must be {relation}.")
        if self.scheduler_gamma >= 1.0:
            raise TrainingConfigError("scheduler_gamma must be in (0,1).")
        if self.optimizer_momentum >= 1.0:
            raise TrainingConfigError("optimizer_momentum must be in [0,1).")
        if self.gradient_clip_norm is not None and (
            isinstance(self.gradient_clip_norm, bool)
            or not isinstance(self.gradient_clip_norm, (int, float))
            or not math.isfinite(self.gradient_clip_norm)
            or self.gradient_clip_norm <= 0
        ):
            raise TrainingConfigError("gradient_clip_norm must be positive and finite or null.")
        if self.early_stopping_patience is not None and (
            isinstance(self.early_stopping_patience, bool)
            or not isinstance(self.early_stopping_patience, int)
            or self.early_stopping_patience < 1
        ):
            raise TrainingConfigError("early_stopping_patience must be a positive integer or null.")
        if not all(isinstance(v, bool) for v in (self.pin_memory, self.drop_last, self.mixed_precision, self.aligned_multimodal)):
            raise TrainingConfigError("pin_memory, drop_last, mixed_precision, and aligned_multimodal must be booleans.")
        if self.optimizer not in ("adam", "adamw", "sgd"):
            raise TrainingConfigError("optimizer must be 'adam', 'adamw', or 'sgd'.")
        if self.scheduler not in ("none", "step", "cosine", "plateau"):
            raise TrainingConfigError("scheduler must be 'none', 'step', 'cosine', or 'plateau'.")
        if self.loss != "cross_entropy":
            raise TrainingConfigError("Only multiclass 'cross_entropy' loss is currently supported.")
        if self.monitor_metric not in ("validation_loss", "accuracy", "precision", "recall", "f1"):
            raise TrainingConfigError("monitor_metric must be validation_loss, accuracy, precision, recall, or f1.")
        if self.scheduler_monitor not in ("loss", "accuracy", "precision", "recall", "f1"):
            raise TrainingConfigError("scheduler_monitor must be loss, accuracy, precision, recall, or f1.")
        if self.metric_average not in ("macro", "micro", "weighted"):
            raise TrainingConfigError("metric_average must be macro, micro, or weighted.")
        if self.device not in ("auto", "cpu", "cuda"):
            raise TrainingConfigError("device must be 'auto', 'cpu', or 'cuda'.")
        if not isinstance(self.checkpoint_dir, str) or not self.checkpoint_dir.strip():
            raise TrainingConfigError("checkpoint_dir must be a non-empty path.")
        if self.target_source not in (*MODEL_MODALITIES, "fused"):
            raise TrainingConfigError(f"target_source must be one of {MODEL_MODALITIES} or 'fused'.")
        if not isinstance(self.model, ModelConfig):
            raise TrainingConfigError("model must be a validated ModelConfig.")
        if self.target_source == "fused":
            if not self.aligned_multimodal:
                raise TrainingConfigError(
                    "Fused supervised training requires aligned_multimodal=true and genuinely paired data."
                )
            if len(self.model.modalities) < 2:
                raise TrainingConfigError("Fused training requires at least two enabled modalities.")
        elif self.target_source not in self.model.modalities:
            raise TrainingConfigError("target_source must be enabled in the model configuration.")
        if self.class_to_index is not None:
            if not isinstance(self.class_to_index, dict):
                raise TrainingConfigError("class_to_index must be a mapping or null.")
            values = []
            for label, index in self.class_to_index.items():
                if isinstance(label, bool) or not isinstance(label, (int, str)):
                    raise TrainingConfigError("class_to_index keys must be integer or string labels.")
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self.num_classes:
                    raise TrainingConfigError("class_to_index values must be class IDs in [0,num_classes).")
                values.append(index)
            if sorted(values) != list(range(self.num_classes)):
                raise TrainingConfigError("class_to_index values must map every class exactly once.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainingConfig:
        if not isinstance(raw, dict):
            raise TrainingConfigError("Training configuration must be a YAML mapping.")
        if "training" in raw:
            raw = raw["training"]
            if not isinstance(raw, dict):
                raise TrainingConfigError("training must be a mapping.")
        scheduler = raw.get("scheduler", "none")
        if isinstance(scheduler, dict):
            scheduler_section = scheduler
            scheduler_name = scheduler.get("name", "none")
        elif isinstance(scheduler, str):
            scheduler_section = {}
            scheduler_name = scheduler
        else:
            raise TrainingConfigError("scheduler must be a name or mapping.")
        optimizer = raw.get("optimizer", "adamw")
        if isinstance(optimizer, dict):
            optimizer_section = optimizer
            optimizer_name = optimizer.get("name", "adamw")
        elif isinstance(optimizer, str):
            optimizer_section = {}
            optimizer_name = optimizer
        else:
            raise TrainingConfigError("optimizer must be a name or mapping.")
        early = raw.get("early_stopping", {})
        if isinstance(early, bool):
            early = {"patience": 5 if early else None}
        if not isinstance(early, dict):
            raise TrainingConfigError("early_stopping must be a boolean or mapping.")
        model = raw.get("model", {})
        model_config = model if isinstance(model, ModelConfig) else ModelConfig.from_dict(model)
        return cls(
            dataset_name=raw.get("dataset_name", ""),
            task_name=raw.get("task_name", ""),
            num_classes=raw.get("num_classes", 0),
            model=model_config,
            target_source=raw.get("target_source", "image"),
            class_to_index=raw.get("class_to_index"),
            aligned_multimodal=raw.get("aligned_multimodal", False),
            epochs=raw.get("epochs", 10),
            batch_size=raw.get("batch_size", 32),
            num_workers=raw.get("num_workers", 0),
            pin_memory=raw.get("pin_memory", False),
            drop_last=raw.get("drop_last", False),
            optimizer=optimizer_name,
            learning_rate=optimizer_section.get("learning_rate", raw.get("learning_rate", 3e-4)),
            weight_decay=optimizer_section.get("weight_decay", raw.get("weight_decay", 1e-4)),
            optimizer_momentum=optimizer_section.get("momentum", raw.get("optimizer_momentum", 0.9)),
            scheduler=scheduler_name,
            scheduler_step_size=scheduler_section.get("step_size", 10),
            scheduler_gamma=scheduler_section.get("gamma", 0.1),
            scheduler_min_lr=scheduler_section.get("min_lr", 0.0),
            scheduler_patience=scheduler_section.get("patience", 2),
            scheduler_monitor=scheduler_section.get("monitor", "loss"),
            loss=raw.get("loss", "cross_entropy"),
            gradient_clip_norm=raw.get("gradient_clip_norm", 1.0),
            mixed_precision=raw.get("mixed_precision", False),
            early_stopping_patience=early.get("patience"),
            early_stopping_min_delta=early.get("min_delta", 0.0),
            monitor_metric=early.get("monitor", raw.get("monitor_metric", "f1")),
            metric_average=raw.get("metric_average", "macro"),
            checkpoint_dir=raw.get("checkpoint_dir", "experiments/checkpoints"),
            seed=raw.get("seed", 42),
            device=raw.get("device", "auto"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        config_path = Path(path)
        try:
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise TrainingConfigError(f"Cannot read training config '{config_path}': {exc}") from exc
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible mapping for experiment provenance."""
        return asdict(self)
