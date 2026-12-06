"""Reusable supervised training, validation, and experiment orchestration."""

from __future__ import annotations

import json
import os
import random
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from evox.data.adapters import BenchmarkLoadResult
from evox.data.pipeline import MultimodalCollator, UnifiedDataPipeline, _seed_worker
from evox.evaluation.metrics import compute_classification_metrics
from evox.models import MultimodalModel
from evox.training.checkpoint import CHECKPOINT_VERSION, CheckpointError, CheckpointManager
from evox.training.config import TrainingConfig
from evox.training.heads import ClassificationOutput, ClassificationTaskModel
from evox.training.history import EpochRecord, TrainingHistory
from evox.utils.device import select_device
from evox.utils.logging import get_logger
from evox.utils.reproducibility import set_seed


def build_task_model(config: TrainingConfig) -> ClassificationTaskModel:
    """Seed initial weights and create a model/head for exactly one task."""
    set_seed(config.seed)
    return ClassificationTaskModel(MultimodalModel(config.model), config)


def build_training_dataloader(
    data: BenchmarkLoadResult | list[Any],
    pipeline: UnifiedDataPipeline,
    config: TrainingConfig,
    *,
    split: str,
    training: bool,
    root_dir: str | Path | None = None,
) -> DataLoader:
    """Build a reproducibly shuffled loader using Phase 06 dataset/collation APIs."""
    if isinstance(data, BenchmarkLoadResult):
        if data.dataset_name != config.dataset_name:
            raise ValueError(
                f"Configured dataset {config.dataset_name!r} does not match "
                f"benchmark {data.dataset_name!r}."
            )
        try:
            samples = data.splits[split]
        except KeyError as exc:
            raise ValueError(f"Benchmark has no split {split!r}.") from exc
        root_dir = data.root_dir
    else:
        samples = data
    dataset = pipeline.build_dataset(samples, root_dir=root_dir)
    generator = torch.Generator().manual_seed(config.seed + (0 if training else 1))
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=training,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=config.drop_last if training else False,
        collate_fn=MultimodalCollator(
            pad_token_id=pipeline.config.pad_token_id,
            missing_policy=pipeline.config.missing_modality_policy,
        ),
        generator=generator,
        worker_init_fn=_seed_worker,
    )


class TrainingEngine:
    """Train and validate a task-specific classifier over Phase 07 features."""

    def __init__(
        self,
        config: TrainingConfig,
        model: ClassificationTaskModel | None = None,
        *,
        ewc: Any | None = None,
        lwf_teacher: nn.Module | None = None,
        lwf_temperature: float = 2.0,
        lwf_weight: float = 1.0,
    ) -> None:
        self.config = config
        self.device = select_device(config.device)
        set_seed(config.seed)
        self.model = model if model is not None else build_task_model(config)
        if self.model.config != config:
            raise ValueError("TrainingEngine config must match the classification task model config.")
        self.model.to(self.device)
        self.optimizer = self._make_optimizer()
        self.scheduler = self._make_scheduler()
        self.amp_enabled = bool(config.mixed_precision and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.criterion = nn.CrossEntropyLoss()
        self.ewc = ewc
        self.lwf_teacher = lwf_teacher
        if self.lwf_teacher is not None:
            self.lwf_teacher.to(self.device)
            self.lwf_teacher.eval()
            for p in self.lwf_teacher.parameters():
                p.requires_grad = False
        self.lwf_temperature = float(lwf_temperature)
        self.lwf_weight = float(lwf_weight)
        self.checkpoints = CheckpointManager(config.checkpoint_dir)
        self.history = TrainingHistory()
        self.start_epoch = 1
        self.best_validation_metric: float | None = None
        self.epochs_without_improvement = 0
        self._training_sample_ids: set[str] = set()
        self._validation_sample_ids: set[str] = set()
        self._pending_loader_rng_states: dict[str, torch.Tensor] = {}
        self._active_loaders: dict[str, Any] = {}
        self.logger = get_logger(
            f"training.{config.dataset_name}.{config.task_name}",
            log_file=Path(config.checkpoint_dir) / "training.log",
        )
        if config.mixed_precision and not self.amp_enabled:
            self.logger.info("Mixed precision requested on CPU; using full precision.")

    def _make_optimizer(self) -> torch.optim.Optimizer:
        parameters = self.model.parameters()
        if self.config.optimizer == "adam":
            return torch.optim.Adam(
                parameters,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        if self.config.optimizer == "sgd":
            return torch.optim.SGD(
                parameters,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                momentum=self.config.optimizer_momentum,
            )
        return torch.optim.AdamW(
            parameters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def _make_scheduler(self):
        name = self.config.scheduler
        if name == "none":
            return None
        if name == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.scheduler_step_size,
                gamma=self.config.scheduler_gamma,
            )
        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.epochs,
                eta_min=self.config.scheduler_min_lr,
            )
        mode = "min" if self.config.scheduler_monitor == "loss" else "max"
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode=mode,
            factor=self.config.scheduler_gamma,
            patience=self.config.scheduler_patience,
            min_lr=self.config.scheduler_min_lr,
        )

    def _autocast(self):
        if self.amp_enabled:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return torch.autocast(device_type=self.device.type, enabled=False)

    @staticmethod
    def _move_to_device(value: Any, device: torch.device) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(device=device, non_blocking=(device.type == "cuda"))
        if isinstance(value, dict):
            return {key: TrainingEngine._move_to_device(item, device) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(TrainingEngine._move_to_device(item, device) for item in value)
        if isinstance(value, list):
            return [TrainingEngine._move_to_device(item, device) for item in value]
        return value

    def _check_batch_identity(self, batch: Mapping[str, Any], mode: str) -> None:
        dataset = batch.get("dataset_name")
        if dataset is not None and dataset != self.config.dataset_name:
            raise ValueError(
                f"Batch dataset {dataset!r} does not match configured dataset {self.config.dataset_name!r}."
            )
        split_values = batch.get("splits", [])
        if not isinstance(split_values, (list, tuple)):
            raise ValueError("Batch splits metadata must be a list or tuple.")
        known = {value for value in split_values if value is not None}
        if mode == "train" and known - {"train"}:
            raise ValueError(f"Training loader contains non-training split metadata: {sorted(known)}.")
        if mode == "validation" and "test" in known:
            raise ValueError("Test partition must not be used for validation or model selection.")
        if mode == "test" and known - {"test"}:
            raise ValueError(f"Test evaluation received non-test split metadata: {sorted(known)}.")
        ids = batch.get("sample_ids")
        if ids is not None:
            if not isinstance(ids, (list, tuple)) or any(not isinstance(item, str) for item in ids):
                raise ValueError("sample_ids metadata must contain strings.")
            if mode == "train":
                self._training_sample_ids.update(ids)
            elif mode == "validation":
                overlap = self._training_sample_ids.intersection(ids)
                if overlap:
                    raise ValueError(f"Evaluation data overlaps training sample IDs: {sorted(overlap)[:5]}.")
                self._validation_sample_ids.update(ids)
            elif mode == "test":
                overlap = self._training_sample_ids.union(self._validation_sample_ids).intersection(ids)
                if overlap:
                    raise ValueError(
                        f"Test data overlaps training or validation sample IDs: {sorted(overlap)[:5]}."
                    )

    @property
    def training_sample_ids(self) -> frozenset[str]:
        """IDs observed in optimizer-updating passes, exposed for provenance checks."""
        return frozenset(self._training_sample_ids)

    @property
    def validation_sample_ids(self) -> frozenset[str]:
        """IDs observed in validation passes, exposed for provenance checks."""
        return frozenset(self._validation_sample_ids)

    def _encode_targets(self, batch: Mapping[str, Any], output: ClassificationOutput) -> torch.Tensor:
        labels = batch.get("labels")
        indices = output.target_indices
        if isinstance(labels, torch.Tensor):
            if labels.ndim != 1 or labels.shape[0] != output.model_output.modality_presence.shape[0]:
                raise ValueError("Integer labels must have shape (B,).")
            if labels.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise ValueError("Classification labels must use an integer tensor dtype.")
            selected = labels.to(device=self.device).index_select(0, indices)
            if self.config.class_to_index is not None:
                mapped: list[int] = []
                for label in selected.tolist():
                    if label not in self.config.class_to_index:
                        raise ValueError(f"Label {label!r} is missing from class_to_index.")
                    mapped.append(self.config.class_to_index[label])
                targets = torch.tensor(mapped, dtype=torch.long, device=self.device)
            else:
                targets = selected.to(dtype=torch.long)
        elif isinstance(labels, (list, tuple)):
            batch_size = output.model_output.modality_presence.shape[0]
            if len(labels) != batch_size:
                raise ValueError("Label list length must match batch size.")
            selected_rows = indices.detach().cpu().tolist()
            selected = [labels[row] for row in selected_rows]
            if self.config.class_to_index is None:
                if any(isinstance(label, bool) or not isinstance(label, int) for label in selected):
                    raise ValueError("String labels require a complete class_to_index mapping.")
                targets = torch.tensor(selected, dtype=torch.long, device=self.device)
            else:
                missing = [label for label in selected if label not in self.config.class_to_index]
                if missing:
                    raise ValueError(f"Labels are missing from class_to_index: {missing[:5]}.")
                targets = torch.tensor(
                    [self.config.class_to_index[label] for label in selected],
                    dtype=torch.long,
                    device=self.device,
                )
        else:
            raise ValueError("Batch labels must be an integer tensor or a list/tuple of class labels.")
        if targets.numel() != output.logits.shape[0]:
            raise ValueError("Selected labels and classifier logits are not aligned.")
        if not targets.numel() or (targets < 0).any() or (targets >= self.config.num_classes).any():
            raise ValueError(f"Labels must be within [0,{self.config.num_classes}).")
        return targets

    def _run_epoch(self, loader, *, training: bool, mode: str) -> dict[str, float]:
        if mode not in ("train", "validation", "test"):
            raise ValueError("mode must be train, validation, or test.")
        previous_mode = self.model.training
        self.model.train(training)
        total_loss = 0.0
        count = 0
        y_true: list[int] = []
        y_pred: list[int] = []
        try:
            context = torch.enable_grad() if training else torch.inference_mode()
            with context:
                for batch in loader:
                    if not isinstance(batch, Mapping):
                        raise ValueError("Training loaders must yield Phase 06 batch mappings.")
                    self._check_batch_identity(batch, mode)
                    device_batch = self._move_to_device(batch, self.device)
                    if training:
                        self.optimizer.zero_grad(set_to_none=True)
                    with self._autocast():
                        output = self.model(device_batch)
                        targets = self._encode_targets(device_batch, output)
                        loss = self.criterion(output.logits, targets)
                        if training and self.ewc is not None:
                            loss = loss + self.ewc.penalty(self.model)
                        if training and self.lwf_teacher is not None and self.lwf_weight > 0.0:
                            from evox.learning.continual import lwf_distillation_loss

                            with torch.no_grad():
                                teacher_output = self.lwf_teacher(device_batch)
                            loss = loss + self.lwf_weight * lwf_distillation_loss(
                                output.logits,
                                teacher_output.logits,
                                temperature=self.lwf_temperature,
                            )
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite {mode} loss encountered.")
                    if training:
                        if self.amp_enabled:
                            self.scaler.scale(loss).backward()
                            self.scaler.unscale_(self.optimizer)
                        else:
                            loss.backward()
                        if self.config.gradient_clip_norm is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(),
                                self.config.gradient_clip_norm,
                                error_if_nonfinite=not self.amp_enabled,
                            )
                        if self.amp_enabled:
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            self.optimizer.step()

                    batch_count = targets.numel()
                    total_loss += float(loss.detach().float().item()) * batch_count
                    count += batch_count
                    y_true.extend(targets.detach().cpu().tolist())
                    y_pred.extend(output.logits.detach().argmax(dim=1).cpu().tolist())
        finally:
            self.model.train(previous_mode)
        if count == 0:
            raise ValueError(f"{mode} loader produced no labelled examples.")
        metrics = compute_classification_metrics(
            y_true, y_pred, average=self.config.metric_average
        )
        return {"loss": total_loss / count, **metrics}

    def train_epoch(self, loader) -> dict[str, float]:
        """Run one optimizer-updating training pass."""
        return self._run_epoch(loader, training=True, mode="train")

    def validate(self, loader) -> dict[str, float]:
        """Run validation without gradients or optimizer updates."""
        return self._run_epoch(loader, training=False, mode="validation")

    def evaluate(self, loader, *, split_name: str = "test") -> dict[str, float]:
        """Evaluate a held-out test partition without model selection or updates."""
        if split_name != "test":
            raise ValueError("evaluate is reserved for the held-out 'test' split.")
        return self._run_epoch(loader, training=False, mode="test")

    def predict(
        self, loader, *, split_name: str = "test"
    ) -> tuple[list[dict[str, int | str]], float, float]:
        """Return label-only prediction records and elapsed inference/data time.

        The result intentionally contains IDs and integer class IDs only; raw
        media and text are never copied into benchmark error reports.
        """
        if split_name not in ("validation", "test"):
            raise ValueError("predict is available only for validation or test splits.")
        previous_mode = self.model.training
        self.model.eval()
        predictions: list[dict[str, int | str]] = []
        total_loss = 0.0
        total_count = 0
        try:
            with torch.inference_mode():
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                started = time.perf_counter()
                for batch in loader:
                    if not isinstance(batch, Mapping):
                        raise ValueError("Evaluation loaders must yield Phase 06 batch mappings.")
                    self._check_batch_identity(batch, split_name)
                    sample_ids = batch.get("sample_ids")
                    if not isinstance(sample_ids, (list, tuple)) or any(
                        not isinstance(sample_id, str) for sample_id in sample_ids
                    ):
                        raise ValueError("Evaluation requires string sample_ids for error analysis.")
                    device_batch = self._move_to_device(batch, self.device)
                    with self._autocast():
                        output = self.model(device_batch)
                        targets = self._encode_targets(device_batch, output)
                    batch_losses = nn.functional.cross_entropy(
                        output.logits.float(), targets, reduction="none"
                    )
                    predicted = output.logits.argmax(dim=1).detach().cpu().tolist()
                    actual = targets.detach().cpu().tolist()
                    selected_ids = output.target_indices.detach().cpu().tolist()
                    total_loss += float(batch_losses.sum().item())
                    total_count += int(targets.numel())
                    predictions.extend(
                        {
                            "sample_id": sample_ids[index],
                            "true_label": int(label),
                            "predicted_label": int(prediction),
                        }
                        for index, label, prediction in zip(selected_ids, actual, predicted, strict=True)
                    )
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                duration = time.perf_counter() - started
        finally:
            self.model.train(previous_mode)
        if not predictions:
            raise ValueError(f"{split_name} loader produced no labelled examples.")
        return predictions, duration, total_loss / total_count

    def _monitor_value(self, metrics: Mapping[str, float]) -> float:
        key = "loss" if self.config.monitor_metric == "validation_loss" else self.config.monitor_metric
        return metrics[key]

    def _scheduler_value(self, metrics: Mapping[str, float]) -> float:
        return metrics[self.config.scheduler_monitor]

    def _is_improved(self, value: float) -> bool:
        if self.best_validation_metric is None:
            return True
        delta = self.config.early_stopping_min_delta
        if self.config.monitor_metric == "validation_loss":
            return value < self.best_validation_metric - delta
        return value > self.best_validation_metric + delta

    def _rng_state(self) -> dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    @staticmethod
    def _restore_rng_state(state: Mapping[str, Any]) -> None:
        required = ("python", "numpy", "torch_cpu", "torch_cuda")
        if any(name not in state for name in required):
            raise CheckpointError("Checkpoint random-number-generator state is incomplete.")
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_cpu"].cpu())
        if torch.cuda.is_available() and state["torch_cuda"]:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])

    def _compatibility_signature(self) -> dict[str, Any]:
        return {
            "dataset_name": self.config.dataset_name,
            "task_name": self.config.task_name,
            "target_source": self.config.target_source,
            "num_classes": self.config.num_classes,
            "class_to_index": self.config.class_to_index,
            "epochs": self.config.epochs,
            "batch_size": self.config.batch_size,
            "num_workers": self.config.num_workers,
            "drop_last": self.config.drop_last,
            "seed": self.config.seed,
            "mixed_precision": self.config.mixed_precision,
            "device": self.config.device,
            "model": asdict(self.config.model),
            "optimizer": self.config.optimizer,
            "learning_rate": self.config.learning_rate,
            "weight_decay": self.config.weight_decay,
            "optimizer_momentum": self.config.optimizer_momentum,
            "scheduler": self.config.scheduler,
            "scheduler_step_size": self.config.scheduler_step_size,
            "scheduler_gamma": self.config.scheduler_gamma,
            "scheduler_min_lr": self.config.scheduler_min_lr,
            "scheduler_patience": self.config.scheduler_patience,
            "scheduler_monitor": self.config.scheduler_monitor,
            "loss": self.config.loss,
            "aligned_multimodal": self.config.aligned_multimodal,
        }

    def resume(self, reference: str | Path = "latest") -> int:
        """Restore model, optimizer, scheduler, scaler, history, and RNG state."""
        state = self.checkpoints.load(reference)
        if state.get("kind") != "training":
            raise CheckpointError("Resume requires a full training checkpoint, not model-only weights.")
        if state.get("compatibility") != self._compatibility_signature():
            raise CheckpointError("Checkpoint architecture/task/optimizer configuration is incompatible.")
        try:
            self.model.load_state_dict(state["model_state_dict"], strict=True)
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
            saved_scheduler = state.get("scheduler_state_dict")
            if (self.scheduler is None) != (saved_scheduler is None):
                raise CheckpointError("Checkpoint scheduler configuration is incompatible.")
            if self.scheduler is not None:
                self.scheduler.load_state_dict(saved_scheduler)
            saved_scaler = state.get("scaler_state_dict")
            if saved_scaler and self.amp_enabled:
                self.scaler.load_state_dict(saved_scaler)
            self.history = TrainingHistory.from_dict(state["history"])
            self.best_validation_metric = state.get("best_validation_metric")
            self.epochs_without_improvement = int(state.get("epochs_without_improvement", 0))
            self.start_epoch = int(state["epoch"]) + 1
            self._pending_loader_rng_states = state.get("loader_rng_states", {})
            self._training_sample_ids = set(state.get("training_sample_ids", []))
            self._validation_sample_ids = set(state.get("validation_sample_ids", []))
            self._restore_rng_state(state["rng_state"])
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(f"Cannot resume from checkpoint: {exc}") from exc
        return self.start_epoch

    def _checkpoint_state(self, epoch: int) -> dict[str, Any]:
        return {
            "kind": "training",
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict() if self.amp_enabled else None,
            "best_validation_metric": self.best_validation_metric,
            "epochs_without_improvement": self.epochs_without_improvement,
            "training_config": self.config.to_dict(),
            "compatibility": self._compatibility_signature(),
            "history": self.history.to_dict(),
            "rng_state": self._rng_state(),
            "loader_rng_states": {
                name: loader.generator.get_state()
                for name, loader in self._active_loaders.items()
                if getattr(loader, "generator", None) is not None
            },
            "training_sample_ids": sorted(self._training_sample_ids),
            "validation_sample_ids": sorted(self._validation_sample_ids),
        }

    def _write_history(self) -> None:
        directory = Path(self.config.checkpoint_dir)
        target = directory / "history.json"
        fd, name = tempfile.mkstemp(prefix=".history_", suffix=".json", dir=directory)
        os.close(fd)
        temp_path = Path(name)
        try:
            temp_path.write_text(json.dumps(self.history.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
            os.replace(temp_path, target)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    def fit(self, train_loader, validation_loader=None, *, max_epochs: int | None = None) -> TrainingHistory:
        """Train to the configured epoch limit, optionally stopping after this call's cap."""
        if validation_loader is None and (
            self.config.scheduler == "plateau" or self.config.early_stopping_patience is not None
        ):
            raise ValueError("Plateau scheduling and early stopping require a validation loader.")
        if max_epochs is not None and (
            isinstance(max_epochs, bool) or not isinstance(max_epochs, int) or max_epochs <= 0
        ):
            raise ValueError("max_epochs must be a positive integer or null.")
        end_epoch = self.config.epochs
        if max_epochs is not None:
            end_epoch = min(end_epoch, self.start_epoch + max_epochs - 1)
        self._active_loaders = {"train": train_loader}
        if validation_loader is not None:
            self._active_loaders["validation"] = validation_loader
        for name, state in self._pending_loader_rng_states.items():
            loader = self._active_loaders.get(name)
            generator = getattr(loader, "generator", None) if loader is not None else None
            if generator is not None:
                generator.set_state(state)
        self._pending_loader_rng_states = {}
        for epoch in range(self.start_epoch, end_epoch + 1):
            epoch_started = time.perf_counter()
            learning_rate = float(self.optimizer.param_groups[0]["lr"])
            train_metrics = self.train_epoch(train_loader)
            validation_metrics = self.validate(validation_loader) if validation_loader is not None else None

            is_best = False
            if validation_metrics is not None:
                monitored = self._monitor_value(validation_metrics)
                is_best = self._is_improved(monitored)
                if is_best:
                    self.best_validation_metric = monitored
                    self.epochs_without_improvement = 0
                else:
                    self.epochs_without_improvement += 1

            if self.scheduler is not None:
                if self.config.scheduler == "plateau":
                    assert validation_metrics is not None
                    self.scheduler.step(self._scheduler_value(validation_metrics))
                else:
                    self.scheduler.step()

            record = EpochRecord(
                epoch=epoch,
                train=train_metrics,
                validation=validation_metrics,
                learning_rate=learning_rate,
                duration_seconds=time.perf_counter() - epoch_started,
            )
            self.history.append(record)
            state = self._checkpoint_state(epoch)
            self.checkpoints.save_training_state(state, is_best=is_best)
            self._write_history()
            self.logger.info(
                "epoch=%d train_loss=%.6f train_f1=%.4f val_loss=%s val_f1=%s lr=%.6g duration=%.2fs",
                epoch,
                train_metrics["loss"],
                train_metrics["f1"],
                f"{validation_metrics['loss']:.6f}" if validation_metrics else "n/a",
                f"{validation_metrics['f1']:.4f}" if validation_metrics else "n/a",
                learning_rate,
                record.duration_seconds,
            )
            self.start_epoch = epoch + 1
            if (
                self.config.early_stopping_patience is not None
                and self.epochs_without_improvement >= self.config.early_stopping_patience
            ):
                self.logger.info("early stopping after epoch %d", epoch)
                break
        return self.history
