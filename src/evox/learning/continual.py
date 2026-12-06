"""CPU-friendly continual-learning primitives for sequential EVOX tasks.

These utilities are deliberately model-agnostic: existing EVOX task models and
modality batches can be passed through the caller's normal forward function.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from evox.data.schemas import MultimodalSample


class ReplayBuffer:
    """Bounded deterministic reservoir of *training* samples only."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        if isinstance(capacity, bool) or capacity < 0:
            raise ValueError("capacity must be a non-negative integer")
        self.capacity = int(capacity)
        self._rng = random.Random(seed)
        self._items: list[tuple[MultimodalSample, Any]] = []
        self._seen = 0

    def add(self, sample: MultimodalSample, target: Any, *, split: str = "train") -> None:
        if split != "train":
            raise ValueError("Replay may only store training samples.")
        if not isinstance(sample, MultimodalSample):
            raise TypeError("sample must be MultimodalSample")
        if self.capacity == 0:
            self._seen += 1
            return
        self._seen += 1
        item = (sample, target)
        if len(self._items) < self.capacity:
            self._items.append(item)
        else:
            index = self._rng.randrange(self._seen)
            if index < self.capacity:
                self._items[index] = item

    def sample(self, count: int) -> list[tuple[MultimodalSample, Any]]:
        if count < 0:
            raise ValueError("count must be non-negative")
        return self._rng.sample(self._items, min(count, len(self._items)))

    def state_dict(self) -> dict[str, Any]:
        return {"capacity": self.capacity, "seen": self._seen, "items": self._items, "rng": self._rng.getstate()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError("Replay buffer capacity does not match checkpoint.")
        items = list(state["items"])
        if len(items) > self.capacity:
            raise ValueError("Replay checkpoint exceeds configured capacity.")
        self._items, self._seen = items, int(state["seen"])
        self._rng.setstate(state["rng"])

    def __len__(self) -> int:
        return len(self._items)


class EWC:
    """Diagonal empirical-Fisher EWC penalty with serializable task state."""

    def __init__(self, model: nn.Module, strength: float = 1.0) -> None:
        if strength < 0:
            raise ValueError("strength must be non-negative")
        self.strength = float(strength)
        self.reference = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def estimate(self, model: nn.Module, batches: Iterable[Any], loss_fn: Callable[[nn.Module, Any], torch.Tensor], max_batches: int | None = None) -> None:
        params = dict(model.named_parameters())
        totals = {n: torch.zeros_like(p, device="cpu") for n, p in params.items() if p.requires_grad}
        count = 0
        model.eval()
        for batch in batches:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                loss = loss_fn(model, batch)
                if loss.ndim:
                    loss = loss.mean()
                grads = torch.autograd.grad(loss, [params[n] for n in totals], allow_unused=True)
            for (name, _), grad in zip(totals.items(), grads):
                if grad is not None:
                    totals[name].add_(grad.detach().float().cpu().square())
            count += 1
            if max_batches is not None and count >= max_batches:
                break
        if count == 0:
            raise ValueError("Cannot estimate Fisher from zero batches.")
        for name, total in totals.items():
            self.fisher[name] = (total / count).to(device=params[name].device, dtype=params[name].dtype)
            self.reference[name] = params[name].detach().clone()

    def penalty(self, model: nn.Module) -> torch.Tensor:
        params = dict(model.named_parameters())
        terms = [self.fisher[n].to(p) * (p - self.reference[n].to(p)).square() for n, p in params.items() if n in self.fisher]
        if not terms:
            return next(model.parameters()).new_zeros(())
        return self.strength * 0.5 * torch.stack([term.sum() for term in terms]).sum()

    def state_dict(self) -> dict[str, Any]:
        return {"strength": self.strength, "reference": self.reference, "fisher": self.fisher}

    def load_state_dict(self, state: Mapping[str, Any], model: nn.Module) -> None:
        params = dict(model.named_parameters())
        if set(state["reference"]) != set(params) or set(state["fisher"]) != set(params):
            raise ValueError("EWC checkpoint parameter names do not match model.")
        self.strength = float(state["strength"])
        self.reference = {n: state["reference"][n].to(params[n]).clone() for n in params}
        self.fisher = {n: state["fisher"][n].to(params[n]).clone() for n in params}


def lwf_distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """KL distillation preserving prior logits; no old examples are required."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("teacher and student logits must have identical shape")
    t = float(temperature)
    return F.kl_div(F.log_softmax(student_logits / t, dim=-1), F.softmax(teacher_logits.detach() / t, dim=-1), reduction="batchmean") * t * t


@dataclass
class RetentionMetrics:
    """Task accuracy matrix: rows are learning stages, columns are tasks."""
    accuracies: list[list[float]]
    baseline_accuracies: list[float] | None = None

    def summary(self) -> dict[str, Any]:
        if not self.accuracies:
            raise ValueError("accuracy history is empty")
        n = len(self.accuracies[-1])
        if any(len(row) > n for row in self.accuracies):
            raise ValueError("accuracy history cannot contain more tasks than its final row")
        final = self.accuracies[-1]
        avg = sum(final) / n if n else 0.0
        forgetting = []
        for task in range(n):
            prior = [row[task] for row in self.accuracies[:-1] if task < len(row)]
            forgetting.append(max(prior) - final[task] if prior else 0.0)
        bwt = sum(final[i] - self.accuracies[i][i] for i in range(min(n, len(self.accuracies)))) / max(1, min(n, len(self.accuracies)))
        fwt = None
        if self.baseline_accuracies is not None:
            if len(self.baseline_accuracies) < n:
                raise ValueError("baseline accuracy required for each task")
            vals = [self.accuracies[i][i] - self.baseline_accuracies[i] for i in range(min(n, len(self.accuracies)))]
            fwt = sum(vals) / max(1, len(vals))
        return {"task_accuracies": final, "average_accuracy": avg, "forgetting": forgetting, "average_forgetting": sum(forgetting) / max(1, n), "backward_transfer": bwt, "forward_transfer": fwt}


class ContinualLearningEngine:
    """Thin task sequence coordinator; caller supplies existing train/evaluate hooks."""

    def __init__(self, strategy: str = "finetune", replay: ReplayBuffer | None = None, ewc: EWC | None = None, lwf_weight: float = 1.0):
        if strategy not in {"finetune", "replay", "ewc", "lwf", "replay_ewc"}:
            raise ValueError(f"Unknown continual strategy: {strategy}")
        if lwf_weight < 0:
            raise ValueError("lwf_weight must be non-negative")
        self.strategy, self.replay, self.ewc, self.lwf_weight = strategy, replay, ewc, float(lwf_weight)
        self.completed_tasks: list[str] = []

    def run_task(self, task_id: str, train: Callable[[str, ReplayBuffer | None, EWC | None], Any]) -> Any:
        if not task_id or task_id in self.completed_tasks:
            raise ValueError("task_id must be non-empty and not previously completed")
        result = train(task_id, self.replay if self.strategy in {"replay", "replay_ewc"} else None,
                       self.ewc if self.strategy in {"ewc", "replay_ewc"} else None)
        self.completed_tasks.append(task_id)
        return result


@dataclass(frozen=True)
class ContinualLearningConfig:
    """Validated YAML configuration for EVOX-AI continual learning."""

    enabled: bool = True
    seed: int = 2026
    strategy: str = "replay_ewc"
    checkpoint_dir: str = "experiments/phase15/checkpoints"
    replay_capacity: int = 500
    replay_batch_ratio: float = 0.5
    ewc_strength: float = 1000.0
    ewc_fisher_max_batches: int = 100
    lwf_temperature: float = 2.0
    lwf_weight: float = 1.0
    epochs_per_task: int = 5
    batch_size: int = 32
    learning_rate: float = 0.002
    eval_average: str = "macro"
    task_sequence: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_yaml(cls, path: str = "configs/continual_learning.yaml") -> "ContinualLearningConfig":
        from pathlib import Path

        import yaml

        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Continual learning config not found: '{cfg_path}'.")
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        strategy = str(raw.get("strategy", "replay_ewc"))
        if strategy not in {"finetune", "replay", "ewc", "lwf", "replay_ewc"}:
            raise ValueError(f"Invalid continual learning strategy: {strategy!r}.")
        replay = raw.get("replay", {})
        ewc = raw.get("ewc", {})
        lwf = raw.get("lwf", {})
        training = raw.get("training", {})
        evaluation = raw.get("evaluation", {})
        return cls(
            enabled=bool(raw.get("enabled", True)),
            seed=int(raw.get("seed", 2026)),
            strategy=strategy,
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase15/checkpoints")),
            replay_capacity=int(replay.get("capacity", 500)),
            replay_batch_ratio=float(replay.get("batch_ratio", 0.5)),
            ewc_strength=float(ewc.get("strength", 1000.0)),
            ewc_fisher_max_batches=int(ewc.get("fisher_max_batches", 100)),
            lwf_temperature=float(lwf.get("temperature", 2.0)),
            lwf_weight=float(lwf.get("weight", 1.0)),
            epochs_per_task=int(training.get("epochs_per_task", 5)),
            batch_size=int(training.get("batch_size", 32)),
            learning_rate=float(training.get("learning_rate", 0.002)),
            eval_average=str(evaluation.get("average", "macro")),
            task_sequence=tuple(raw.get("task_sequence", [])),
        )
