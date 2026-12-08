"""Advanced continual learning: Class-Balanced Replay and Online EWC."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Callable, Iterable, Mapping

import torch
from torch import nn

from evox.learning.continual import EWC


class ClassBalancedReplayBuffer:
    """Class-balanced reservoir replay buffer for sequential continual learning."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        if isinstance(capacity, bool) or capacity < 0:
            raise ValueError("capacity must be a non-negative integer.")
        self.capacity = int(capacity)
        self._rng = random.Random(seed)
        self._by_class: dict[int, list[tuple[Any, int]]] = defaultdict(list)
        self._seen_by_class: dict[int, int] = defaultdict(int)

    def add(self, sample: Any, label: int, *, split: str = "train") -> None:
        if split != "train":
            raise ValueError("Replay may only store training samples.")
        if self.capacity == 0:
            return
        lbl = int(label)
        self._seen_by_class[lbl] += 1
        bucket = self._by_class[lbl]
        num_classes = max(1, len(self._by_class))
        per_class_cap = max(1, self.capacity // num_classes)

        if len(bucket) < per_class_cap:
            bucket.append((sample, lbl))
        else:
            idx = self._rng.randrange(self._seen_by_class[lbl])
            if idx < per_class_cap:
                bucket[idx] = (sample, lbl)

        self._rebalance()

    def _rebalance(self) -> None:
        if self.capacity == 0:
            self._by_class.clear()
            return
        labels = sorted(label for label, bucket in self._by_class.items() if bucket)
        if not labels:
            return
        # Capacity is a global invariant. When there are more classes than
        # slots, only the first `capacity` labels can be represented; when
        # capacity is larger, distribute the remainder deterministically.
        if len(labels) > self.capacity:
            labels = labels[: self.capacity]
            self._by_class = defaultdict(list, {label: self._by_class[label] for label in labels})
            self._seen_by_class = defaultdict(int, {label: self._seen_by_class[label] for label in labels})
        base, remainder = divmod(self.capacity, len(labels))
        for position, label in enumerate(labels):
            quota = base + (1 if position < remainder else 0)
            self._by_class[label] = self._by_class[label][:quota]

    def sample(self, count: int) -> list[tuple[Any, int]]:
        if count < 0:
            raise ValueError("count must be non-negative.")
        all_items = [item for bucket in self._by_class.values() for item in bucket]
        if not all_items:
            return []
        return self._rng.sample(all_items, min(count, len(all_items)))

    def class_counts(self) -> dict[int, int]:
        return {k: len(v) for k, v in sorted(self._by_class.items())}

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_class.values())


class OnlineEWC(EWC):
    """Online EWC with exponential moving average Fisher accumulation across tasks."""

    def __init__(self, model: nn.Module, strength: float = 1.0, gamma: float = 0.9) -> None:
        super().__init__(model=model, strength=strength)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        self.gamma = float(gamma)
        self._initialized = False

    @torch.no_grad()
    def estimate(
        self,
        model: nn.Module,
        batches: Iterable[Any],
        loss_fn: Callable[[nn.Module, Any], torch.Tensor],
        max_batches: int | None = None,
    ) -> None:
        prev_fisher = {n: f.clone() for n, f in self.fisher.items()}
        super().estimate(model=model, batches=batches, loss_fn=loss_fn, max_batches=max_batches)
        if self._initialized:
            for name in self.fisher:
                self.fisher[name] = self.gamma * prev_fisher[name] + self.fisher[name]
        self._initialized = True
