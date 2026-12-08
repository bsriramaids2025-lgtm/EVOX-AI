"""Phase 34 tests for ClassBalancedReplayBuffer, OnlineEWC, and RetentionMetrics."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from evox.learning.continual import RetentionMetrics
from evox.learning.continual_advanced import ClassBalancedReplayBuffer, OnlineEWC


def test_class_balanced_replay_buffer() -> None:
    buf = ClassBalancedReplayBuffer(capacity=10, seed=0)
    for i in range(20):
        buf.add(torch.zeros(3, 4, 4), label=i % 2, split="train")
    assert len(buf) <= 10
    counts = buf.class_counts()
    assert counts[0] == 5 and counts[1] == 5

    sampled = buf.sample(4)
    assert len(sampled) == 4

    with pytest.raises(ValueError):
        buf.add(torch.zeros(3, 4, 4), label=0, split="test")


@pytest.mark.parametrize("capacity,labels", [(0, 8), (1, 8), (3, 8), (5, 3)])
def test_class_balanced_replay_never_exceeds_global_capacity(capacity: int, labels: int) -> None:
    buf = ClassBalancedReplayBuffer(capacity=capacity, seed=7)
    for label in range(labels):
        for sample in range(4):
            buf.add((label, sample), label)
            assert len(buf) <= capacity
    assert len(buf) <= capacity
    assert len(buf.class_counts()) <= capacity


def test_online_ewc_penalty_and_ema_update() -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    ewc = OnlineEWC(model, strength=10.0, gamma=0.5)
    batches = [(torch.randn(8, 4), torch.randint(0, 2, (8,)))]
    ewc.estimate(model, batches, lambda m, b: F.cross_entropy(m(b[0]), b[1]))
    assert ewc.penalty(model).item() == pytest.approx(0.0, abs=1e-6)

    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1)
    assert ewc.penalty(model).item() > 0.0

    # Second task EMA update
    ewc.estimate(model, batches, lambda m, b: F.cross_entropy(m(b[0]), b[1]))
    assert ewc._initialized is True


def test_retention_metrics_matrix() -> None:
    mat = [
        [0.9],
        [0.7, 0.85],
        [0.6, 0.75, 0.8],
    ]
    summary = RetentionMetrics(mat).summary()
    assert summary["average_accuracy"] == pytest.approx((0.6 + 0.75 + 0.8) / 3.0)
    assert summary["average_forgetting"] > 0.0
    assert summary["backward_transfer"] < 0.0
