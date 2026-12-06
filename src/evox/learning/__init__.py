"""Continual and self-adaptive learning components."""

from evox.learning.continual import (
    ContinualLearningEngine, EWC, ReplayBuffer, RetentionMetrics, lwf_distillation_loss,
)

__all__ = ["ContinualLearningEngine", "EWC", "ReplayBuffer", "RetentionMetrics", "lwf_distillation_loss"]
