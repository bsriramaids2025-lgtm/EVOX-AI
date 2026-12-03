"""Evaluation foundation for EVOX-AI."""

from evox.evaluation.metrics import MetricError, compute_classification_metrics
from evox.evaluation.protocol import (
    BaseEvaluationProtocol,
    ClassificationEvaluationProtocol,
    EvaluationMetadata,
    EvaluationResult,
    ProtocolError,
)

__all__ = [
    "BaseEvaluationProtocol",
    "ClassificationEvaluationProtocol",
    "EvaluationMetadata",
    "EvaluationResult",
    "MetricError",
    "ProtocolError",
    "compute_classification_metrics",
]
