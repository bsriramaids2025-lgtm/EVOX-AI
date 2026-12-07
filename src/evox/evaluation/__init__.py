"""Evaluation foundation for EVOX-AI."""

from evox.evaluation.calibration import (
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
    ood_auroc,
)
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
    "TemperatureScaler",
    "brier_score",
    "compute_classification_metrics",
    "expected_calibration_error",
    "ood_auroc",
]
