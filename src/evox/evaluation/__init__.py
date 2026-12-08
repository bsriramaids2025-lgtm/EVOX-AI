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
from evox.evaluation.phase37 import (
    calibrated_confidence_threshold,
    load_fashion_mnist_test,
    reconstruct_phase26_train_validation_indices,
    split_cifar10_calibration_test_indices,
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
    "calibrated_confidence_threshold",
    "compute_classification_metrics",
    "expected_calibration_error",
    "load_fashion_mnist_test",
    "ood_auroc",
    "reconstruct_phase26_train_validation_indices",
    "split_cifar10_calibration_test_indices",
]
