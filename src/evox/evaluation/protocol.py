"""Evaluation protocol interface and reproducibility metadata for EVOX-AI."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from evox.evaluation.metrics import compute_classification_metrics


class ProtocolError(ValueError):
    """Raised when evaluation protocol metadata is invalid."""


@dataclass(frozen=True)
class EvaluationMetadata:
    """Reproducibility metadata attached to every evaluation run."""

    dataset_name: str
    split_name: str
    seed: int
    average: str = "macro"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise ProtocolError("'dataset_name' must be a non-empty string.")
        if not isinstance(self.split_name, str) or not self.split_name.strip():
            raise ProtocolError("'split_name' must be a non-empty string.")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ProtocolError("'seed' must be a non-negative integer.")


@dataclass(frozen=True)
class EvaluationResult:
    """Structured output of an evaluation protocol run."""

    metrics: dict[str, float]
    metadata: EvaluationMetadata
    num_samples: int


class BaseEvaluationProtocol(ABC):
    """Abstract evaluation protocol interface for modality and multimodal experiments."""

    @abstractmethod
    def evaluate(
        self,
        y_true: Sequence[Any],
        y_pred: Sequence[Any],
        metadata: EvaluationMetadata,
    ) -> EvaluationResult:
        """Evaluate predictions against ground truth with reproducibility metadata."""


class ClassificationEvaluationProtocol(BaseEvaluationProtocol):
    """Standard classification evaluation protocol."""

    def evaluate(
        self,
        y_true: Sequence[Any],
        y_pred: Sequence[Any],
        metadata: EvaluationMetadata,
    ) -> EvaluationResult:
        metrics = compute_classification_metrics(
            y_true,
            y_pred,
            average=metadata.average,
        )
        return EvaluationResult(
            metrics=metrics,
            metadata=metadata,
            num_samples=len(y_true),
        )
