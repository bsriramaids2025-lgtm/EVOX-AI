"""General-purpose classification evaluation metrics for EVOX-AI."""

from collections.abc import Sequence
from typing import Any

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

VALID_AVERAGES = ("macro", "micro", "weighted")


class MetricError(ValueError):
    """Raised when metric inputs or averaging options are invalid."""


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    average: str = "macro",
) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 score.

    Args:
        y_true: Ground-truth target labels.
        y_pred: Predicted target labels.
        average: Averaging strategy for multiclass precision/recall/F1.
            One of ``"macro"`` (default), ``"micro"``, or ``"weighted"``.

    Returns:
        Dictionary with keys ``"accuracy"``, ``"precision"``, ``"recall"``, ``"f1"``.

    Raises:
        MetricError: If inputs are empty, have mismatched lengths, or ``average``
            is invalid.
    """
    if average not in VALID_AVERAGES:
        raise MetricError(f"Invalid average {average!r}. Expected one of {VALID_AVERAGES}.")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise MetricError("Cannot compute metrics on empty inputs.")

    if len(y_true) != len(y_pred):
        raise MetricError(
            f"Input length mismatch: y_true has {len(y_true)} items, y_pred has {len(y_pred)}."
        )

    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=average,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def aggregate_seed_metrics(seed_results: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Compute mean and population/sample std across multiple seed metric dicts."""
    import statistics

    if not seed_results:
        raise MetricError("Cannot aggregate empty seed_results.")
    keys = list(seed_results[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in seed_results]
        summary[k] = {
            "mean": statistics.mean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        }
    return summary
