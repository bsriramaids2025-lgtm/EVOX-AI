"""Compact classification reports and like-for-like experiment comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from evox.evaluation.metrics import compute_classification_metrics


def analyze_predictions(
    predictions: list[dict[str, int | str]],
    class_names: list[str],
    *,
    average: str = "macro",
) -> dict[str, Any]:
    """Create aggregate/per-class scores, confusion matrix, and ID-only errors."""
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("class_names must be a non-empty list of unique names.")
    if not predictions:
        raise ValueError("Cannot analyze an empty prediction list.")
    sample_ids: set[str] = set()
    y_true: list[int] = []
    y_pred: list[int] = []
    errors: list[dict[str, int | str]] = []
    for row in predictions:
        sample_id = row.get("sample_id")
        truth = row.get("true_label")
        predicted = row.get("predicted_label")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in sample_ids:
            raise ValueError("Predictions require unique non-empty sample IDs.")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (truth, predicted)):
            raise ValueError("Prediction labels must be integer class IDs.")
        if not 0 <= truth < len(class_names) or not 0 <= predicted < len(class_names):
            raise ValueError("Prediction class ID is outside the configured class range.")
        sample_ids.add(sample_id)
        y_true.append(truth)
        y_pred.append(predicted)
        if truth != predicted:
            errors.append(
                {
                    "sample_id": sample_id,
                    "true_label": truth,
                    "true_class": class_names[truth],
                    "predicted_label": predicted,
                    "predicted_class": class_names[predicted],
                }
            )
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    counts = np.bincount(y_true, minlength=len(labels))
    present = counts[counts > 0]
    return {
        "metrics": compute_classification_metrics(y_true, y_pred, average=average),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": [
            {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(f1[class_id]),
                "support": int(support[class_id]),
            }
            for class_id in labels
        ],
        "class_imbalance": {
            "counts": {class_names[i]: int(counts[i]) for i in labels},
            "majority_to_minority_ratio": float(present.max() / present.min()),
            "classes_absent_from_evaluation": [class_names[i] for i in labels if counts[i] == 0],
        },
        "misclassified_count": len(errors),
        "misclassified_sample_ids": [row["sample_id"] for row in errors],
        "errors": errors,
    }


def training_diagnostics(history: dict[str, Any]) -> dict[str, Any]:
    """Summarize train/validation curves without treating test metrics as tuning data."""
    records = history.get("records")
    if not isinstance(records, list):
        raise ValueError("Training history must contain a records list.")
    curves = []
    for record in records:
        train = record["train"]
        validation = record.get("validation")
        curves.append(
            {
                "epoch": record["epoch"],
                "train_loss": train["loss"],
                "validation_loss": validation.get("loss") if validation else None,
                "train_accuracy": train.get("accuracy"),
                "validation_accuracy": validation.get("accuracy") if validation else None,
                "train_f1": train.get("f1"),
                "validation_f1": validation.get("f1") if validation else None,
            }
        )
    with_validation = [row for row in curves if row["validation_loss"] is not None]
    return {
        "curves": curves,
        "epoch_count": len(curves),
        "final_train_validation_loss_gap": (
            with_validation[-1]["train_loss"] - with_validation[-1]["validation_loss"]
            if with_validation
            else None
        ),
        "validation_loss_increased_from_best": bool(
            len(with_validation) > 1
            and with_validation[-1]["validation_loss"]
            > min(row["validation_loss"] for row in with_validation)
        ),
    }


def compare_experiments(paths: list[str | Path]) -> dict[str, Any]:
    """Compare runs only when task labels and held-out sample IDs match exactly."""
    if len(paths) < 2:
        raise ValueError("At least two experiment records are required for comparison.")
    records = []
    for path in paths:
        try:
            record = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read experiment record '{path}': {exc}") from exc
        if record.get("status") != "completed":
            raise ValueError(f"Experiment '{path}' did not complete successfully.")
        records.append(record)
    reference = records[0]
    comparison_keys = (
        reference.get("dataset_name"),
        reference.get("dataset_revision"),
        reference.get("split_protocol"),
        reference.get("task_name"),
        reference.get("label_mapping"),
        reference.get("splits", {}).get("test", {}).get("sample_ids_sha256"),
    )
    if any(value is None for value in comparison_keys) or not comparison_keys[-1]:
        raise ValueError("Experiment records lack dataset revision or held-out sample provenance.")
    for record in records[1:]:
        candidate = (
            record.get("dataset_name"),
            record.get("dataset_revision"),
            record.get("split_protocol"),
            record.get("task_name"),
            record.get("label_mapping"),
            record.get("splits", {}).get("test", {}).get("sample_ids_sha256"),
        )
        if candidate != comparison_keys:
            raise ValueError(
                "Experiments are not directly comparable: dataset revision, split protocol, task label mapping, "
                "and exact test IDs must match."
            )
    rows = [
        {
            "experiment_id": record["experiment_id"],
            "scale": record["scale"],
            "seed": record["seed"],
            "test_metrics": record["test_evaluation"]["metrics"],
            "training_duration_seconds": record["timing"]["training_seconds"],
            "inference_duration_seconds": record["timing"]["test_inference_seconds"],
        }
        for record in records
    ]
    rows.sort(key=lambda row: (-row["test_metrics"]["f1"], row["experiment_id"]))
    return {"comparison_basis": "identical dataset/task/label map/test sample IDs", "results": rows}


def compare_independent_experiments(paths: list[str | Path]) -> dict[str, Any]:
    """Create a descriptive table for separate datasets without ranking modalities."""
    if len(paths) < 2:
        raise ValueError("At least two experiment records are required for comparison.")
    rows = []
    seen_datasets: set[str] = set()
    for path in paths:
        try:
            record = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read experiment record '{path}': {exc}") from exc
        if record.get("status") != "completed" or not isinstance(record.get("test_evaluation"), dict):
            raise ValueError(f"Experiment '{path}' is incomplete or lacks final test evaluation.")
        dataset = record.get("dataset_name")
        if not isinstance(dataset, str) or dataset in seen_datasets:
            raise ValueError("Independent comparison requires one completed experiment per distinct dataset.")
        seen_datasets.add(dataset)
        metrics = record["test_evaluation"].get("metrics")
        timing = record.get("timing")
        splits = record.get("splits")
        checkpoints = record.get("checkpoint_references")
        if not all(isinstance(value, dict) for value in (metrics, timing, splits, checkpoints)):
            raise ValueError(f"Experiment '{path}' is missing metrics, timing, split, or checkpoint metadata.")
        rows.append({
            "dataset": dataset,
            "modality": record.get("modality"),
            "dataset_revision": record.get("dataset_revision"),
            "split_protocol": record.get("split_protocol"),
            "scale": record.get("scale"),
            "seed": record.get("seed"),
            "split_counts": {name: value.get("count") for name, value in splits.items() if isinstance(value, dict)},
            "metrics": {key: metrics.get(key) for key in ("accuracy", "precision", "recall", "f1")},
            "training_seconds": timing.get("training_seconds"),
            "test_inference_seconds": timing.get("test_inference_seconds"),
            "parameter_count": record.get("model_parameter_count"),
            "checkpoint_size_bytes": checkpoints.get("best_size_bytes"),
            "hardware": record.get("hardware"),
        })
    return {
        "comparison_basis": "descriptive summary of independently trained single-dataset tasks",
        "interpretation": (
            "Accuracy and F1 across different datasets, label spaces, test partitions, and tasks are not a direct "
            "measure of inherent modality quality. These experiments do not demonstrate cross-modal learning or alignment."
        ),
        "results": rows,
    }


def write_json(path: str | Path, value: Any) -> Path:
    """Atomically write a structured JSON report."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f".{destination.name}.tmp")
    try:
        temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        temp.replace(destination)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return destination
