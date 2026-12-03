import pytest

from evox.evaluation import (
    ClassificationEvaluationProtocol,
    EvaluationMetadata,
    MetricError,
    ProtocolError,
    compute_classification_metrics,
)


def test_classification_metrics_and_protocol() -> None:
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    metrics = compute_classification_metrics(y_true, y_pred, average="macro")
    assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1"}
    assert metrics["accuracy"] == pytest.approx(0.75)

    meta = EvaluationMetadata(dataset_name="synthetic", split_name="val", seed=42)
    protocol = ClassificationEvaluationProtocol()
    result = protocol.evaluate(y_true, y_pred, meta)
    assert result.num_samples == 4
    assert result.metrics["accuracy"] == pytest.approx(0.75)


def test_invalid_metric_and_protocol_inputs() -> None:
    with pytest.raises(MetricError, match="empty"):
        compute_classification_metrics([], [])
    with pytest.raises(MetricError, match="mismatch"):
        compute_classification_metrics([0, 1], [0])
    with pytest.raises(MetricError, match="Invalid average"):
        compute_classification_metrics([0, 1], [0, 1], average="invalid")
    with pytest.raises(ProtocolError, match="dataset_name"):
        EvaluationMetadata(dataset_name="", split_name="val", seed=42)
