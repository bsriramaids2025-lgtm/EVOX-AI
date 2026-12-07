import torch

from evox.evaluation.metrics import aggregate_seed_metrics


def test_multiseed_metric_aggregation() -> None:
    agg = aggregate_seed_metrics(
        [
            {"accuracy": 0.30, "top5_accuracy": 0.80},
            {"accuracy": 0.34, "top5_accuracy": 0.84},
            {"accuracy": 0.32, "top5_accuracy": 0.82},
        ]
    )
    assert abs(agg["accuracy"]["mean"] - 0.32) < 1e-6
    assert abs(agg["accuracy"]["std"] - 0.02) < 1e-6
    assert abs(agg["top5_accuracy"]["mean"] - 0.82) < 1e-6
