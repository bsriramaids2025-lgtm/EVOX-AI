import pytest

from evox.data.multimodal_aligned import (
    AlignedMultimodalSample,
    stratified_split_aligned_samples,
    validate_aligned_splits,
)
from evox.evaluation.metrics import MetricError, aggregate_seed_metrics


def test_stratified_split_aligned_samples_and_leakage() -> None:
    samples = [
        AlignedMultimodalSample(
            sample_id=f"s_{i}",
            image_bytes=b"png",
            text=f"item {i}",
            label="Apparel" if i < 10 else "Footwear",
            group_id=f"s_{i}",
        )
        for i in range(20)
    ]
    tr, va, te = stratified_split_aligned_samples(samples, seed=42)
    validate_aligned_splits(tr, va, te)
    assert {s.label for s in tr} == {"Apparel", "Footwear"}
    assert {s.label for s in te} == {"Apparel", "Footwear"}


def test_aggregate_seed_metrics() -> None:
    agg = aggregate_seed_metrics(
        [
            {"accuracy": 0.80, "f1": 0.78},
            {"accuracy": 0.84, "f1": 0.82},
            {"accuracy": 0.82, "f1": 0.80},
        ]
    )
    assert agg["accuracy"]["mean"] == pytest.approx(0.82)
    assert agg["accuracy"]["std"] == pytest.approx(0.02)
    with pytest.raises(MetricError, match="empty"):
        aggregate_seed_metrics([])
