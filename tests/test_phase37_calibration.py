from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from evox import EVOX
from evox.evaluation.phase37 import (
    calibrated_confidence_threshold,
    load_fashion_mnist_test,
    reconstruct_phase26_train_validation_indices,
    split_cifar10_calibration_test_indices,
)
from evox.vision import (
    ImageCalibration,
    confidence_metrics,
    file_sha256,
    fit_temperature,
    load_image_calibration,
    ood_metrics,
    predict_cifar10,
)


def test_phase26_split_reconstruction_matches_training_protocol() -> None:
    train_indices, validation_indices = reconstruct_phase26_train_validation_indices(
        train_size=100, validation_size=20, seed=2026
    )
    expected = torch.randperm(100, generator=torch.Generator().manual_seed(2026)).tolist()
    assert validation_indices == expected[:20]
    assert train_indices == expected[20:]
    assert set(train_indices).isdisjoint(validation_indices)
    assert sorted(train_indices + validation_indices) == list(range(100))


def test_cifar10_calibration_and_test_partitions_are_stratified_and_disjoint() -> None:
    labels = torch.tensor([class_id for class_id in range(10) for _ in range(8)])
    calibration, final_test = split_cifar10_calibration_test_indices(
        labels, calibration_per_class=3, seed=3701
    )
    assert len(calibration) == 30
    assert len(final_test) == 50
    assert set(calibration).isdisjoint(final_test)
    assert sorted(calibration + final_test) == list(range(len(labels)))
    assert torch.bincount(labels[calibration], minlength=10).tolist() == [3] * 10
    assert torch.bincount(labels[final_test], minlength=10).tolist() == [5] * 10
    assert calibration == split_cifar10_calibration_test_indices(
        labels, calibration_per_class=3, seed=3701
    )[0]


def test_phase37_split_validation_rejects_invalid_partitions() -> None:
    with pytest.raises(ValueError, match="calibration_per_class"):
        split_cifar10_calibration_test_indices([0] * 20, calibration_per_class=0)
    with pytest.raises(ValueError, match="Class 0"):
        split_cifar10_calibration_test_indices([0] * 2 + list(range(1, 10)), calibration_per_class=2)
    with pytest.raises(ValueError, match="validation_size"):
        reconstruct_phase26_train_validation_indices(train_size=10, validation_size=10)


def test_temperature_and_calibration_metrics_use_deterministic_logits() -> None:
    logits = torch.tensor([[8.0, 0.0], [0.0, 8.0], [7.0, 0.0], [0.0, 7.0]])
    labels = torch.tensor([1, 1, 0, 0])
    temperature = fit_temperature(logits, labels)
    assert temperature > 1.0
    before = confidence_metrics(logits, labels)
    after = confidence_metrics(logits / temperature, labels)
    assert after["nll"] < before["nll"]
    assert after["ece"] < before["ece"]
    assert after["brier_score"] < before["brier_score"]
    assert after["accuracy"] == before["accuracy"]


def test_calibrated_ood_threshold_targets_id_coverage_and_reports_auroc() -> None:
    logits = torch.tensor([[5.0, 0.0], [4.0, 0.0], [3.0, 0.0], [2.0, 0.0]])
    threshold = calibrated_confidence_threshold(logits, temperature=1.0, target_id_coverage=0.75)
    confidence = torch.softmax(logits, dim=1).max(1).values
    assert float((confidence >= threshold).float().mean()) >= 0.75
    metrics = ood_metrics(
        torch.tensor([0.95, 0.9, 0.88]), torch.tensor([0.2, 0.25, 0.3]), threshold=0.5
    )
    assert metrics["auroc"] == 1.0
    assert metrics["ood_detection_rate"] == 1.0
    assert metrics["id_false_ood_rate"] == 0.0


def test_ood_loader_requires_verified_local_files_without_downloading(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="does not download"):
        load_fashion_mnist_test(tmp_path)


class _FixedLogitClassifier(nn.Module):
    """Deterministic contract fixture; no randomized parameters or quality claim."""

    def __init__(self) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), requires_grad=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(images.shape[0], -1)


def test_evox_core_returns_checkpoint_bound_calibrated_confidence() -> None:
    core = object.__new__(EVOX)
    nn.Module.__init__(core)
    object.__setattr__(core, "target_device", torch.device("cpu"))
    object.__setattr__(core, "image_classifier", _FixedLogitClassifier())
    object.__setattr__(core, "image_calibration", ImageCalibration(temperature=4.0, ood_threshold=0.3))
    prediction = core.predict_image(torch.zeros(1, 3, 32, 32))
    assert prediction.checkpoint_loaded
    assert prediction.temperature == 4.0
    assert prediction.calibrated_confidence is not None
    assert prediction.calibrated_confidence < prediction.confidence
    assert prediction.class_id == 0
    assert prediction.is_ood is True


def test_calibration_artifact_is_bound_to_the_exact_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "trained-checkpoint.bin"
    checkpoint.write_bytes(b"phase26-checkpoint-fixture")
    artifact = tmp_path / "calibration.json"
    artifact.write_text(json.dumps({
        "format_version": 1,
        "method": "temperature_scaling",
        "temperature": 1.75,
        "ood_threshold": 0.4,
        "checkpoint_sha256": file_sha256(checkpoint),
        "target_id_coverage": 0.95,
    }), encoding="utf-8")
    calibration = load_image_calibration(artifact, checkpoint_path=checkpoint)
    assert calibration.temperature == 1.75
    assert calibration.checkpoint_sha256 == file_sha256(checkpoint)
    other_checkpoint = tmp_path / "other.bin"
    other_checkpoint.write_bytes(b"different-checkpoint")
    with pytest.raises(ValueError, match="does not match"):
        load_image_calibration(artifact, checkpoint_path=other_checkpoint)


def test_runtime_calibration_status_distinguishes_missing_and_mismatched_artifacts(tmp_path) -> None:
    from evox.deployment.production import image_calibration_status

    checkpoint = tmp_path / "phase26.pt"
    checkpoint.write_bytes(b"phase26-trained-weights")
    calibration = tmp_path / "phase37.json"
    calibration.write_text(json.dumps({
        "format_version": 1, "method": "temperature_scaling", "temperature": 1.2,
        "ood_threshold": 0.4, "checkpoint_sha256": file_sha256(checkpoint),
    }), encoding="utf-8")
    assert image_calibration_status(str(checkpoint), str(calibration)) == "available"
    calibration.write_text(json.dumps({
        "format_version": 1, "method": "temperature_scaling", "temperature": 1.2,
        "ood_threshold": 0.4, "checkpoint_sha256": "incorrect-digest",
    }), encoding="utf-8")
    assert image_calibration_status(str(checkpoint), str(calibration)) == "incompatible"
    assert image_calibration_status(str(checkpoint), str(tmp_path / "missing.json")) == "unavailable"


def test_readiness_reports_calibration_checkpoint_mismatch(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from evox.deployment.api import create_app
    from evox.deployment.production import ProductionSettings

    checkpoint = tmp_path / "phase26.pt"
    checkpoint.write_bytes(b"local-image-model")
    calibration = tmp_path / "phase37.json"
    calibration.write_text(json.dumps({
        "format_version": 1, "method": "temperature_scaling", "temperature": 1.0,
        "ood_threshold": 0.4, "checkpoint_sha256": "another-checkpoint",
    }), encoding="utf-8")
    settings = ProductionSettings(image_checkpoint=str(checkpoint), image_calibration=str(calibration))
    response = TestClient(create_app(settings=settings)).get("/health/ready")
    assert response.status_code == 200
    assert response.json()["models"]["image"] == "available"
    assert response.json()["models"]["image_calibration"] == "incompatible"


def test_fastapi_image_response_exposes_calibration(monkeypatch, tmp_path) -> None:
    from fastapi.testclient import TestClient

    from evox.deployment.production import ProductionSettings
    from evox.deployment import production
    from evox.deployment.api import create_app

    checkpoint = tmp_path / "phase26.pt"
    checkpoint.touch()
    calibration_path = tmp_path / "phase37.json"
    calibration_path.touch()
    expected = SimpleNamespace(
        class_id=2,
        predicted_class="bird",
        confidence=0.7,
        calibrated_confidence=0.52,
        temperature=1.8,
        ood_threshold=0.31,
        is_ood=False,
        top5=({"class_id": 2, "class_name": "bird", "confidence": 0.52},),
        latency_ms=3.2,
    )
    fake_core = SimpleNamespace(predict_image=lambda image: expected)
    monkeypatch.setattr(production, "load_image_model", lambda *args: fake_core)
    settings = ProductionSettings(
        image_checkpoint=str(checkpoint), image_calibration=str(calibration_path)
    )
    upload = io.BytesIO()
    Image.new("RGB", (32, 32), (12, 24, 36)).save(upload, format="PNG")
    response = TestClient(create_app(settings=settings)).post(
        "/predict/image", files={"file": ("sample.png", upload.getvalue(), "image/png")}
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["confidence"] == 0.7
    assert payload["calibrated_confidence"] == 0.52
    assert payload["temperature"] == 1.8
    assert payload["ood_threshold"] == 0.31
    assert payload["is_ood"] is False


def test_streamlit_api_adapter_preserves_calibrated_fields(monkeypatch) -> None:
    from evox.deployment import ui

    monkeypatch.setenv("EVOX_API_BASE_URL", "http://evox-api.test")

    class _Response:
        def raise_for_status(self) -> None:
            return None

        @staticmethod
        def json() -> dict[str, object]:
            return {
                "predicted_class": "bird", "class_id": 2, "confidence": 0.7,
                "calibrated_confidence": 0.52, "temperature": 1.8, "ood_threshold": 0.31,
                "is_ood": False, "top5": [], "latency_ms": 3.2,
            }

    monkeypatch.setattr(ui.requests, "post", lambda *args, **kwargs: _Response())
    prediction = ui._predict_image(b"image-bytes")
    assert prediction.calibrated_confidence == 0.52
    assert prediction.temperature == 1.8
    assert prediction.ood_threshold == 0.31
