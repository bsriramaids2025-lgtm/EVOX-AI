from __future__ import annotations

import io
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from evox.deployment.api import create_app
from evox.deployment.production import ProductionSettings


def test_settings_parse_and_production_security(monkeypatch):
    monkeypatch.setenv("EVOX_ENV", "production")
    monkeypatch.setenv("EVOX_API_TOKEN", "test-token")
    monkeypatch.setenv("EVOX_CORS_ORIGINS", "https://app.example, https://admin.example/")
    settings = ProductionSettings.from_env()
    assert settings.cors_origins == ("https://app.example", "https://admin.example")
    monkeypatch.delenv("EVOX_API_TOKEN")
    with pytest.raises(ValueError, match="required"):
        ProductionSettings.from_env()
    monkeypatch.setenv("EVOX_API_TOKEN", "test-token")
    monkeypatch.setenv("EVOX_CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="Wildcard"):
        ProductionSettings.from_env()


def test_health_readiness_and_legacy_routes(tmp_path):
    settings = ProductionSettings(
        image_checkpoint=str(tmp_path / "missing.pt"),
        text_checkpoint=str(tmp_path / "missing-text.pt"),
        text_vocabulary=str(tmp_path / "missing-vocab.json"),
        audio_checkpoint=str(tmp_path / "missing-audio.pt"),
        video_checkpoint=str(tmp_path / "missing-video.pt"),
    )
    client = TestClient(create_app(settings=settings))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/health/live").json() == {"status": "alive"}
    ready_response = client.get("/health/ready")
    assert ready_response.status_code == 503
    ready = ready_response.json()
    assert ready["status"] == "not_ready"
    assert ready["models"]["image"] == "unavailable"
    assert ready["models"]["audio"] == "unavailable"
    assert client.get("/docs").status_code == 200
    assert client.post("/predict/text", json={"texts": ["hello"]}).status_code == 404
    assert client.post("/predict/text", json={"texts": []}).status_code == 422


def test_optional_modalities_do_not_block_image_readiness(tmp_path):
    checkpoint = tmp_path / "image.pt"
    checkpoint.write_bytes(b"checkpoint-present")
    settings = ProductionSettings(
        image_checkpoint=str(checkpoint), image_calibration=str(tmp_path / "missing.json"),
        text_checkpoint=str(tmp_path / "missing-text.pt"), text_vocabulary=str(tmp_path / "missing-vocab.json"),
        audio_checkpoint=str(tmp_path / "missing-audio.pt"), video_checkpoint=str(tmp_path / "missing-video.pt"),
    )
    response = TestClient(create_app(settings=settings)).get("/health/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["models"]["text"] == "unavailable"
    assert response.json()["models"]["audio"] == "unavailable"
    assert response.json()["models"]["video"] == "unavailable"


def test_auth_and_text_inference():
    settings = ProductionSettings(api_token="secret-test")
    client = TestClient(create_app(engines={"text": object()}, settings=settings))
    assert client.get("/models").status_code == 401
    assert client.get("/models", headers={"Authorization": "Bearer incorrect"}).status_code == 401
    headers = {"Authorization": "Bearer secret-test"}
    assert client.get("/models", headers=headers).json()["models"] == [
        "audio", "image", "image_calibration", "text", "video"
    ]
    assert client.post("/predict/text", json={"texts": ["hello"]}, headers=headers).json() == {
        "status": "ok", "num_inputs": 1
    }


def test_image_upload_validation_and_prediction(monkeypatch, tmp_path):
    class Prediction:
        class_id = 2
        predicted_class = "bird"
        confidence = 0.7
        top5 = ({"class_id": 2, "class_name": "bird", "confidence": 0.7},)
        latency_ms = 2.5

    class Model:
        def predict_image(self, tensor):
            assert tuple(tensor.shape) == (1, 3, 32, 32)
            return Prediction()

    monkeypatch.setattr("evox.deployment.production.load_image_model", lambda *args: Model())
    settings = ProductionSettings(image_checkpoint=str(tmp_path / "ready.pt"))
    client = TestClient(create_app(settings=settings))
    assert client.post("/predict/image", files={"file": ("bad.txt", b"x", "text/plain")}).status_code == 415
    encoded = io.BytesIO()
    Image.new("RGB", (40, 30), color="red").save(encoded, format="PNG")
    response = client.post("/predict/image", files={"file": ("photo.png", encoded.getvalue(), "image/png")})
    assert response.status_code == 200
    assert response.json()["predicted_class"] == "bird"
    assert response.json()["latency_ms"] == 2.5


def test_upload_limit_is_bounded():
    settings = ProductionSettings(max_upload_bytes=8)
    client = TestClient(create_app(settings=settings))
    response = client.post("/predict/image", files={"file": ("large.png", b"x" * 9, "image/png")})
    assert response.status_code == 413


def test_image_cache_key_changes_when_artifact_replaced(monkeypatch, tmp_path):
    from evox.deployment import production

    checkpoint = tmp_path / "same.pt"
    calibration = tmp_path / "calibration.json"
    checkpoint.write_bytes(b"version-one")
    calibration.write_bytes(b"cal-one")
    keys = []
    monkeypatch.setattr(production, "_load_image_model", lambda *args: keys.append(args[3:]) or object())
    production.load_image_model(str(checkpoint), str(calibration), "config.yaml")
    checkpoint.write_bytes(b"version-two")
    calibration.write_bytes(b"cal-two")
    production.load_image_model(str(checkpoint), str(calibration), "config.yaml")
    assert keys[0] != keys[1]


def test_text_endpoint_uses_available_checkpoint(monkeypatch, tmp_path):
    checkpoint = tmp_path / "text.pt"
    vocabulary = tmp_path / "vocab.json"
    checkpoint.touch()
    vocabulary.touch()
    monkeypatch.setattr(
        "evox.deployment.ui_helpers.predict_ag_news_text",
        lambda text, checkpoint_path, vocabulary_path: {"label": "Sci/Tech", "text": text},
    )
    settings = ProductionSettings(text_checkpoint=str(checkpoint), text_vocabulary=str(vocabulary))
    response = TestClient(create_app(settings=settings)).post(
        "/predict/text", json={"texts": ["new chip"]}
    )
    assert response.status_code == 200
    assert response.json()["predictions"] == [{"label": "Sci/Tech", "text": "new chip"}]


def test_audio_video_routes_forward_configured_checkpoint(monkeypatch, tmp_path):
    from evox.deployment import api

    calls = []
    monkeypatch.setattr(
        api,
        "_optional_file_inference",
        lambda modality, data, suffix, checkpoint: calls.append((modality, suffix, checkpoint)) or {"ok": True},
    )
    settings = ProductionSettings(
        audio_checkpoint="mounted/audio.pt", video_checkpoint="mounted/video.pt"
    )
    client = TestClient(create_app(settings=settings))
    assert client.post("/predict/audio", files={"file": ("a.wav", b"wave", "audio/wav")}).status_code == 200
    assert client.post("/predict/video", files={"file": ("v.avi", b"video", "video/x-msvideo")}).status_code == 200
    assert calls == [
        ("audio", ".wav", "mounted/audio.pt"),
        ("video", ".avi", "mounted/video.pt"),
    ]


def test_docker_and_cloudrun_configuration_parse():
    root = Path(__file__).parents[1]
    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    assert set(compose["services"]) == {"api", "frontend"}
    assert compose["services"]["api"]["healthcheck"]
    assert compose["services"]["frontend"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert compose["services"]["frontend"]["environment"]["EVOX_API_BASE_URL"] == "http://api:8080"
    for name in ("api-service.yaml", "ui-service.yaml"):
        manifest = yaml.safe_load((root / "deploy" / "cloudrun" / name).read_text(encoding="utf-8"))
        container = manifest["spec"]["template"]["spec"]["containers"][0]
        assert container["resources"]["limits"]["cpu"] == "1"
        assert manifest["spec"]["template"]["metadata"]["annotations"]["autoscaling.knative.dev/maxScale"] == "1"
    assert "HEALTHCHECK" in (root / "docker" / "backend.Dockerfile").read_text()
    assert "USER 10001" in (root / "docker" / "frontend.Dockerfile").read_text()
