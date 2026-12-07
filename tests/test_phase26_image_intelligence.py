import io
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from evox import EVOX
from evox.deployment.ui_helpers import get_system_status, predict_evox_image
from evox.vision import (
    CIFAR10_CLASSES,
    CIFAR10Classifier,
    load_cifar10_checkpoint,
    predict_cifar10,
    preprocess_image,
)


def _checkpoint(path, model=None):
    model = model or CIFAR10Classifier()
    torch.save({
        "format_version": 1,
        "dataset": "cifar10",
        "classes": list(CIFAR10_CLASSES),
        "mean": [0.4914, 0.4822, 0.4465],
        "std": [0.2470, 0.2435, 0.2616],
        "model_state_dict": model.state_dict(),
        "training": {"seed": 1},
    }, path)
    return path


def test_image_preprocessing_handles_rgb_gray_alpha_and_invalid_uploads():
    rgb = io.BytesIO()
    Image.new("RGB", (70, 30), (120, 80, 20)).save(rgb, format="PNG")
    tensor = preprocess_image(rgb.getvalue())
    assert tensor.shape == (1, 3, 32, 32)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

    gray = io.BytesIO()
    Image.new("L", (8, 8), 90).save(gray, format="PNG")
    assert preprocess_image(gray.getvalue()).shape == (1, 3, 32, 32)

    alpha = io.BytesIO()
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(alpha, format="PNG")
    assert preprocess_image(alpha.getvalue()).shape == (1, 3, 32, 32)
    with pytest.raises(ValueError, match="decode"):
        preprocess_image(b"not an image")


def test_image_classifier_shapes_and_input_validation():
    model = CIFAR10Classifier().eval()
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
    with pytest.raises(ValueError, match="32, 32"):
        model(torch.zeros(1, 3, 64, 64))


def test_top5_probabilities_are_ranked_and_latency_is_reported():
    prediction = predict_cifar10(CIFAR10Classifier().eval(), torch.zeros(1, 3, 32, 32))
    assert prediction.predicted_class in CIFAR10_CLASSES
    assert len(prediction.top5) == 5
    confidences = [item["confidence"] for item in prediction.top5]
    assert confidences == sorted(confidences, reverse=True)
    assert sum(item["confidence"] for item in prediction.top5) <= 1.00001
    assert prediction.confidence == pytest.approx(confidences[0])
    assert prediction.latency_ms >= 0
    with pytest.raises(ValueError, match="one preprocessed"):
        predict_cifar10(CIFAR10Classifier(), torch.zeros(2, 3, 32, 32))
    with pytest.raises(ValueError, match="finite"):
        predict_cifar10(CIFAR10Classifier(), torch.full((1, 3, 32, 32), float("nan")))


def test_checkpoint_load_validation_and_evox_core_integration(tmp_path):
    checkpoint = _checkpoint(tmp_path / "model.pt")
    loaded, metadata = load_cifar10_checkpoint(checkpoint)
    assert metadata["dataset"] == "cifar10"
    assert isinstance(loaded, CIFAR10Classifier)

    config = tmp_path / "evox.yaml"
    config.write_text(yaml.safe_dump({
        "modalities": ["image"], "embedding_dim": 8, "num_classes": 4,
        "fusion_type": "gated", "image_size": [32, 32], "image_checkpoint_path": str(checkpoint),
    }), encoding="utf-8")
    core = EVOX.from_config(config)
    assert not any(key.startswith("image_classifier.") for key in core.state_dict())
    prediction = core.predict_image(torch.zeros(1, 3, 32, 32))
    assert prediction.checkpoint_loaded is True
    assert core.image_classifier is not None

    core_without_checkpoint = EVOX.from_config(config, checkpoint_path=tmp_path / "missing.pt")
    core_without_checkpoint.image_classifier = None
    with pytest.raises(RuntimeError, match="No trained CIFAR-10"):
        core_without_checkpoint.predict_image(torch.zeros(1, 3, 32, 32))
    with pytest.raises(FileNotFoundError, match="not found"):
        load_cifar10_checkpoint(tmp_path / "absent.pt")


def test_streamlit_backend_uses_the_checkpoint_loaded_in_core(tmp_path, monkeypatch):
    checkpoint = _checkpoint(tmp_path / "ui.pt")
    config = tmp_path / "ui.yaml"
    config.write_text(yaml.safe_dump({
        "modalities": ["image"], "embedding_dim": 8, "num_classes": 4,
        "fusion_type": "gated", "image_size": [32, 32], "image_checkpoint_path": str(checkpoint),
    }), encoding="utf-8")
    model = EVOX.from_config(config)
    upload = io.BytesIO()
    Image.new("RGB", (16, 16), (80, 110, 130)).save(upload, format="JPEG")
    prediction = predict_evox_image(model, upload.getvalue())
    assert prediction.checkpoint_loaded
    assert len(prediction.top5) == 5
    assert isinstance(get_system_status()["image_checkpoint_available"], bool)


def test_streamlit_image_upload_prediction_and_history_flow():
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    upload = io.BytesIO()
    Image.new("RGB", (48, 36), (180, 90, 35)).save(upload, format="PNG")
    ui_path = Path(__file__).resolve().parents[1] / "src/evox/deployment/ui.py"
    app = streamlit_testing.AppTest.from_file(str(ui_path), default_timeout=30).run()
    app.radio[0].set_value("Image Intelligence").run()
    app.file_uploader[0].set_value(("sample.png", upload.getvalue(), "image/png")).run()
    app.button[0].click().run()

    assert not list(app.exception)
    assert len(app.success) == 1
    assert len(app.dataframe) == 1
    history = app.session_state["image_prediction_history"]
    assert len(history) == 1
    assert history[0]["filename"] == "sample.png"
    assert 0.0 <= history[0]["confidence"] <= 1.0
