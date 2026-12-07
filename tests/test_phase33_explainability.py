"""Phase 33 tests for Explainable AI across image, text, audio, video, and multimodal."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from evox.encoders.image import ImageEncoder
from evox.evaluation.explainability import (
    audio_spectrogram_attribution,
    deletion_insertion_auc,
    explanation_stability,
    grad_cam,
    grad_cam_plus_plus,
    integrated_gradients,
    multimodal_modality_attribution,
    overlay_heatmap,
    token_leave_one_out_attribution,
    video_frame_attribution,
)
from evox.learning.reasoning import MultimodalReasoningEngine


def test_image_gradcam_and_integrated_gradients() -> None:
    torch.manual_seed(0)
    enc = ImageEncoder(input_size=(32, 32)).eval()
    model = nn.Sequential(enc, nn.Linear(128, 5)).eval()
    target_layer = [m for m in enc.modules() if isinstance(m, nn.Conv2d)][-1]
    x = torch.rand(1, 3, 32, 32)

    cam, pred, conf = grad_cam(model, target_layer, x)
    assert cam.shape == (32, 32)
    assert np.isfinite(cam).all()
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0
    assert 0 <= pred < 5
    assert 0.0 <= conf <= 1.0

    cam_pp, pred_pp, _ = grad_cam_plus_plus(model, target_layer, x)
    assert cam_pp.shape == (32, 32)
    assert pred_pp == pred

    ig, pred_ig, _ = integrated_gradients(model, x, steps=4)
    assert ig.shape == (3, 32, 32)
    assert pred_ig == pred

    overlay = overlay_heatmap(np.zeros((32, 32, 3), dtype=np.uint8), cam)
    assert overlay.shape == (32, 32, 3)
    assert overlay.dtype == np.uint8

    faith = deletion_insertion_auc(model, x, cam, pred, steps=2)
    assert "deletion_auc" in faith and "insertion_auc" in faith
    assert explanation_stability(cam, cam) == pytest.approx(1.0, abs=1e-5)


def test_text_audio_video_and_multimodal_explainability() -> None:
    def text_pred(txt: str) -> tuple[int, float, np.ndarray]:
        p1 = 0.9 if "good" in txt.lower() else 0.1
        probs = np.array([1.0 - p1, p1], dtype=np.float32)
        return int(np.argmax(probs)), float(np.max(probs)), probs

    txt_res = token_leave_one_out_attribution(text_pred, "very good product")
    assert txt_res["tokens"] == ["very", "good", "product"]
    assert txt_res["scores"][1] > 0.5

    audio_model = nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(4, 3),
    ).eval()
    aud_res = audio_spectrogram_attribution(audio_model, torch.randn(1, 1, 16, 12), steps=4)
    assert len(aud_res["time_importance"]) == 12

    class VidNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(3, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x.mean(dim=(1, 3, 4)))

    vid_res = video_frame_attribution(VidNet().eval(), torch.randn(1, 4, 3, 8, 8))
    assert len(vid_res["frame_scores"]) == 4
    assert sum(vid_res["frame_scores"]) == pytest.approx(1.0, abs=1e-4)

    engine = MultimodalReasoningEngine(
        input_dims={"image": 16, "text": 16}, shared_dim=16, num_classes=3, num_heads=2
    ).eval()
    mm_res = multimodal_modality_attribution(
        engine, {"image": torch.randn(1, 16), "text": torch.randn(1, 16)}
    )
    assert set(mm_res["modality_importance"].keys()) == {"image", "text"}
    assert sum(mm_res["modality_importance"].values()) == pytest.approx(1.0, abs=1e-4)


def test_explainability_invalid_inputs() -> None:
    enc = ImageEncoder(input_size=(32, 32)).eval()
    model = nn.Sequential(enc, nn.Linear(128, 5)).eval()
    target_layer = [m for m in enc.modules() if isinstance(m, nn.Conv2d)][-1]
    with pytest.raises(ValueError):
        grad_cam(model, target_layer, torch.zeros(2, 3, 32, 32))
    with pytest.raises(ValueError):
        grad_cam(model, target_layer, torch.full((1, 3, 32, 32), float("nan")))
