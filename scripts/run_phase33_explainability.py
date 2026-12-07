"""Phase 33: Evaluate Explainable AI methods across image, text, audio, video, and multimodal."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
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

OUT_DIR = Path("experiments/phase33")


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Image Explainability
    enc = ImageEncoder(input_size=(32, 32)).eval()
    img_model = nn.Sequential(enc, nn.Linear(128, 10)).eval()
    target_layer = [m for m in enc.modules() if isinstance(m, nn.Conv2d)][-1]
    img_x = torch.rand(1, 3, 32, 32)

    t0 = time.perf_counter()
    cam, pred_img, conf_img = grad_cam(img_model, target_layer, img_x)
    gradcam_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cam_pp, _, _ = grad_cam_plus_plus(img_model, target_layer, img_x)
    gradcam_pp_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ig_map, _, _ = integrated_gradients(img_model, img_x, steps=16)
    ig_ms = (time.perf_counter() - t0) * 1000.0

    # Faithfulness & Stability
    faith = deletion_insertion_auc(img_model, img_x, cam, pred_img, steps=5)
    noisy_cam, _, _ = grad_cam(img_model, target_layer, (img_x + 0.01 * torch.randn_like(img_x)).clamp(0, 1))
    stability = explanation_stability(cam, noisy_cam)
    _ = overlay_heatmap((img_x.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8), cam)

    # 2. Text Explainability
    def simple_text_pred(txt: str) -> tuple[int, float, np.ndarray]:
        score = 0.8 if "shoe" in txt.lower() or "sneaker" in txt.lower() else 0.2
        probs = np.array([1.0 - score, score], dtype=np.float32)
        pred = int(np.argmax(probs))
        return pred, float(probs[pred]), probs

    t0 = time.perf_counter()
    txt_attr = token_leave_one_out_attribution(simple_text_pred, "Running sneaker shoes black")
    text_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Audio Explainability
    audio_model = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(8, 4),
    ).eval()
    spec_x = torch.randn(1, 1, 32, 32)
    t0 = time.perf_counter()
    audio_attr = audio_spectrogram_attribution(audio_model, spec_x, steps=8)
    audio_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Video Explainability
    class TinyVideoModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(3, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, c, h, w = x.shape
            feats = self.net(x.view(b * t, c, h, w)).view(b, t, -1)
            return feats.mean(dim=1)

    vid_model = TinyVideoModel().eval()
    vid_x = torch.randn(1, 8, 3, 16, 16)
    t0 = time.perf_counter()
    vid_attr = video_frame_attribution(vid_model, vid_x)
    video_ms = (time.perf_counter() - t0) * 1000.0

    # 5. Multimodal Explainability (Phase 32)
    mm_engine = MultimodalReasoningEngine(
        input_dims={"image": 128, "text": 256},
        shared_dim=128,
        num_classes=5,
    ).eval()
    ckpt = Path("experiments/phase32/multimodal_reasoning.pt")
    if ckpt.is_file():
        payload = torch.load(ckpt, map_location="cpu", weights_only=True)
        mm_engine.load_state_dict(payload["state_dict"])

    t0 = time.perf_counter()
    mm_attr = multimodal_modality_attribution(
        mm_engine,
        {"image": torch.randn(1, 128), "text": torch.randn(1, 256)},
    )
    mm_ms = (time.perf_counter() - t0) * 1000.0

    metrics = {
        "image": {
            "predicted_class": pred_img,
            "confidence": round(conf_img, 4),
            "gradcam_ms": round(gradcam_ms, 3),
            "gradcam_pp_ms": round(gradcam_pp_ms, 3),
            "integrated_gradients_ms": round(ig_ms, 3),
            "deletion_auc": round(faith["deletion_auc"], 4),
            "insertion_auc": round(faith["insertion_auc"], 4),
            "stability_cosine": round(stability, 4),
        },
        "text": {
            "tokens": txt_attr["tokens"],
            "scores": [round(s, 4) for s in txt_attr["scores"]],
            "latency_ms": round(text_ms, 3),
        },
        "audio": {
            "time_frames": len(audio_attr["time_importance"]),
            "latency_ms": round(audio_ms, 3),
        },
        "video": {
            "top_frames": vid_attr["top_frames"],
            "latency_ms": round(video_ms, 3),
        },
        "multimodal": {
            "modality_importance": {
                k: round(v, 4) for k, v in mm_attr["modality_importance"].items()
            },
            "cross_modal_consistency": round(mm_attr["cross_modal_consistency"], 4),
            "latency_ms": round(mm_ms, 3),
        },
    }
    (OUT_DIR / "explainability_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
