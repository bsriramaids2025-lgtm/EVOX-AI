"""Phase 20 video representation learning smoke experiment (synthetic clips)."""

import json
import time
from pathlib import Path

import torch
from torch import nn

from evox.encoders.image import ImageEncoder
from evox.encoders.video import AdvancedVideoAugmenter, TemporalTransformerVideoEncoder
from evox.learning.ssl import (
    SSLProjectionHead,
    VideoRepresentationConfig,
    linear_probe_eval,
    nt_xent_loss,
)
from evox.utils.reproducibility import set_seed


def main() -> None:
    cfg = VideoRepresentationConfig.from_yaml("configs/video_representation.yaml")
    set_seed(cfg.seed)

    try:
        import cv2  # noqa: F401
        cv2_available = True
    except ImportError:
        cv2_available = False

    # Clearly labelled synthetic video clips (real UCF101 requires opencv-python)
    x_tr = torch.rand(16, cfg.num_frames, 3, *cfg.image_size)
    y_tr = torch.tensor([i % 2 for i in range(16)], dtype=torch.long)
    m_tr = torch.ones(16, cfg.num_frames, dtype=torch.bool)
    x_te = torch.rand(8, cfg.num_frames, 3, *cfg.image_size)
    y_te = torch.tensor([i % 2 for i in range(8)], dtype=torch.long)
    m_te = torch.ones(8, cfg.num_frames, dtype=torch.bool)

    frame_enc = ImageEncoder(input_size=cfg.image_size, channels=cfg.channels, feature_dim=cfg.feature_dim, use_batchnorm=True)
    vid_enc = TemporalTransformerVideoEncoder(
        frame_enc, feature_dim=cfg.feature_dim, max_frames=cfg.num_frames, num_heads=cfg.num_heads, num_layers=cfg.num_layers
    )
    aug = AdvancedVideoAugmenter()
    proj = SSLProjectionHead(cfg.feature_dim, 64, 32)
    opt = torch.optim.AdamW(list(vid_enc.parameters()) + list(proj.parameters()), lr=cfg.learning_rate)

    t0 = time.perf_counter()
    losses = []
    for _ in range(cfg.epochs):
        vid_enc.train()
        proj.train()
        aug.train()
        v1, v2 = aug(x_tr), aug(x_tr)
        opt.zero_grad()
        loss = nt_xent_loss(proj(vid_enc(v1, m_tr)), proj(vid_enc(v2, m_tr)), temperature=cfg.temperature)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    ssl_sec = time.perf_counter() - t0

    probe = linear_probe_eval(
        vid_enc, x_tr, y_tr, x_te, y_te, num_classes=2, feature_dim=cfg.feature_dim, epochs=10, mask_tr=m_tr, mask_te=m_te
    )

    results = {
        "real_ucf101_status": "not_executed" if not cv2_available else "available",
        "cv2_available": cv2_available,
        "synthetic_smoke": {
            "num_clips_train": 16,
            "num_clips_test": 8,
            "num_frames": cfg.num_frames,
            "feature_dim": cfg.feature_dim,
            "ssl_losses": losses,
            "ssl_seconds": ssl_sec,
            "linear_probe": probe,
        },
    }
    out_dir = Path("experiments/phase20")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
