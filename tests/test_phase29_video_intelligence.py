from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evox.deployment.api import create_app
from evox.deployment.ui_helpers import predict_ucf101_video


def test_video_inference_missing_checkpoint_and_api(tmp_path: Path) -> None:
    vid_path = tmp_path / "sample.mp4"
    vid_path.write_bytes(b"fake_video")

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        predict_ucf101_video(vid_path, ckpt_path=tmp_path / "missing.pt")

    client = TestClient(create_app())
    assert "/predict/video" in client.get("/openapi.json").json()["paths"]
    resp = client.post("/predict/video")
    assert resp.status_code == 400


def test_real_ucf101_video_inference_if_present() -> None:
    sample_vid = Path("data/raw/videos/ucf101/ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi")
    ckpt = Path("experiments/phase29/ucf101_video.pt")
    if not sample_vid.is_file() or not ckpt.is_file():
        pytest.skip("Real UCF101 video or checkpoint not present.")
    res = predict_ucf101_video(sample_vid, ckpt_path=ckpt, num_frames=8, top_k=5)
    assert res["checkpoint_loaded"] is True
    assert len(res["top_k"]) == 5
    assert 0.0 <= res["confidence"] <= 1.0
