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
