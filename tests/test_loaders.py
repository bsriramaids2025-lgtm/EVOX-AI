from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.io import wavfile

from evox.data.loaders import (
    AudioLoadError,
    ImageLoadError,
    TextLoadError,
    VideoBackendError,
    inspect_video_metadata,
    load_audio,
    load_image,
    load_text,
    load_video_frames,
)


def test_load_image_rgb_and_corrupt(tmp_path: Path) -> None:
    img_path = tmp_path / "gray.png"
    Image.new("L", (16, 12), color=128).save(img_path)

    tensor = load_image(img_path)
    assert tensor.shape == (3, 12, 16)
    assert tensor.dtype == torch.uint8

    bad_path = tmp_path / "corrupt.png"
    bad_path.write_bytes(b"not an image")
    with pytest.raises(ImageLoadError):
        load_image(bad_path)


def test_load_audio_preserves_sample_rate(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    sr = 16000
    samples = (np.sin(2 * np.pi * 440 * np.linspace(0, 0.1, int(sr * 0.1))) * 32767).astype(
        np.int16
    )
    wavfile.write(wav_path, sr, samples)

    waveform, loaded_sr = load_audio(wav_path)
    assert loaded_sr == 16000
    assert waveform.dtype == torch.float32
    assert waveform.ndim == 2
    assert waveform.shape[1] == int(sr * 0.1)

    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "missing.wav")


def test_load_text_file_and_empty_rejection(tmp_path: Path) -> None:
    txt_path = tmp_path / "sample.txt"
    txt_path.write_text("EVOX multimodal text", encoding="utf-8")
    assert load_text(path=txt_path) == "EVOX multimodal text"
    assert load_text(inline_text="inline") == "inline"

    with pytest.raises(TextLoadError, match="empty"):
        load_text(inline_text="   \n\t  ")

    with pytest.raises(TextLoadError, match="Unsupported text encoding"):
        load_text(inline_text="text", encoding="not-a-real-codec")


def test_video_missing_backend_graceful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vid_path = tmp_path / "dummy.mp4"
    vid_path.write_bytes(b"0000")

    monkeypatch.setattr("evox.data.loaders.video._get_cv2", lambda: None)
    with pytest.raises(VideoBackendError, match="opencv-python"):
        inspect_video_metadata(vid_path)
    with pytest.raises(VideoBackendError, match="opencv-python"):
        load_video_frames(vid_path, num_frames=4)


def test_video_loader_reports_a_failed_sampled_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evox.data.loaders.video import VideoLoadError

    path = tmp_path / "partial.avi"
    path.write_bytes(b"fixture")

    class Capture:
        index = -1

        def isOpened(self):
            return True

        def get(self, prop):
            return 4 if prop == 1 else 25.0

        def set(self, _prop, frame_index):
            self.index = frame_index
            return True

        def read(self):
            if self.index == 3:
                return False, None
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            pass

    capture = Capture()
    backend = SimpleNamespace(
        VideoCapture=lambda _path: capture,
        CAP_PROP_FRAME_COUNT=1,
        CAP_PROP_FPS=2,
        CAP_PROP_POS_FRAMES=3,
        COLOR_BGR2RGB=4,
        cvtColor=lambda frame, _code: frame,
    )
    monkeypatch.setattr("evox.data.loaders.video._get_cv2", lambda: backend)

    with pytest.raises(VideoLoadError, match="sampled frame 3 of 4"):
        load_video_frames(path, num_frames=4)
