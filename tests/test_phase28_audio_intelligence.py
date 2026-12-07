from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from evox.deployment.ui_helpers import get_system_status, predict_speech_commands_audio


def test_trained_speech_commands_audio_inference(tmp_path: Path) -> None:
    status = get_system_status()
    assert status["audio_checkpoint_available"] is True

    wav_path = tmp_path / "tone.wav"
    sr = 16000
    samples = (np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sr)) * 32767).astype(np.int16)
    wavfile.write(wav_path, sr, samples)

    res = predict_speech_commands_audio(wav_path, top_k=3)
    assert res["checkpoint_loaded"] is True
    assert len(res["top_k"]) == 3
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["latency_ms"] >= 0.0

    silent_path = tmp_path / "silent.wav"
    wavfile.write(silent_path, sr, np.zeros(sr, dtype=np.int16))
    with pytest.raises(ValueError, match="silent"):
        predict_speech_commands_audio(silent_path)
