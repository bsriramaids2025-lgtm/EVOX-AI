"""Audio modality loader for EVOX-AI."""

from pathlib import Path

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
from scipy.io import wavfile


class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be found, decoded, or is empty."""


def load_audio(
    path: str | Path,
    target_sample_rate: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Load an audio file as ``(waveform, sample_rate)``.

    Preserves the original sample rate, duration, and channel count unless
    ``target_sample_rate`` is explicitly provided.

    Args:
        path: Path to the audio file.
        target_sample_rate: Optional target sample rate for explicit resampling.

    Returns:
        Tuple of ``(waveform, sample_rate)`` where ``waveform`` is a
        ``torch.float32`` tensor of shape ``(channels, num_samples)``.

    Raises:
        AudioLoadError: If the file is missing, corrupt, or empty.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise AudioLoadError(f"Audio file not found: '{audio_path}'.")

    waveform: torch.Tensor
    sample_rate: int

    try:
        waveform, sample_rate = torchaudio.load(str(audio_path))
    except Exception as torchaudio_exc:
        # Fallback to scipy.io.wavfile for standard WAV files when optional
        # torchaudio backends (e.g., torchcodec/soundfile) are unavailable.
        try:
            sr, data = wavfile.read(str(audio_path))
            sample_rate = int(sr)
            arr = np.asarray(data)
            if arr.ndim == 1:
                arr = arr[:, None]
            if np.issubdtype(arr.dtype, np.integer):
                max_val = float(np.iinfo(arr.dtype).max)
                arr = arr.astype(np.float32) / max_val
            else:
                arr = arr.astype(np.float32)
            waveform = torch.from_numpy(arr.T.copy())
        except Exception as wav_exc:
            raise AudioLoadError(
                f"Failed to load audio '{audio_path}': {torchaudio_exc} (wav fallback: {wav_exc})"
            ) from wav_exc

    if waveform.numel() == 0 or waveform.shape[-1] == 0:
        raise AudioLoadError(f"Audio file '{audio_path}' is empty.")

    if target_sample_rate is not None:
        if target_sample_rate <= 0:
            raise AudioLoadError(
                f"target_sample_rate must be positive, got {target_sample_rate}."
            )
        if sample_rate != target_sample_rate:
            waveform = AF.resample(waveform, orig_freq=sample_rate, new_freq=target_sample_rate)
            sample_rate = target_sample_rate

    return waveform.to(torch.float32), sample_rate
