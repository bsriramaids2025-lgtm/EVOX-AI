import sys

import torch
import torchaudio
import torchaudio.transforms as AT
import torchvision
import torchvision.transforms.v2 as T


def test_python_version() -> None:
    assert (3, 11) <= sys.version_info[:2] < (3, 14)


def _parse_major_minor(version_str: str) -> tuple[int, int]:
    base = version_str.split("+", 1)[0].split("-", 1)[0]
    parts = base.split(".")
    return int(parts[0]), int(parts[1])


def test_pytorch_versions() -> None:
    assert _parse_major_minor(torch.__version__) >= (2, 0)
    assert _parse_major_minor(torchvision.__version__) >= (0, 15)
    assert _parse_major_minor(torchaudio.__version__) >= (2, 0)


def test_torchvision_image_transforms() -> None:
    image: torch.Tensor = torch.rand(3, 64, 64)
    pipeline = T.Compose(
        [
            T.Resize((32, 32)),
            T.RandomHorizontalFlip(p=1.0),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    output: torch.Tensor = pipeline(image)
    assert output.shape == (3, 32, 32)
    assert output.dtype == torch.float32


def test_torchaudio_mel_spectrogram() -> None:
    waveform: torch.Tensor = torch.randn(1, 16000)
    mel_spec = AT.MelSpectrogram(sample_rate=16000, n_fft=400, n_mels=64)
    output: torch.Tensor = mel_spec(waveform)
    assert output.shape == (1, 64, 81)
    assert output.dtype == torch.float32
