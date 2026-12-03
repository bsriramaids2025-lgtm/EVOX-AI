import sys
import torch
import torchaudio
import torchaudio.transforms as AT
import torchvision
import torchvision.transforms.v2 as T


def test_python_version() -> None:
    assert sys.version_info[:2] == (3, 11)


def test_pytorch_versions() -> None:
    assert torch.__version__ == "2.11.0+cpu"
    assert torchvision.__version__ == "0.26.0+cpu"
    assert torchaudio.__version__ == "2.11.0+cpu"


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
