import torch

from evox.encoders.audio import AdvancedAudioAugmenter, MultiScaleResNetAudioEncoder
from evox.learning.ssl import AudioRepresentationConfig


def test_audio_representation_config_yaml() -> None:
    cfg = AudioRepresentationConfig.from_yaml("configs/audio_representation.yaml")
    assert cfg.encoder == "multiscale_resnet_audio"
    assert cfg.sample_rate == 16000
    assert cfg.feature_dim == 128


def test_multiscale_audio_encoder_and_augmenter() -> None:
    enc = MultiScaleResNetAudioEncoder(channels=(8, 16), feature_dim=32)
    aug = AdvancedAudioAugmenter()
    wav = torch.randn(3, 1, 16000)
    mask = torch.ones(3, 16000, dtype=torch.bool)
    mask[1, 8000:] = False

    aug.train()
    wav_aug = aug(wav)
    assert wav_aug.shape == wav.shape

    aug.eval()
    assert torch.equal(aug(wav), wav)

    out = enc(wav_aug, mask)
    assert out.shape == (3, 32)
    out.sum().backward()
