import torch

from evox.encoders.image import ImageEncoder
from evox.encoders.video import AdvancedVideoAugmenter, TemporalTransformerVideoEncoder
from evox.learning.ssl import VideoRepresentationConfig


def test_video_representation_config_yaml() -> None:
    cfg = VideoRepresentationConfig.from_yaml("configs/video_representation.yaml")
    assert cfg.encoder == "temporal_transformer_video"
    assert cfg.num_frames == 8
    assert cfg.feature_dim == 64


def test_temporal_transformer_video_encoder_and_augmenter() -> None:
    frame_enc = ImageEncoder(input_size=(32, 32), channels=(8, 16), feature_dim=32, use_batchnorm=True)
    vid_enc = TemporalTransformerVideoEncoder(frame_enc, feature_dim=32, max_frames=8, num_heads=4, num_layers=1)
    aug = AdvancedVideoAugmenter()

    clips = torch.rand(2, 6, 3, 32, 32)
    mask = torch.tensor([[True, True, True, True, False, False], [True, True, True, False, False, False]])

    aug.train()
    clips_aug = aug(clips)
    assert clips_aug.shape == clips.shape

    aug.eval()
    assert torch.equal(aug(clips), clips)

    out = vid_enc(clips_aug, mask)
    assert out.shape == (2, 32)
    out.sum().backward()
