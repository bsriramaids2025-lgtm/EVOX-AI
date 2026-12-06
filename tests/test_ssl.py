import pytest
import torch

from evox.encoders.image import ImageEncoder
from evox.learning.ssl import (
    SSLConfig,
    SSLProjectionHead,
    augment_audio_views,
    augment_image_views,
    augment_video_views,
    linear_probe_eval,
    mask_text_tokens,
    nt_xent_loss,
)


def test_ssl_config_yaml() -> None:
    cfg = SSLConfig.from_yaml("configs/ssl.yaml")
    assert cfg.modality == "image"
    assert cfg.method == "simclr"
    assert cfg.temperature == 0.5


def test_augmentations_and_text_masking() -> None:
    img = torch.rand(4, 3, 32, 32)
    iv1, iv2 = augment_image_views(img)
    assert iv1.shape == img.shape and iv2.shape == img.shape

    aud = torch.randn(4, 1, 1600)
    av1, av2 = augment_audio_views(aud)
    assert av1.shape == aud.shape and av2.shape == aud.shape

    vid = torch.rand(2, 4, 3, 32, 32)
    vmask = torch.ones(2, 4, dtype=torch.bool)
    vv1, vv2 = augment_video_views(vid, vmask)
    assert vv1.shape == vid.shape and vv2.shape == vid.shape

    toks = torch.randint(1, 20, (3, 8))
    tmask = torch.ones(3, 8, dtype=torch.bool)
    masked, labels = mask_text_tokens(toks, tmask, mask_token_id=20, mask_prob=0.25)
    assert masked.shape == toks.shape
    assert (labels != -100).any()


def test_nt_xent_loss_and_linear_probe() -> None:
    proj = SSLProjectionHead(16, 32, 16)
    z1 = proj(torch.randn(4, 16))
    z2 = proj(torch.randn(4, 16))
    loss = nt_xent_loss(z1, z2, temperature=0.5)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()

    with pytest.raises(ValueError, match="temperature"):
        nt_xent_loss(z1.detach(), z2.detach(), temperature=0.0)

    enc = ImageEncoder(input_size=(32, 32), channels=(8, 16), feature_dim=16, use_batchnorm=True)
    x_tr = torch.rand(8, 3, 32, 32)
    y_tr = torch.tensor([0, 1] * 4)
    x_te = torch.rand(4, 3, 32, 32)
    y_te = torch.tensor([0, 1, 0, 1])
    metrics = linear_probe_eval(enc, x_tr, y_tr, x_te, y_te, num_classes=2, feature_dim=16, epochs=3)
    assert "accuracy" in metrics
