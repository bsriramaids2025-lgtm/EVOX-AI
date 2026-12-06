import torch

from evox.encoders.image import AdvancedImageAugmenter, MultiScaleResNetImageEncoder
from evox.learning.ssl import ImageRepresentationConfig, byol_loss


def test_image_representation_config_yaml() -> None:
    cfg = ImageRepresentationConfig.from_yaml("configs/image_representation.yaml")
    assert cfg.encoder == "multiscale_resnet"
    assert cfg.feature_dim == 128
    assert cfg.ssl_method == "simclr"


def test_multiscale_resnet_and_augmenter() -> None:
    enc = MultiScaleResNetImageEncoder(input_size=(32, 32), channels=(16, 32, 64), feature_dim=64)
    aug = AdvancedImageAugmenter(size=(32, 32))
    x = torch.rand(4, 3, 32, 32)

    aug.train()
    x_tr = aug(x)
    assert x_tr.shape == (4, 3, 32, 32)

    aug.eval()
    x_ev = aug(x)
    assert x_ev.shape == (4, 3, 32, 32)

    out = enc(x_tr)
    assert out.shape == (4, 64)
    out.sum().backward()


def test_byol_loss_forward_backward() -> None:
    p = torch.randn(4, 32, requires_grad=True)
    z = torch.randn(4, 32)
    loss = byol_loss(p, z)
    assert torch.isfinite(loss)
    loss.backward()
    assert p.grad is not None
