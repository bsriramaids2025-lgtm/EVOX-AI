import pytest
import torch

from evox.fusion import (
    LateFusionHead,
    NormalizedConcatFusion,
    WeightedFusion,
)


@pytest.mark.parametrize("fusion_cls", [NormalizedConcatFusion, WeightedFusion])
def test_fusion_strategies_forward_backward_and_missing_modality(fusion_cls: type) -> None:
    fusion = fusion_cls(modalities=("image", "text"), embedding_dim=16)
    img = torch.randn(3, 16, requires_grad=True)
    txt = torch.randn(3, 16, requires_grad=True)
    presence = torch.tensor([[True, True], [True, False], [False, True]])

    out = fusion({"image": img, "text": txt}, presence, ("image", "text"))
    assert out.shape == (3, 16)
    out.sum().backward()
    assert img.grad is not None and txt.grad is not None

    # Verify absent modality does not affect output
    fusion.eval()
    out_eval = fusion({"image": img.detach(), "text": txt.detach()}, presence, ("image", "text"))
    txt_perturbed = txt.detach().clone()
    txt_perturbed[1] = 999.0
    out_perturbed = fusion({"image": img.detach(), "text": txt_perturbed}, presence, ("image", "text"))
    assert torch.allclose(out_eval[1], out_perturbed[1])

    # Both missing must raise
    with pytest.raises(ValueError, match="at least one present modality"):
        fusion({"image": img.detach(), "text": txt.detach()}, torch.zeros((3, 2), dtype=torch.bool), ("image", "text"))


def test_late_fusion_head_masking() -> None:
    head = LateFusionHead(modalities=("image", "text"), num_classes=4)
    li = torch.randn(2, 4, requires_grad=True)
    lt = torch.randn(2, 4, requires_grad=True)
    presence = torch.tensor([[True, True], [True, False]])

    out = head({"image": li, "text": lt}, presence)
    assert out.shape == (2, 4)
    out.sum().backward()

    lt_perturbed = lt.detach().clone()
    lt_perturbed[1] = 999.0
    out_p = head({"image": li.detach(), "text": lt_perturbed}, presence)
    assert torch.allclose(out[1].detach(), out_p[1])
