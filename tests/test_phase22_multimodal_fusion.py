import pytest
import torch

from evox.fusion import (
    AdvancedFusionConfig,
    CrossAttentionFusion,
    GatedMultimodalFusion,
    TransformerMultimodalFusion,
)


def test_advanced_fusion_config_yaml() -> None:
    cfg = AdvancedFusionConfig.from_yaml("configs/advanced_multimodal_fusion.yaml")
    assert cfg.modalities == ("image", "text")
    assert cfg.embedding_dim == 64
    assert cfg.num_heads == 4


@pytest.mark.parametrize(
    "fusion_cls",
    [CrossAttentionFusion, GatedMultimodalFusion, TransformerMultimodalFusion],
)
def test_advanced_fusion_architectures_and_missing_modalities(fusion_cls: type) -> None:
    modalities = ("image", "audio", "text", "video")
    fusion = fusion_cls(modalities=modalities, embedding_dim=16)
    embs = {m: torch.randn(3, 16, requires_grad=True) for m in modalities}
    presence = torch.tensor(
        [
            [True, True, True, True],
            [True, False, True, False],
            [False, False, False, True],
        ]
    )

    out = fusion(embs, presence, modalities)
    assert out.shape == (3, 16)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert all(e.grad is not None for e in embs.values())

    # Verify absent modality does not affect output
    fusion.eval()
    clean_embs = {m: e.detach() for m, e in embs.items()}
    out_clean = fusion(clean_embs, presence, modalities)
    perturbed = dict(clean_embs)
    perturbed["audio"] = clean_embs["audio"].clone()
    perturbed["audio"][1] = 999.0
    out_pert = fusion(perturbed, presence, modalities)
    assert torch.allclose(out_clean[1], out_pert[1], atol=1e-5)

    # All-missing must raise
    with pytest.raises(ValueError, match="at least one present modality"):
        fusion(clean_embs, torch.zeros((3, 4), dtype=torch.bool), modalities)
