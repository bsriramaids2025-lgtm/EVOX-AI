import pytest
import torch

from evox.learning.alignment import (
    CrossModalAlignmentConfig,
    CrossModalAlignmentModel,
    CrossModalRetriever,
    clip_contrastive_loss,
)


def test_cross_modal_alignment_config_yaml() -> None:
    cfg = CrossModalAlignmentConfig.from_yaml("configs/cross_modal_alignment.yaml")
    assert cfg.modalities == ("image", "text")
    assert cfg.shared_dim == 64
    assert cfg.temperature == 0.07


def test_alignment_model_clip_loss_and_retriever() -> None:
    model = CrossModalAlignmentModel({"image": 32, "audio": 16, "text": 64, "video": 32}, shared_dim=24)
    img_f = torch.randn(4, 32, requires_grad=True)
    txt_f = torch.randn(4, 64, requires_grad=True)

    out = model({"image": img_f, "text": txt_f})
    assert out["image"].shape == (4, 24)
    assert torch.allclose(out["image"].norm(dim=-1), torch.ones(4), atol=1e-5)

    loss = clip_contrastive_loss(out["image"], out["text"], model.logit_scale)
    assert torch.isfinite(loss)
    loss.backward()
    assert img_f.grad is not None and txt_f.grad is not None

    retriever = CrossModalRetriever(out["text"], ["id0", "id1", "id2", "id3"])
    top2 = retriever.retrieve(out["image"], top_k=2)
    assert len(top2) == 4 and len(top2[0]) == 2

    metrics = CrossModalRetriever.evaluate_retrieval(out["image"], out["image"])
    assert metrics["recall_at_1"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(1.0)
