"""Phase 32 tests for MultimodalReasoningEngine and cross-modal intelligence."""

from __future__ import annotations

import pytest
import torch

from evox.learning.alignment import CrossModalRetriever, clip_contrastive_loss
from evox.learning.reasoning import MultimodalReasoningEngine


def test_multimodal_reasoning_embeddings_and_consistency() -> None:
    torch.manual_seed(0)
    engine = MultimodalReasoningEngine(
        input_dims={"image": 128, "text": 256, "audio": 64},
        shared_dim=64,
        num_classes=5,
        num_heads=4,
    ).eval()

    feats = {
        "image": torch.randn(4, 128),
        "text": torch.randn(4, 256),
        "audio": torch.randn(4, 64),
    }
    out = engine.reason(feats)
    assert set(out["shared_embeddings"].keys()) == {"image", "text", "audio"}
    assert out["fused_embedding"].shape == (4, 64)
    assert out["predicted_class"].shape == (4,)
    assert out["confidence"].shape == (4,)
    assert out["missing_modalities"] == []
    assert "image-text" in out["pairwise_similarity"]
    assert -1.0 <= out["cross_modal_consistency"] <= 1.0


def test_missing_modality_handling() -> None:
    torch.manual_seed(1)
    engine = MultimodalReasoningEngine(
        input_dims={"image": 128, "text": 256, "video": 128},
        shared_dim=64,
        num_classes=3,
        num_heads=4,
    ).eval()

    out_img = engine.reason({"image": torch.randn(2, 128)})
    assert out_img["available_modalities"] == ["image"]
    assert out_img["missing_modalities"] == ["text", "video"]
    assert out_img["fused_embedding"].shape == (2, 64)
    assert out_img["cross_modal_consistency"] == 1.0


def test_invalid_inputs_raise_value_or_key_error() -> None:
    engine = MultimodalReasoningEngine(input_dims={"image": 128, "text": 256}, shared_dim=64)
    with pytest.raises(ValueError):
        engine.reason({})
    with pytest.raises(KeyError):
        engine.reason({"audio": torch.randn(2, 64)})
    with pytest.raises(ValueError):
        engine.reason({"image": torch.tensor([[float("nan")] * 128])})


def test_contrastive_alignment_and_retrieval() -> None:
    torch.manual_seed(2)
    emb_a = torch.randn(8, 32)
    emb_b = emb_a + 0.01 * torch.randn(8, 32)
    loss = clip_contrastive_loss(emb_a, emb_b)
    assert torch.isfinite(loss)

    metrics = CrossModalRetriever.evaluate_retrieval(emb_a, emb_b)
    assert metrics["recall_at_1"] == 1.0
    assert metrics["recall_at_5"] == 1.0
