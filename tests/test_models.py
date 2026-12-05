from itertools import combinations

import pytest
import torch

from evox.data import PipelineSample, UnifiedDataPipeline
from evox.encoders import AudioEncoder, ImageEncoder, TextEncoder, VideoEncoder
from evox.fusion import ConcatenationFusion, MaskedMeanFusion
from evox.models import ModelConfig, ModelConfigError, MultimodalModel


def tiny_config(**updates) -> dict:
    config = {
        "embedding_dim": 12,
        "dropout": 0.0,
        "normalization": "layernorm",
        "modalities": ["image", "audio", "text", "video"],
        "fusion": {"strategy": "concat"},
        "image": {"input_channels": 3, "input_size": [8, 8], "channels": [4, 8], "feature_dim": 6},
        "audio": {"input_channels": 1, "channels": [4, 8], "feature_dim": 6},
        "text": {
            "vocab_size": 64,
            "embedding_dim": 8,
            "feature_dim": 6,
            "max_length": 8,
            "num_heads": 2,
            "num_layers": 1,
            "feedforward_dim": 16,
            "pad_token_id": 0,
        },
        "video": {"input_channels": 3, "input_size": [8, 8], "channels": [4, 8], "feature_dim": 6},
    }
    config.update(updates)
    return config


def make_sample(sample_id: str, modalities: dict, label: int = 0) -> PipelineSample:
    return PipelineSample(
        sample_id=sample_id,
        dataset_name="synthetic",
        task_name="classification",
        modalities=modalities,
        label=label,
    )


def test_independent_encoders_validate_shapes_and_return_features() -> None:
    image = ImageEncoder(input_size=(8, 8), channels=(4,), feature_dim=7)
    audio = AudioEncoder(channels=(4,), feature_dim=7)
    text = TextEncoder(vocab_size=32, embedding_dim=8, feature_dim=7, max_length=6, num_heads=2, num_layers=1)
    frame_encoder = ImageEncoder(input_size=(8, 8), channels=(4,), feature_dim=7)
    video = VideoEncoder(frame_encoder)

    assert image(torch.rand(2, 3, 8, 8)).shape == (2, 7)
    assert audio(torch.rand(2, 1, 33), torch.tensor([[1] * 33, [1] * 20 + [0] * 13], dtype=torch.bool)).shape == (2, 7)
    assert text(torch.tensor([[1, 2, 0], [3, 4, 5]]), torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)).shape == (2, 7)
    assert video(torch.rand(2, 3, 3, 8, 8), torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)).shape == (2, 7)
    with pytest.raises(ValueError, match="image size"):
        image(torch.rand(1, 3, 7, 8))
    with pytest.raises(ValueError, match="dtype"):
        image(torch.ones(1, 3, 8, 8, dtype=torch.uint8))
    with pytest.raises(ValueError, match="at least one valid sample"):
        audio(torch.rand(1, 1, 5), torch.zeros(1, 5, dtype=torch.bool))
    with pytest.raises(ValueError, match="attention_mask"):
        audio(torch.rand(1, 1, 5), torch.ones(1, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="at least one valid token"):
        text(torch.tensor([[0, 0]]), torch.zeros(1, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="at least one valid frame"):
        video(torch.rand(1, 2, 3, 8, 8), torch.zeros(1, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="frame_mask"):
        video(torch.rand(1, 2, 3, 8, 8), torch.ones(1, 1, dtype=torch.bool))


def test_audio_padding_is_masked_from_features() -> None:
    torch.manual_seed(9)
    encoder = AudioEncoder(channels=(4, 8), feature_dim=6).eval()
    valid = torch.randn(1, 1, 37)
    alone = encoder(valid, torch.ones(1, 37, dtype=torch.bool))
    padded = torch.cat([valid, torch.full((1, 1, 20), 100.0)], dim=-1)
    mask = torch.tensor([[True] * 37 + [False] * 20])
    together = encoder(padded, mask)
    assert torch.allclose(alone, together, atol=1e-6)


def test_text_padding_is_masked_from_features() -> None:
    torch.manual_seed(3)
    encoder = TextEncoder(vocab_size=64, embedding_dim=8, feature_dim=6, max_length=8,
                          num_heads=2, num_layers=1, dropout=0.0).eval()
    alone = encoder(torch.tensor([[5, 7, 9]]), torch.ones(1, 3, dtype=torch.bool))
    padded = encoder(torch.tensor([[5, 7, 9, 0, 0]]), torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool))
    assert torch.allclose(alone, padded, atol=1e-6)


def test_video_ignores_invalid_frames_and_aggregates_valid_frames() -> None:
    torch.manual_seed(4)
    encoder = VideoEncoder(ImageEncoder(input_size=(8, 8), channels=(4,), feature_dim=6)).eval()
    frames = torch.rand(1, 3, 3, 8, 8)
    mask = torch.tensor([[True, False, True]])
    output = encoder(frames, mask)
    changed_invalid = frames.clone()
    changed_invalid[:, 1] = float("nan")
    assert torch.allclose(output, encoder(changed_invalid, mask), atol=1e-6)


@pytest.mark.parametrize("strategy", ["concat", "masked_mean"])
def test_fusion_strategies_validate_and_return_shared_dimension(strategy: str) -> None:
    names = ("image", "text")
    embeddings = {name: torch.rand(2, 5) for name in names}
    presence = torch.tensor([[True, False], [True, True]])
    fusion = (
        ConcatenationFusion(names, 5, dropout=0, normalization="none")
        if strategy == "concat"
        else MaskedMeanFusion(names, 5, normalization="none")
    )
    result = fusion(embeddings, presence, names)
    assert result.shape == (2, 5)
    assert torch.isfinite(result).all()
    changed_text = embeddings["text"].clone()
    changed_text[0] = float("nan")
    changed_missing = {**embeddings, "text": changed_text}
    assert torch.equal(result[0], fusion(changed_missing, presence, names)[0])
    if isinstance(fusion, MaskedMeanFusion):
        assert torch.equal(result[0], embeddings["image"][0])


def test_model_config_yaml_and_invalid_dimensions() -> None:
    config = ModelConfig.from_yaml("configs/model.yaml")
    assert config.embedding_dim == 128
    with pytest.raises(ModelConfigError, match="divisible"):
        ModelConfig.from_dict({"text": {"embedding_dim": 7, "num_heads": 2}})
    with pytest.raises(ModelConfigError, match="fusion"):
        ModelConfig.from_dict({"fusion": {"strategy": "unknown"}})
    with pytest.raises(ModelConfigError, match="text_pad_token_id"):
        ModelConfig.from_dict({"text": {"pad_token_id": True}})


def test_phase06_to_phase07_all_modalities_and_all_presence_combinations() -> None:
    names = ("image", "audio", "text", "video")
    examples = []
    combination_id = 0
    for count in range(1, len(names) + 1):
        for combination in combinations(names, count):
            values = {}
            if "image" in combination:
                values["image"] = torch.randint(0, 256, (3, 9, 7), dtype=torch.uint8)
            if "audio" in combination:
                values["audio"] = torch.randn(1, 40 + combination_id)
            if "text" in combination:
                values["text"] = f"sample {combination_id}"
            if "video" in combination:
                values["video"] = torch.randint(0, 256, (2 + combination_id % 2, 3, 9, 7), dtype=torch.uint8)
            examples.append(make_sample(str(combination_id), values))
            combination_id += 1

    data_pipeline = UnifiedDataPipeline(
        {
            "image": {"size": [8, 8]},
            "video": {"size": [8, 8], "num_frames": 3},
            "text": {"max_length": 8, "vocab_size": 64},
            "batching": {"batch_size": len(examples), "shuffle": False},
        }
    )
    phase06_batch = next(iter(data_pipeline.build_dataloader(examples)))
    model = MultimodalModel(ModelConfig.from_dict(tiny_config())).eval()
    output = model(phase06_batch)

    assert output.fused_embedding.shape == (15, 12)
    assert output.modality_presence.shape == (15, 4)
    assert output.modality_presence.any(dim=1).all()
    for modality in names:
        expected_count = int(output.modality_presence[:, names.index(modality)].sum())
        assert output.modality_embeddings[modality].shape[0] == expected_count
        assert output.projected_embeddings[modality].shape == (expected_count, 12)
        assert output.modality_indices[modality].numel() == expected_count
    assert torch.isfinite(output.fused_embedding).all()
    output.fused_embedding.square().mean().backward()
    for modality in names:
        assert any(parameter.grad is not None for parameter in model.encoders[modality].parameters())


def test_absent_values_do_not_affect_fusion_and_empty_sample_is_rejected() -> None:
    torch.manual_seed(2)
    config = ModelConfig.from_dict(tiny_config())
    model = MultimodalModel(config).eval()
    image = torch.rand(1, 3, 8, 8)
    base = {
        "modalities": {"image": image, "audio": torch.zeros(1, 1, 12)},
        "masks": {},
        "modality_presence": {"image": torch.tensor([True]), "audio": torch.tensor([False])},
    }
    changed = {
        **base,
        "modalities": {"image": image, "audio": torch.full((1, 1, 12), float("nan"))},
    }
    assert torch.allclose(model(base).fused_embedding, model(changed).fused_embedding)
    empty = {**base, "modality_presence": {"image": torch.tensor([False]), "audio": torch.tensor([False])}}
    with pytest.raises(ValueError, match="at least one available"):
        model(empty)


def test_batch_one_backward_eval_determinism_initialization_and_cpu() -> None:
    torch.manual_seed(11)
    model = MultimodalModel(ModelConfig.from_dict(tiny_config(modalities=["image"]))).cpu()
    batch = {
        "modalities": {"image": torch.rand(1, 3, 8, 8)},
        "masks": {},
        "modality_presence": {"image": torch.tensor([True])},
    }
    model.eval()
    first = model(batch).fused_embedding
    second = model(batch).fused_embedding
    assert first.shape == (1, 12) and torch.equal(first, second)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    model.train()
    model(batch).fused_embedding.sum().backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_forward_when_available() -> None:
    model = MultimodalModel(ModelConfig.from_dict(tiny_config(modalities=["image"]))).cuda().eval()
    batch = {
        "modalities": {"image": torch.rand(2, 3, 8, 8, device="cuda")},
        "masks": {},
        "modality_presence": {"image": torch.tensor([True, True])},
    }
    output = model(batch)
    assert output.fused_embedding.device.type == "cuda"
