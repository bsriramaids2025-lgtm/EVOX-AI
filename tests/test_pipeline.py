from pathlib import Path
import pickle

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.io import wavfile

from evox.data import (
    MultimodalSample,
    PipelineConfig,
    PipelineError,
    PipelineSample,
    UnifiedDataPipeline,
    multimodal_collate,
)
from evox.utils.config import ConfigError


def _pipeline(**kwargs) -> UnifiedDataPipeline:
    settings = {"image": {"size": [4, 4]}, "video": {"size": [4, 4], "num_frames": 3}}
    settings.update(kwargs)
    return UnifiedDataPipeline(settings)


def _sample(sample_id: str, modality: str, value, **kwargs) -> PipelineSample:
    return PipelineSample(
        sample_id=sample_id,
        dataset_name="fixture",
        task_name="classification",
        modalities={modality: value},
        **kwargs,
    )


def test_config_yaml_and_rejects_invalid_values(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text("pipeline:\n  batching:\n    batch_size: 2\n", encoding="utf-8")
    pipeline = UnifiedDataPipeline.from_yaml(config_path)
    assert pipeline.config.batch_size == 2
    with pytest.raises(ConfigError, match="batch_size"):
        PipelineConfig.from_dict({"batching": {"batch_size": True}})
    with pytest.raises(PipelineError, match="audio_sample_rate"):
        PipelineConfig(audio_sample_rate=0)
    with pytest.raises(PipelineError, match="image_size"):
        PipelineConfig(image_size=(4,))


def test_text_tokens_are_stable_lowercased_truncated_and_padded() -> None:
    pipe = _pipeline(text={"max_length": 2, "lowercase": True, "vocab_size": 64})
    dataset = pipe.build_dataset(
        [_sample("a", "text", "Hello WORLD extra", label=1), _sample("b", "text", "hello world", label=1)],
        root_dir=".",
    )
    first, second = dataset[0], dataset[1]
    assert first.modalities["text"].dtype == torch.int64
    assert first.modalities["text"].shape == (2,)
    assert torch.equal(first.modalities["text"], second.modalities["text"])
    batch = multimodal_collate([first, second])
    assert batch["modalities"]["text"].shape == (2, 2)
    assert batch["masks"]["text"].dtype == torch.bool
    assert batch["masks"]["text"].all()
    assert batch["labels"].tolist() == [1, 1]
    with pytest.raises(PipelineError, match="non-empty"):
        _pipeline().build_dataset([_sample("empty", "text", "   ")], root_dir=".")[0]


def test_in_memory_samples_need_no_root_but_legacy_samples_need_dataset_identity() -> None:
    in_memory = [_sample("x", "text", "words", label=0)]
    assert _pipeline().build_dataset(in_memory)[0].dataset_name == "fixture"
    unidentified = MultimodalSample("legacy", "text", text="words", label=0)
    with pytest.raises(PipelineError, match="requires source"):
        _pipeline().build_dataset([unidentified], root_dir=".")[0]


def test_image_file_is_rgb_resized_normalized_and_loaded_lazily(tmp_path: Path) -> None:
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((2, 3), 255, dtype=np.uint8), mode="L").save(path)
    sample = MultimodalSample("img", "image", data_ref="gray.png", label=2, source="fixture")
    ds = _pipeline(image={"size": [4, 5], "mean": [0.5] * 3, "std": [0.5] * 3}).build_dataset(
        [sample], root_dir=tmp_path
    )
    assert isinstance(ds.samples[0], MultimodalSample)  # no eager file decoding
    item = ds[0]
    image = item.modalities["image"]
    assert image.shape == (3, 4, 5)
    assert image.dtype == torch.float32
    assert torch.allclose(image, torch.ones_like(image))


def test_cifar_python_batch_sample_uses_phase05_indexed_image_loader(tmp_path: Path) -> None:
    row = np.zeros((1, 3072), dtype=np.uint8)
    row[0, :1024], row[0, 1024:2048], row[0, 2048:] = 10, 20, 30
    (tmp_path / "data_batch_1").write_bytes(pickle.dumps({b"data": row, b"labels": [3]}))
    sample = MultimodalSample(
        "cifar10:data_batch_1:0",
        "image",
        data_ref="data_batch_1",
        label=3,
        source="cifar10",
        metadata={"dataset_format": "cifar10_python_pickle", "batch_index": 0},
    )
    item = _pipeline().build_dataset([sample], root_dir=tmp_path)[0]
    pixel = item.modalities["image"][:, 0, 0]
    assert pixel.tolist() == pytest.approx([10 / 255, 20 / 255, 30 / 255])
    assert item.label == 3 and item.dataset_name == "cifar10"


def test_audio_resamples_channels_and_pads_variable_lengths() -> None:
    pipe = _pipeline(audio={"sample_rate": 16_000, "channels": "mono"})
    samples = [
        _sample("a", "audio", torch.ones(2, 80), label=0, metadata={"sample_rate": 8_000}),
        _sample("b", "audio", torch.ones(1, 160), label=0, metadata={"sample_rate": 16_000}),
    ]
    ds = pipe.build_dataset(samples, root_dir=".")
    a, b = ds[0].modalities["audio"], ds[1].modalities["audio"]
    assert a.shape == (1, 160) and b.shape == (1, 160)
    assert a.dtype == torch.float32
    capped = _pipeline(
        audio={
            "sample_rate": 16_000,
            "max_duration_seconds": 0.005,
            "channels": "mono",
        }
    ).build_dataset(
        [
            _sample(
                "cap",
                "audio",
                torch.ones(2, 160),
                label=0,
                metadata={"sample_rate": 16_000},
            )
        ],
        root_dir=".",
    )[0]
    assert capped.modalities["audio"].shape == (1, 80)
    short = _sample(
        "short", "audio", torch.ones(1, 40), label=0, metadata={"sample_rate": 16_000}
    )
    variable_ds = _pipeline().build_dataset([samples[1], short], root_dir=".")
    batch = multimodal_collate([variable_ds[0], variable_ds[1]])
    assert batch["modalities"]["audio"].shape == (2, 1, 160)
    assert batch["masks"]["audio"].sum(dim=1).tolist() == [160, 40]


def test_audio_requires_sample_rate_when_resampling_direct_tensor() -> None:
    sample = _sample("a", "audio", torch.ones(1, 20))
    ds = _pipeline(audio={"sample_rate": 16_000}).build_dataset([sample], root_dir=".")
    with pytest.raises(PipelineError, match="sample rate"):
        ds[0]


def test_audio_batch_rejects_mixed_known_rates_without_resampling() -> None:
    samples = [
        _sample("a", "audio", torch.ones(1, 10), label=0, metadata={"sample_rate": 8_000}),
        _sample("b", "audio", torch.ones(1, 10), label=0, metadata={"sample_rate": 16_000}),
    ]
    ds = _pipeline().build_dataset(samples)
    with pytest.raises(PipelineError, match="sample rates must match"):
        multimodal_collate([ds[0], ds[1]])


def test_video_preprocessing_and_frame_mask() -> None:
    frames = torch.full((2, 3, 2, 2), 255, dtype=torch.uint8)
    ds = _pipeline().build_dataset([_sample("v", "video", frames, label="action")], root_dir=".")
    item = ds[0]
    assert item.modalities["video"].shape == (2, 3, 4, 4)
    assert item.modalities["video"].dtype == torch.float32
    batch = multimodal_collate([item])
    assert batch["masks"]["video"].tolist() == [[True, True]]
    assert batch["labels"] == ["action"]


def test_collate_pads_missing_modalities_preserves_metadata_and_rejects_policy() -> None:
    img = _sample("i", "image", torch.ones(3, 4, 4), label=1, group_id="g1", metadata={"k": "v"})
    txt = _sample("t", "text", torch.tensor([3, 4]), label=1, group_id="g2")
    batch = multimodal_collate([img, txt])
    assert batch["modality_presence"]["image"].tolist() == [True, False]
    assert batch["modality_presence"]["text"].tolist() == [False, True]
    assert torch.equal(batch["modalities"]["image"][1], torch.zeros(3, 4, 4))
    assert batch["masks"]["text"].tolist() == [[False, False], [True, True]]
    assert batch["group_ids"] == ["g1", "g2"]
    assert batch["metadata"][0] == {"k": "v"}
    with pytest.raises(PipelineError, match="missing"):
        multimodal_collate([img, txt], missing_policy="reject")


def test_collate_rejects_mixed_tasks_and_incompatible_shapes() -> None:
    image_a = _sample("a", "image", torch.ones(3, 4, 4))
    image_b = _sample("b", "image", torch.ones(3, 5, 4))
    with pytest.raises(PipelineError, match="shapes"):
        multimodal_collate([image_a, image_b])
    other = PipelineSample("c", "fixture", "other_task", {"image": torch.ones(3, 4, 4)})
    with pytest.raises(PipelineError, match="mix datasets or task"):
        multimodal_collate([image_a, other])
    with pytest.raises(PipelineError, match="mix integer and string labels"):
        multimodal_collate([_sample("int", "image", torch.ones(3, 4, 4), label=1),
                            _sample("str", "image", torch.ones(3, 4, 4), label="one")])


def test_dataloader_shuffle_is_repeatable_and_cpu_only() -> None:
    samples = [_sample(str(i), "text", f"sample {i}", label=i % 2) for i in range(20)]
    pipe = _pipeline(batching={"batch_size": 4, "shuffle": True, "seed": 17})
    def order():
        return [sample_id for batch in pipe.build_dataloader(samples, root_dir=".") for sample_id in batch["sample_ids"]]
    assert order() == order()
    batch = next(iter(pipe.build_dataloader(samples, root_dir=".")))
    assert batch["modalities"]["text"].device.type == "cpu"


def test_windows_spawn_worker_uses_pickle_safe_pipeline(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    wavfile.write(path, 8_000, np.arange(80, dtype=np.int16))
    samples = [MultimodalSample(f"a{i}", "audio", data_ref="a.wav", label=0, source="fixture") for i in range(2)]
    pipe = _pipeline(batching={"batch_size": 2, "num_workers": 1, "shuffle": False})
    batch = next(iter(pipe.build_dataloader(samples, root_dir=tmp_path)))
    assert batch["modalities"]["audio"].shape == (2, 1, 80)


def test_missing_or_corrupt_file_fails_when_sample_is_loaded(tmp_path: Path) -> None:
    from evox.data.loaders.image import ImageLoadError

    sample = MultimodalSample("bad", "image", data_ref="absent.png", source="fixture")
    ds = _pipeline().build_dataset([sample], root_dir=tmp_path)
    with pytest.raises(ImageLoadError, match="not found"):
        ds[0]
    (tmp_path / "corrupt.png").write_bytes(b"not an image")
    corrupt = MultimodalSample("corrupt", "image", data_ref="corrupt.png", source="fixture")
    with pytest.raises(ImageLoadError, match="Failed to load"):
        _pipeline().build_dataset([corrupt], root_dir=tmp_path)[0]
