from pathlib import Path

import pytest
import torch

from evox.data import PipelineSample, UnifiedDataPipeline
from evox.models import ModelConfig
from evox.training import (
    CheckpointError,
    CheckpointManager,
    ClassificationTaskModel,
    TrainingConfig,
    TrainingConfigError,
    TrainingEngine,
    build_task_model,
    build_training_dataloader,
)


def training_dict(tmp_path: Path, modality: str = "image", **overrides) -> dict:
    model = {
        "embedding_dim": 8,
        "dropout": 0.0,
        "normalization": "layernorm",
        "modalities": [modality],
        "fusion": {"strategy": "concat"},
        "image": {"input_channels": 3, "input_size": [4, 4], "channels": [4], "feature_dim": 6},
        "audio": {"input_channels": 1, "channels": [4], "feature_dim": 6},
        "text": {
            "vocab_size": 32,
            "embedding_dim": 8,
            "feature_dim": 6,
            "max_length": 6,
            "num_heads": 2,
            "num_layers": 1,
            "feedforward_dim": 16,
            "pad_token_id": 0,
        },
        "video": {"input_channels": 3, "input_size": [4, 4], "channels": [4], "feature_dim": 6},
    }
    config = {
        "dataset_name": "toy",
        "task_name": f"toy_{modality}_classification",
        "target_source": modality,
        "num_classes": 2,
        "epochs": 2,
        "batch_size": 4,
        "optimizer": {"name": "adam", "learning_rate": 0.02, "weight_decay": 0.0},
        "scheduler": {"name": "step", "step_size": 1, "gamma": 0.5},
        "mixed_precision": True,
        "checkpoint_dir": str(tmp_path),
        "seed": 21,
        "device": "cpu",
        "model": model,
    }
    config.update(overrides)
    return config


def samples_for(modality: str, *, split: str, prefix: str = "s", count: int = 8) -> list[PipelineSample]:
    samples = []
    for index in range(count):
        label = index % 2
        if modality == "image":
            value = torch.full((3, 4, 4), float(label), dtype=torch.float32)
        elif modality == "audio":
            value = torch.full((1, 24 + index), float(label * 2 - 1))
        elif modality == "text":
            value = "bright signal" if label else "dark quiet"
        else:
            value = torch.full((1 + index % 2, 3, 4, 4), 255 * label, dtype=torch.uint8)
        samples.append(
            PipelineSample(
                sample_id=f"{prefix}-{index}",
                dataset_name="toy",
                task_name=f"toy_{modality}_classification",
                modalities={modality: value},
                label=label,
                split=split,
            )
        )
    return samples


def make_loaders(config: TrainingConfig, modality: str = "image", *, count: int = 8):
    pipeline = UnifiedDataPipeline(
        {
            "image": {"size": [4, 4]},
            "video": {"size": [4, 4], "num_frames": 2},
            "text": {"vocab_size": 32, "max_length": 6},
            "batching": {"batch_size": config.batch_size, "shuffle": False},
        }
    )
    train = build_training_dataloader(
        samples_for(modality, split="train", prefix="train", count=count),
        pipeline,
        config,
        split="train",
        training=True,
    )
    validation = build_training_dataloader(
        samples_for(modality, split="val", prefix="val", count=4),
        pipeline,
        config,
        split="val",
        training=False,
    )
    return train, validation


def test_training_config_yaml_and_validation(tmp_path: Path) -> None:
    config = TrainingConfig.from_yaml("configs/training.yaml")
    assert config.dataset_name == "cifar10"
    assert config.model.modalities == ("image",)
    with pytest.raises(TrainingConfigError, match="learning_rate"):
        TrainingConfig.from_dict(
            training_dict(tmp_path, optimizer={"name": "adamw", "learning_rate": -1})
        )
    with pytest.raises(TrainingConfigError, match="class_to_index"):
        TrainingConfig.from_dict(training_dict(tmp_path, class_to_index={"cat": 0}))
    with pytest.raises(TrainingConfigError, match="aligned_multimodal"):
        TrainingConfig.from_dict(
            training_dict(
                tmp_path,
                target_source="fused",
                aligned_multimodal=False,
                model={**training_dict(tmp_path)["model"], "modalities": ["image", "audio"]},
            )
        )


@pytest.mark.parametrize("modality", ["image", "audio", "text", "video"])
def test_independent_modality_one_epoch_cpu_training(tmp_path: Path, modality: str) -> None:
    config = TrainingConfig.from_dict(training_dict(tmp_path / modality, modality))
    train_loader, validation_loader = make_loaders(config, modality)
    task_model = build_task_model(config)
    before = next(task_model.parameters()).detach().clone()
    engine = TrainingEngine(config, task_model)
    assert engine.amp_enabled is False  # requested AMP falls back to full precision on CPU
    history = engine.fit(train_loader, validation_loader, max_epochs=1)
    assert len(history.records) == 1
    assert history.records[0].train["loss"] >= 0
    assert history.records[0].validation is not None
    assert 0 <= history.records[0].validation["accuracy"] <= 1
    assert not torch.equal(before, next(task_model.parameters()).detach())
    assert (Path(config.checkpoint_dir) / "latest.json").is_file()
    assert (Path(config.checkpoint_dir) / "best.json").is_file()
    assert (Path(config.checkpoint_dir) / "history.json").is_file()


def test_controlled_toy_problem_reduces_validation_loss(tmp_path: Path) -> None:
    config = TrainingConfig.from_dict(
        training_dict(
            tmp_path,
            epochs=8,
            learning_rate=0.03,
            scheduler="none",
            mixed_precision=False,
            model={
                **training_dict(tmp_path)["model"],
                "dropout": 0.0,
                "normalization": "none",
            },
        )
    )
    train_loader, validation_loader = make_loaders(config, "image", count=24)
    engine = TrainingEngine(config, build_task_model(config))
    initial = engine.validate(validation_loader)["loss"]
    history = engine.fit(train_loader, validation_loader)
    assert history.records[-1].validation["loss"] < initial


def test_scheduler_checkpoint_resume_restores_training_and_loader_rng(tmp_path: Path) -> None:
    config = TrainingConfig.from_dict(training_dict(tmp_path))
    train_a, val_a = make_loaders(config)
    full = TrainingEngine(config, build_task_model(config))
    full.fit(train_a, val_a)
    full_weights = {key: value.clone() for key, value in full.model.state_dict().items()}

    split_dir = tmp_path / "resumed"
    split_config = TrainingConfig.from_dict(training_dict(split_dir))
    train_b, val_b = make_loaders(split_config)
    first = TrainingEngine(split_config, build_task_model(split_config))
    first.fit(train_b, val_b, max_epochs=1)
    assert first.optimizer.param_groups[0]["lr"] == pytest.approx(0.01)

    train_c, val_c = make_loaders(split_config)
    resumed = TrainingEngine(split_config, build_task_model(split_config))
    assert resumed.resume("latest") == 2
    resumed.fit(train_c, val_c)
    for key, value in resumed.model.state_dict().items():
        assert torch.allclose(value, full_weights[key], atol=1e-6)
    assert [record.epoch for record in resumed.history.records] == [1, 2]
    assert resumed.best_validation_metric is not None


def test_checkpoint_model_only_and_no_silent_overwrite(tmp_path: Path) -> None:
    config = TrainingConfig.from_dict(training_dict(tmp_path))
    task_model = build_task_model(config)
    manager = CheckpointManager(tmp_path / "weights")
    weights_path = manager.save_model_only(task_model, "model.pt")
    clone = build_task_model(config)
    manager.load_model(clone, weights_path)
    for left, right in zip(task_model.parameters(), clone.parameters(), strict=True):
        assert torch.equal(left, right)
    with pytest.raises(FileExistsError, match="exists"):
        manager.save_model_only(clone, "model.pt")
    state = {
        "kind": "training",
        "epoch": 1,
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "training_config": {},
        "history": {"records": []},
        "rng_state": {},
    }
    manager.save_training_state(state)
    with pytest.raises(FileExistsError, match="will not be overwritten"):
        manager.save_training_state(state)


def test_string_label_mapping_and_invalid_labels(tmp_path: Path) -> None:
    raw = training_dict(
        tmp_path,
        class_to_index={"negative": 0, "positive": 1},
    )
    config = TrainingConfig.from_dict(raw)
    model = build_task_model(config)
    engine = TrainingEngine(config, model)
    pipeline = UnifiedDataPipeline({"image": {"size": [4, 4]}})
    item = PipelineSample(
        "named",
        "toy",
        "toy_image_classification",
        {"image": torch.zeros(3, 4, 4)},
        label="positive",
        split="train",
    )
    loader = build_training_dataloader([item], pipeline, config, split="train", training=True)
    assert engine.train_epoch(loader)["loss"] >= 0
    bad = PipelineSample(
        "unknown",
        "toy",
        "toy_image_classification",
        {"image": torch.zeros(3, 4, 4)},
        label="other",
        split="train",
    )
    bad_loader = build_training_dataloader([bad], pipeline, config, split="train", training=True)
    with pytest.raises(ValueError, match="missing from class_to_index"):
        engine.train_epoch(bad_loader)


def test_validation_never_updates_parameters_and_detects_train_leakage(tmp_path: Path) -> None:
    config = TrainingConfig.from_dict(training_dict(tmp_path))
    pipeline = UnifiedDataPipeline({"image": {"size": [4, 4]}})
    train_sample = samples_for("image", split="train", prefix="same", count=1)[0]
    train_loader = build_training_dataloader([train_sample], pipeline, config, split="train", training=True)
    engine = TrainingEngine(config, build_task_model(config))
    engine.train_epoch(train_loader)
    before = {key: value.clone() for key, value in engine.model.state_dict().items()}
    overlapping = build_training_dataloader(
        [train_sample], pipeline, config, split="val", training=False
    )
    with pytest.raises(ValueError, match="overlaps training sample IDs"):
        engine.validate(overlapping)
    for key, value in engine.model.state_dict().items():
        assert torch.equal(value, before[key])


def test_test_partition_cannot_overlap_validation_ids(tmp_path: Path) -> None:
    config = TrainingConfig.from_dict(training_dict(tmp_path))
    pipeline = UnifiedDataPipeline({"image": {"size": [4, 4]}})
    engine = TrainingEngine(config, build_task_model(config))
    validation_sample = samples_for("image", split="val", prefix="heldout", count=1)[0]
    validation_loader = build_training_dataloader(
        [validation_sample], pipeline, config, split="val", training=False
    )
    engine.validate(validation_loader)
    test_sample = PipelineSample(
        sample_id=validation_sample.sample_id,
        dataset_name="toy",
        task_name="toy_image_classification",
        modalities=validation_sample.modalities,
        label=validation_sample.label,
        split="test",
    )
    test_loader = build_training_dataloader(
        [test_sample], pipeline, config, split="test", training=False
    )
    with pytest.raises(ValueError, match="overlaps training or validation"):
        engine.evaluate(test_loader)


def test_corrupt_checkpoint_has_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    path.write_bytes(b"not a torch checkpoint")
    with pytest.raises(CheckpointError, match="Cannot load checkpoint"):
        CheckpointManager(tmp_path).load(path)


def test_backbone_keeps_float32_feature_contract_under_autocast(tmp_path: Path) -> None:
    config = TrainingConfig.from_dict(training_dict(tmp_path, mixed_precision=False))
    model = build_task_model(config).eval()
    batch = next(iter(make_loaders(config)[0]))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = model.backbone(batch)
    assert output.fused_embedding.dtype == torch.float32
    assert output.projected_embeddings["image"].dtype == torch.float32
    assert torch.isfinite(output.fused_embedding).all()


def test_fused_training_requires_runtime_alignment_provenance(tmp_path: Path) -> None:
    raw = training_dict(
        tmp_path,
        target_source="fused",
        aligned_multimodal=True,
        model={
            **training_dict(tmp_path)["model"],
            "modalities": ["image", "audio"],
        },
    )
    config = TrainingConfig.from_dict(raw)
    model = build_task_model(config)
    engine = TrainingEngine(config, model)
    pipeline = UnifiedDataPipeline({"image": {"size": [4, 4]}})
    unverified = PipelineSample(
        "pair-1", "toy", "toy_image_classification",
        {"image": torch.zeros(3, 4, 4), "audio": torch.ones(1, 24)},
        label=0, split="train",
    )
    loader = build_training_dataloader([unverified], pipeline, config, split="train", training=True)
    with pytest.raises(ValueError, match="alignment_verified=true"):
        engine.train_epoch(loader)

    verified = PipelineSample(
        "pair-2", "toy", "toy_image_classification",
        {"image": torch.zeros(3, 4, 4), "audio": torch.ones(1, 24)},
        label=0, split="train",
        metadata={"alignment_verified": True, "alignment_id": "pair-2"},
    )
    verified_loader = build_training_dataloader(
        [verified], pipeline, config, split="train", training=True
    )
    assert engine.train_epoch(verified_loader)["loss"] >= 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_training_when_available(tmp_path: Path) -> None:
    config = TrainingConfig.from_dict(training_dict(tmp_path, mixed_precision=True, device="cuda"))
    train_loader, validation_loader = make_loaders(config)
    engine = TrainingEngine(config, build_task_model(config))
    history = engine.fit(train_loader, validation_loader, max_epochs=1)
    assert engine.amp_enabled
    assert history.records[0].train["loss"] >= 0
