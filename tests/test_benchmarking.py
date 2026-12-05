from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from evox.benchmarking import (
    BenchmarkingError,
    analyze_predictions,
    compare_experiments,
    compare_independent_experiments,
    load_benchmark_plan,
    run_benchmark_experiment,
    validate_benchmark,
)
from evox.data.adapters import BenchmarkLoadResult
from evox.data.loaders.audio import AudioLoadError
from evox.data.pipeline import PipelineSample, UnifiedDataPipeline
from evox.data.schemas import MultimodalSample


def make_plan(tmp_path: Path, modality: str) -> Path:
    profile = {
        "subset_limit": 6,
        "test_subset_limit": None,
        "batch_size": 2,
        "epochs": 1,
        "embedding_dim": 8,
        "channels": [4],
        "resolution": 4,
        "num_frames": 2,
        "sample_rate": 16,
        "max_duration_seconds": 0.5,
        "max_text_length": 5,
    }
    plan = {
        "data_config": "configs/data.yaml",
        "pipeline_config": "configs/pipeline.yaml",
        "output_root": str(tmp_path / "runs"),
        "seed": 7,
        "common_training": {
            "optimizer": {"name": "adam", "learning_rate": 0.01, "weight_decay": 0.0},
            "scheduler": "none",
            "mixed_precision": False,
            "early_stopping": {"patience": None},
        },
        "datasets": {
            "cifar10": {
                "modality": modality,
                "task_name": f"synthetic_{modality}_classification",
                "label_names": ["negative", "positive"],
                "small": profile,
            }
        },
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    # The runner expects YAML; JSON is a valid YAML subset and exercises safe loading.
    return path


def make_result(tmp_path: Path, modality: str) -> BenchmarkLoadResult:
    def value(label: int):
        if modality == "image":
            return torch.full((3, 4, 4), float(label))
        if modality == "audio":
            return torch.full((1, 16), float(label * 2 - 1))
        if modality == "text":
            return "good signal" if label else "bad silence"
        return torch.full((2, 3, 4, 4), 255 * label, dtype=torch.uint8)

    splits: dict[str, list[PipelineSample]] = {}
    for split in ("train", "val", "test"):
        splits[split] = []
        for index in range(4):
            label = index % 2
            metadata = {"audio_sample_rate": 16} if modality == "audio" else {}
            splits[split].append(
                PipelineSample(
                    sample_id=f"{split}-{index}",
                    dataset_name="cifar10",
                    task_name=f"synthetic_{modality}_classification",
                    modalities={modality: value(label)},
                    label=label,
                    split=split,
                    metadata=metadata,
                )
            )
    return BenchmarkLoadResult(
        dataset_name="cifar10",
        splits=splits,
        split_protocol="synthetic fixture only",
        seed=7,
        subset_limit=6,
        group_aware=False,
        modality=modality,
        root_dir=tmp_path,
        dataset_source="synthetic fixture",
        dataset_revision="fixture-v1",
        license_status="synthetic",
        label_mapping={"0": "negative", "1": "positive"},
        preprocessing={},
        test_subset_limit=None,
    )


def test_profile_matrix_is_explicit_and_full_scale_has_unlimited_training_data() -> None:
    for dataset in ("cifar10", "ag_news", "speech_commands", "ucf101"):
        for scale in ("small", "medium", "full"):
            _, _, profile = load_benchmark_plan(dataset_name=dataset, scale=scale)
            assert profile["batch_size"] > 0
            assert profile["epochs"] > 0
    _, _, full = load_benchmark_plan(dataset_name="cifar10", scale="full")
    assert full["subset_limit"] is None
    assert full["test_subset_limit"] is None


@pytest.mark.parametrize("modality", ["image", "audio", "text", "video"])
def test_synthetic_end_to_end_benchmark_for_each_modality(tmp_path: Path, modality: str) -> None:
    result = run_benchmark_experiment(
        "cifar10",
        "small",
        plan_path=make_plan(tmp_path, modality),
        benchmark_result=make_result(tmp_path, modality),
        device="cpu",
    )
    assert result["status"] == "completed"
    assert result["hardware"]["device"] == "cpu"
    assert result["test_evaluation"]["metrics"]["loss"] >= 0
    assert Path(result["dataset_manifest"]["path"]).is_file()
    assert len(result["dataset_manifest"]["sha256"]) == 64
    assert len(result["test_evaluation"]["confusion_matrix"]) == 2
    assert result["model_parameter_count"] > 0
    assert result["checkpoint_references"]["latest_size_bytes"] > 0
    assert result["checkpoint_references"]["evaluation"] == "best"
    run_dir = Path(result["checkpoint_references"]["latest"]).parent.parent
    assert (run_dir / "error_report.json").is_file()
    assert (run_dir / "training_curves.json").is_file()


def test_partial_run_resumes_after_matching_provenance_and_defers_test(tmp_path: Path) -> None:
    plan_path = make_plan(tmp_path, "image")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["datasets"]["cifar10"]["small"]["epochs"] = 2
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    result = make_result(tmp_path, "image")
    partial = run_benchmark_experiment(
        "cifar10",
        "small",
        plan_path=plan_path,
        benchmark_result=result,
        device="cpu",
        max_epochs_this_call=1,
    )
    assert partial["status"] == "partial"
    assert partial["test_evaluation"] is None
    assert partial["resumable"] is True
    checkpoint = partial["checkpoint_references"]["latest"]
    resumed = run_benchmark_experiment(
        "cifar10",
        "small",
        plan_path=plan_path,
        benchmark_result=result,
        device="cpu",
        resume_checkpoint=checkpoint,
    )
    assert resumed["status"] == "completed"
    assert resumed["resume_next_epoch"] == 2
    assert resumed["test_evaluation"]["metrics"]["loss"] >= 0


def test_test_only_numeric_class_does_not_define_training_head(tmp_path: Path) -> None:
    result = make_result(tmp_path, "image")
    for sample in result.splits["train"]:
        sample.label = 0
    record = run_benchmark_experiment(
        "cifar10",
        "small",
        plan_path=make_plan(tmp_path, "image"),
        benchmark_result=result,
        device="cpu",
    )
    assert record["training_config"]["num_classes"] == 2
    assert record["training_config"]["class_to_index"] == {0: 0, 1: 1}
    assert any("absent from the selected training set" in warning for warning in record["known_warnings"])


def test_resume_refuses_changed_validation_sample_ids(tmp_path: Path) -> None:
    plan_path = make_plan(tmp_path, "image")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["datasets"]["cifar10"]["small"]["epochs"] = 2
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    result = make_result(tmp_path, "image")
    partial = run_benchmark_experiment(
        "cifar10",
        "small",
        plan_path=plan_path,
        benchmark_result=result,
        device="cpu",
        max_epochs_this_call=1,
    )
    result.splits["val"][0].sample_id = "changed-validation-id"
    with pytest.raises(BenchmarkingError, match="Resume val sample IDs"):
        run_benchmark_experiment(
            "cifar10",
            "small",
            plan_path=plan_path,
            benchmark_result=result,
            device="cpu",
            resume_checkpoint=partial["checkpoint_references"]["latest"],
        )


def test_analysis_has_per_class_confusion_and_id_only_errors() -> None:
    report = analyze_predictions(
        [
            {"sample_id": "a", "true_label": 0, "predicted_label": 0},
            {"sample_id": "b", "true_label": 1, "predicted_label": 0},
        ],
        ["negative", "positive"],
    )
    assert report["confusion_matrix"] == [[1, 0], [1, 0]]
    assert report["per_class"][1]["support"] == 1
    assert report["misclassified_sample_ids"] == ["b"]
    assert "raw_text" not in report["errors"][0]


def test_preflight_rejects_group_leakage_across_selected_splits(tmp_path: Path) -> None:
    result = make_result(tmp_path, "image")
    result.splits["train"][0].group_id = "same-source"
    result.splits["test"][0].group_id = "same-source"
    pipeline = UnifiedDataPipeline(
        {"image": {"size": [4, 4]}, "modalities": ["image"]}
    )
    with pytest.raises(BenchmarkingError, match="occurs in both"):
        validate_benchmark(result, pipeline, modality="image")


def test_video_preflight_can_explicitly_report_and_exclude_decode_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits = {}
    for split in ("train", "val", "test"):
        splits[split] = []
        for index in range(2):
            name = f"{split}-{index}.avi"
            (tmp_path / name).write_bytes(b"fixture")
            splits[split].append(
                MultimodalSample(
                    sample_id=f"{split}-{index}",
                    modality="video",
                    data_ref=name,
                    label=index,
                    group_id=f"{split}-{index}",
                )
            )
    result = BenchmarkLoadResult(
        dataset_name="ucf101",
        splits=splits,
        split_protocol="official split 1 fixture",
        seed=1,
        subset_limit=6,
        group_aware=True,
        modality="video",
        root_dir=tmp_path,
        dataset_source="fixture",
        dataset_revision="fixture",
        license_status="fixture",
        label_mapping={"0": "a", "1": "b"},
        preprocessing={},
    )
    pipeline = UnifiedDataPipeline({"video": {"size": [2, 2], "num_frames": 1}, "modalities": ["video"]})

    class Dataset:
        def __init__(self, samples):
            self.samples = samples

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            sample = self.samples[index]
            if sample.sample_id == "test-1":
                raise RuntimeError("fixture decoder failure")
            return sample.sample_id

    monkeypatch.setattr(pipeline, "build_dataset", lambda samples, root_dir: Dataset(samples))

    summary = validate_benchmark(
        result,
        pipeline,
        modality="video",
        decode_failure_policy="exclude_and_report",
    )

    assert summary["decoded_sample_count"] == 5
    assert summary["usable_sample_count"] == 5
    assert summary["decoder_failures"] == [
        {
            "sample_id": "test-1",
            "split": "test",
            "data_ref": "test-1.avi",
            "error_type": "RuntimeError",
            "error": "fixture decoder failure",
        }
    ]


def test_comparison_requires_identical_test_sample_provenance(tmp_path: Path) -> None:
    shared = {
        "status": "completed",
        "dataset_name": "cifar10",
        "dataset_revision": "local-v1",
        "split_protocol": "official",
        "task_name": "classification",
        "label_mapping": {"0": {"class_id": 0, "class_name": "negative"}},
        "splits": {"test": {"sample_ids_sha256": "same"}},
        "test_evaluation": {"metrics": {"f1": 0.5}},
        "timing": {"training_seconds": 1.0, "test_inference_seconds": 0.2},
    }
    paths = []
    for index in range(2):
        row = {**shared, "experiment_id": str(index), "scale": "small", "seed": 7}
        path = tmp_path / f"run-{index}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
        paths.append(path)
    assert len(compare_experiments(paths)["results"]) == 2
    changed = json.loads(paths[1].read_text(encoding="utf-8"))
    changed["splits"]["test"]["sample_ids_sha256"] = "different"
    paths[1].write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="directly comparable"):
        compare_experiments(paths)


def test_corrupt_audio_file_fails_preflight_without_skipping(tmp_path: Path) -> None:
    (tmp_path / "broken.wav").write_bytes(b"not a wave")
    splits = {
        split: [
            MultimodalSample(
                sample_id=f"{split}-0",
                modality="audio",
                data_ref="broken.wav",
                label=0 if split != "test" else 1,
                source="speech_commands",
                metadata={"official_split": split},
            )
        ]
        for split in ("train", "val", "test")
    }
    result = BenchmarkLoadResult(
        dataset_name="speech_commands",
        splits=splits,
        split_protocol="synthetic fixture",
        seed=1,
        subset_limit=1,
        group_aware=True,
        modality="audio",
        root_dir=tmp_path,
        dataset_source="synthetic fixture",
        dataset_revision="fixture",
        license_status="synthetic",
        label_mapping={"0": "no", "1": "yes"},
        preprocessing={},
    )
    pipeline = UnifiedDataPipeline({"audio": {"channels": "mono"}, "modalities": ["audio"]})
    with pytest.raises(AudioLoadError, match="Failed to load audio"):
        validate_benchmark(result, pipeline, modality="audio")


def test_independent_comparison_is_descriptive_and_requires_completed_runs(tmp_path: Path) -> None:
    paths = []
    for dataset, modality in (("cifar10", "image"), ("ag_news", "text")):
        row = {
            "status": "completed",
            "dataset_name": dataset,
            "modality": modality,
            "dataset_revision": "v1",
            "split_protocol": "official-test",
            "scale": "small",
            "seed": 3,
            "splits": {"train": {"count": 10}, "val": {"count": 4}, "test": {"count": 6}},
            "test_evaluation": {"metrics": {"accuracy": 0.5, "precision": 0.4, "recall": 0.4, "f1": 0.4}},
            "timing": {"training_seconds": 1.0, "test_inference_seconds": 0.2},
            "model_parameter_count": 10,
            "checkpoint_references": {"best_size_bytes": 200},
            "hardware": {"device": "cpu"},
        }
        path = tmp_path / f"{dataset}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
        paths.append(path)

    comparison = compare_independent_experiments(paths)
    assert len(comparison["results"]) == 2
    assert "not a direct measure" in comparison["interpretation"]
    assert comparison["results"][0]["metrics"]["f1"] == 0.4

    incomplete = json.loads(paths[0].read_text(encoding="utf-8"))
    incomplete["status"] = "partial"
    paths[0].write_text(json.dumps(incomplete), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        compare_independent_experiments(paths)
