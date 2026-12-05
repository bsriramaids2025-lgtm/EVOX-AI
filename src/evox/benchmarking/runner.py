"""Reproducible orchestration for local, explicitly acquired benchmarks."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

from evox.benchmarking.analysis import analyze_predictions, training_diagnostics, write_json
from evox.data.adapters import BenchmarkLoadResult, load_benchmark_samples
from evox.data.adapters import UCF101Adapter
from evox.data.manifest import DatasetManifest, SampleManifest
from evox.data.pipeline import PipelineSample, UnifiedDataPipeline
from evox.data.schemas import MultimodalSample
from evox.training import TrainingConfig, TrainingEngine, build_task_model, build_training_dataloader
from evox.training.checkpoint import CheckpointManager
from evox.utils.reproducibility import set_seed


class BenchmarkingError(RuntimeError):
    """Raised when a benchmark profile or local dataset cannot be run safely."""


def _read_yaml(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise BenchmarkingError(f"Cannot read YAML configuration '{source}': {exc}") from exc
    if not isinstance(value, dict):
        raise BenchmarkingError(f"Configuration '{source}' must contain a YAML mapping.")
    return value


def load_benchmark_plan(
    path: str | Path = "configs/benchmarking.yaml",
    *,
    dataset_name: str,
    scale: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load and validate the requested explicit dataset/scale profile."""
    plan = _read_yaml(path)
    datasets = plan.get("datasets")
    if not isinstance(datasets, dict) or dataset_name not in datasets:
        raise BenchmarkingError(f"No benchmark profile configured for {dataset_name!r}.")
    dataset = datasets[dataset_name]
    if not isinstance(dataset, dict):
        raise BenchmarkingError(f"Dataset profile {dataset_name!r} must be a mapping.")
    modality = dataset.get("modality")
    if modality not in ("image", "audio", "text", "video"):
        raise BenchmarkingError(f"Dataset profile {dataset_name!r} has invalid modality {modality!r}.")
    if not isinstance(dataset.get("task_name"), str) or not dataset["task_name"].strip():
        raise BenchmarkingError(f"Dataset profile {dataset_name!r} requires a non-empty task_name.")
    class_names = dataset.get("label_names", [])
    if not isinstance(class_names, list) or any(
        not isinstance(name, str) or not name.strip() for name in class_names
    ):
        raise BenchmarkingError("label_names must be a list of non-empty strings.")
    if class_names and len(set(class_names)) != len(class_names):
        raise BenchmarkingError("label_names must be unique.")
    profile = dataset.get(scale)
    if not isinstance(profile, dict):
        raise BenchmarkingError(f"No {scale!r} scale is configured for {dataset_name!r}.")
    required = ("subset_limit", "test_subset_limit", "batch_size", "epochs", "embedding_dim", "channels")
    missing = [key for key in required if key not in profile]
    if missing:
        raise BenchmarkingError(f"Profile {dataset_name}.{scale} is missing settings: {missing}.")
    return plan, dataset, profile


def _hash_ids(samples: list[Any]) -> str:
    ids = sorted(sample.sample_id for sample in samples)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_file(sample: MultimodalSample) -> str | None:
    return sample.metadata.get("source_file") or sample.data_ref


def validate_benchmark(
    result: BenchmarkLoadResult,
    pipeline: UnifiedDataPipeline,
    *,
    modality: str,
    decode_failure_policy: str = "strict",
) -> dict[str, Any]:
    """Validate split identity, paths, labels, groups, and selected media decodes.

    CIFAR-10's adapter parses and validates every official pickle batch; this
    pass checks each referenced batch path and decodes one real row per batch.
    Other selected records are decoded individually without retaining an
    entire modality in memory. The explicit video exclusion policy records
    every failed sample so filtering cannot happen silently.
    """
    if result.modality != modality:
        raise BenchmarkingError(
            f"Adapter returned modality {result.modality!r} for a {modality!r} benchmark."
        )
    if set(result.splits) != {"train", "val", "test"}:
        raise BenchmarkingError("Benchmark must provide exactly train, val, and test splits.")
    empty = [name for name, samples in result.splits.items() if not samples]
    if empty:
        raise BenchmarkingError(f"Benchmark contains empty required split(s): {empty}.")

    root = result.root_dir.resolve()
    all_ids: set[str] = set()
    group_owners: dict[str, str] = {}
    labels: set[int | str] = set()
    files_by_split: dict[str, dict[str, list[MultimodalSample]]] = {}
    all_pipeline_samples = all(
        isinstance(sample, PipelineSample)
        for split_samples in result.splits.values()
        for sample in split_samples
    )
    for split, samples in result.splits.items():
        files_by_split[split] = defaultdict(list)
        for sample in samples:
            if not isinstance(sample, (MultimodalSample, PipelineSample)):
                raise BenchmarkingError(f"Unsupported sample type {type(sample).__name__} in {split}.")
            if sample.sample_id in all_ids:
                raise BenchmarkingError(f"Duplicate sample ID across splits: {sample.sample_id!r}.")
            all_ids.add(sample.sample_id)
            if sample.label is None or isinstance(sample.label, bool) or not isinstance(sample.label, (int, str)):
                raise BenchmarkingError(f"Sample {sample.sample_id!r} has no usable classification label.")
            labels.add(sample.label)
            if isinstance(sample, MultimodalSample):
                if sample.modality != modality:
                    raise BenchmarkingError(
                        f"Sample {sample.sample_id!r} has modality {sample.modality!r}, expected {modality!r}."
                    )
                reference = _source_file(sample)
                if reference:
                    candidate = Path(reference)
                    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
                    try:
                        resolved.relative_to(root)
                    except ValueError as exc:
                        raise BenchmarkingError(
                            f"Sample {sample.sample_id!r} references a path outside dataset root."
                        ) from exc
                    if not resolved.is_file():
                        raise BenchmarkingError(
                            f"Sample {sample.sample_id!r} references missing file '{resolved}'."
                        )
                elif not (modality == "text" and sample.text and sample.text.strip()):
                    raise BenchmarkingError(f"Sample {sample.sample_id!r} has no source file or inline text.")
                if sample.group_id:
                    previous = group_owners.setdefault(sample.group_id, split)
                    if previous != split:
                        raise BenchmarkingError(
                            f"Group {sample.group_id!r} occurs in both {previous!r} and {split!r}."
                        )
                if sample.data_ref:
                    files_by_split[split][sample.data_ref].append(sample)
            else:
                if modality not in sample.modalities:
                    raise BenchmarkingError(f"Sample {sample.sample_id!r} lacks modality {modality!r}.")
                if sample.group_id:
                    previous = group_owners.setdefault(sample.group_id, split)
                    if previous != split:
                        raise BenchmarkingError(
                            f"Group {sample.group_id!r} occurs in both {previous!r} and {split!r}."
                        )
    if len(labels) < 2:
        raise BenchmarkingError("Classification benchmark must contain at least two represented labels.")

    if decode_failure_policy not in ("strict", "exclude_and_report"):
        raise BenchmarkingError("decode_failure_policy must be 'strict' or 'exclude_and_report'.")
    if decode_failure_policy == "exclude_and_report" and modality != "video":
        raise BenchmarkingError("exclude_and_report is currently supported only for video decode failures.")

    decode_checks = 0
    decode_failures: list[dict[str, str]] = []
    for split, samples in result.splits.items():
        if result.dataset_name == "cifar10" and not all_pipeline_samples:
            # Adapter validation covers every array row; exercise the actual
            # indexed-image loader once for each selected archive batch.
            selected = [records[0] for records in files_by_split[split].values()]
            dataset = pipeline.build_dataset(selected, root_dir=result.root_dir)
        else:
            dataset = pipeline.build_dataset(samples, root_dir=result.root_dir)
        for index in range(len(dataset)):
            try:
                dataset[index]
                decode_checks += 1
            except Exception as exc:
                if decode_failure_policy != "exclude_and_report":
                    raise
                sample = samples[index]
                decode_failures.append(
                    {
                        "sample_id": sample.sample_id,
                        "split": split,
                        "data_ref": sample.data_ref or "",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
    return {
        "sample_count": len(all_ids),
        "usable_sample_count": len(all_ids) - len(decode_failures),
        "label_count": len(labels),
        "decoded_sample_count": decode_checks,
        "decoder_failures": decode_failures,
        "split_counts": {name: len(samples) for name, samples in result.splits.items()},
        "group_count": len(group_owners),
    }


def _save_selection_manifest(
    result: BenchmarkLoadResult, path: str | Path
) -> Path:
    if all(
        isinstance(sample, MultimodalSample)
        for samples in result.splits.values()
        for sample in samples
    ):
        return result.save_manifest(path, include_checksums=False)
    samples = []
    for split, split_samples in result.splits.items():
        for sample in split_samples:
            modality = (
                sample.modality
                if isinstance(sample, MultimodalSample)
                else next(iter(sample.modalities))
            )
            samples.append(
                SampleManifest(
                    sample_id=sample.sample_id,
                    modality=modality,
                    split=split,
                    label=sample.label,
                    group_id=sample.group_id,
                    metadata=dict(sample.metadata),
                )
            )
    manifest = DatasetManifest(
        dataset_name=result.dataset_name,
        modality=result.modality,
        dataset_revision=result.dataset_revision,
        source_url=result.dataset_source,
        split_protocol=result.split_protocol,
        seed=result.seed,
        license_status=result.license_status,
        label_mapping=dict(result.label_mapping),
        preprocessing=dict(result.preprocessing),
        subset_selection={
            "train_validation_limit": result.subset_limit,
            "test_limit": result.test_subset_limit,
            "selection_seed": result.seed,
        },
        dataset_metadata={"synthetic_pipeline_samples": True},
        samples=samples,
    )
    return manifest.save_json(path)


def _effective_configs(
    *,
    plan: dict[str, Any],
    dataset: dict[str, Any],
    profile: dict[str, Any],
    dataset_name: str,
    result: BenchmarkLoadResult,
    pipeline_config_path: str | Path,
    output_dir: Path,
    seed: int,
    device: str | None,
) -> tuple[UnifiedDataPipeline, TrainingConfig, list[str], dict[int | str, int]]:
    modality = dataset["modality"]
    loader_defaults = plan.get("loader_defaults", {})
    if not isinstance(loader_defaults, dict):
        raise BenchmarkingError("loader_defaults must be a YAML mapping.")
    raw_pipeline = _read_yaml(pipeline_config_path).get("pipeline")
    if not isinstance(raw_pipeline, dict):
        raise BenchmarkingError("Pipeline configuration must contain a 'pipeline' mapping.")
    raw_pipeline = {**raw_pipeline, "dataset_name": dataset_name, "root_dir": str(result.root_dir)}
    raw_pipeline["modalities"] = [modality]
    raw_pipeline["batching"] = {
        **raw_pipeline.get("batching", {}),
        "batch_size": profile["batch_size"],
        "seed": seed,
        "num_workers": profile.get("num_workers", loader_defaults.get("num_workers", 0)),
        "pin_memory": profile.get("pin_memory", loader_defaults.get("pin_memory", False)),
        "shuffle": True,
        "drop_last": False,
    }
    raw_pipeline.setdefault(modality, {})
    section = raw_pipeline[modality]
    if modality == "image":
        resolution = profile.get("resolution")
        if resolution is not None:
            section["size"] = [resolution, resolution]
    elif modality == "audio":
        if "sample_rate" in profile:
            section["sample_rate"] = profile["sample_rate"]
        if "max_duration_seconds" in profile:
            section["max_duration_seconds"] = profile["max_duration_seconds"]
        section["channels"] = "mono"
    elif modality == "text":
        section["max_length"] = profile.get("max_text_length", section.get("max_length", 128))
    elif modality == "video":
        resolution = profile.get("resolution")
        if resolution is not None:
            section["size"] = [resolution, resolution]
        section["num_frames"] = profile.get("num_frames", section.get("num_frames", 16))
    pipeline = UnifiedDataPipeline(raw_pipeline)

    configured_names = dataset.get("label_names", [])
    observed_labels = {
        sample.label for split in result.splits.values() for sample in split
    }
    if configured_names and all(
        isinstance(label, int) and not isinstance(label, bool) for label in observed_labels
    ):
        # CIFAR-10 and AG News class IDs and names come from the benchmark
        # definition, not from inspecting held-out labels.
        ordered_labels = list(range(len(configured_names)))
        class_names = [str(name) for name in configured_names]
    elif dataset_name == "speech_commands":
        ordered_labels = sorted(
            (
                directory.name
                for directory in result.root_dir.iterdir()
                if directory.is_dir()
                and directory.name != "_background_noise_"
                and any(directory.glob("*.wav"))
            ),
            key=str,
        )
        class_names = list(ordered_labels)
    elif dataset_name == "ucf101":
        class_index = UCF101Adapter(result.root_dir)._class_index_mapping()
        ordered_labels = sorted(class_index, key=lambda name: class_index[name])
        class_names = list(ordered_labels)
    else:
        ordered_labels = sorted(
            {sample.label for sample in result.splits["train"]},
            key=lambda label: (type(label).__name__, str(label)),
        )
        class_names = [str(label) for label in ordered_labels]
    unexpected_labels = observed_labels - set(ordered_labels)
    if unexpected_labels:
        raise BenchmarkingError(
            "Observed labels are outside the configured/local dataset class vocabulary: "
            + ", ".join(map(str, sorted(unexpected_labels, key=str)))
        )
    if len(ordered_labels) < 2:
        raise BenchmarkingError("The dataset class vocabulary must contain at least two classes.")
    class_to_index = {label: index for index, label in enumerate(ordered_labels)}
    dim = profile["embedding_dim"]
    channels = profile["channels"]
    model = {
        "embedding_dim": dim,
        "dropout": profile.get("dropout", 0.1),
        "normalization": "layernorm",
        "modalities": [modality],
        "fusion": {"strategy": "concat"},
        "image": {
            "input_channels": 3,
            "input_size": list(pipeline.config.image_size),
            "channels": channels,
            "feature_dim": dim,
        },
        "audio": {"input_channels": 1, "channels": channels, "feature_dim": dim},
        "text": {
            "vocab_size": pipeline.config.tokenizer_vocab_size,
            "embedding_dim": dim,
            "feature_dim": dim,
            "max_length": pipeline.config.max_text_length,
            "num_heads": profile.get("text_num_heads", 4),
            "num_layers": profile.get("text_num_layers", 2),
            "feedforward_dim": profile.get("text_feedforward_dim", dim * 4),
            "pad_token_id": pipeline.config.pad_token_id,
        },
        "video": {
            "input_channels": 3,
            "input_size": list(pipeline.config.video_size),
            "channels": channels,
            "feature_dim": dim,
        },
    }
    training_section = dict(plan.get("common_training", {}))
    training_section.update(
        {
            "dataset_name": dataset_name,
            "task_name": dataset["task_name"],
            "target_source": modality,
            "num_classes": len(ordered_labels),
            "class_to_index": class_to_index,
            "model": model,
            "epochs": profile["epochs"],
            "batch_size": profile["batch_size"],
            "num_workers": profile.get("num_workers", loader_defaults.get("num_workers", 0)),
            "pin_memory": profile.get("pin_memory", loader_defaults.get("pin_memory", False)),
            "seed": seed,
            "device": device or profile.get("device", "auto"),
            "checkpoint_dir": str(output_dir / "checkpoints"),
        }
    )
    training_config = TrainingConfig.from_dict(training_section)
    return pipeline, training_config, class_names, class_to_index


def _hardware_info(device: torch.device) -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    packages = {}
    for name in (
        "numpy",
        "scipy",
        "scikit-learn",
        "pandas",
        "pyarrow",
        "opencv-python",
        "opencv-python-headless",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_count": os.cpu_count(),
        "packages": packages,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, torch.device):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    return value


def _verify_resume_provenance(
    checkpoint: str | Path,
    *,
    record: dict[str, Any],
    training_config: TrainingConfig,
    result: BenchmarkLoadResult,
    split_summary: dict[str, Any],
) -> Path:
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.is_file() or checkpoint_path.suffix.lower() != ".pt":
        raise BenchmarkingError("resume_checkpoint must be an existing immutable .pt checkpoint file.")
    source_record_path = checkpoint_path.parent.parent / "experiment.json"
    if not source_record_path.is_file():
        raise BenchmarkingError(
            "Resume requires experiment.json beside the checkpoint directory to verify provenance."
        )
    try:
        previous = json.loads(source_record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BenchmarkingError(f"Cannot read source experiment record '{source_record_path}': {exc}") from exc
    previous_latest = previous.get("checkpoint_references", {}).get("latest")
    if not previous_latest or Path(previous_latest).resolve() != checkpoint_path:
        raise BenchmarkingError("Resume must use the source experiment's latest checkpoint.")
    try:
        current_latest = CheckpointManager(checkpoint_path.parent).resolve("latest")
    except (OSError, FileNotFoundError) as exc:
        raise BenchmarkingError(f"Cannot verify the source run's latest checkpoint pointer: {exc}") from exc
    if current_latest.resolve() != checkpoint_path:
        raise BenchmarkingError("Resume checkpoint is stale; select the current latest epoch checkpoint.")
    expected_training = _jsonable(training_config.to_dict())
    previous_training = previous.get("training_config")
    if not isinstance(previous_training, dict):
        raise BenchmarkingError("Source experiment record has no effective training configuration.")
    expected_training.pop("checkpoint_dir", None)
    previous_training.pop("checkpoint_dir", None)
    if expected_training != previous_training:
        raise BenchmarkingError("Resume training configuration differs from the checkpoint's experiment record.")
    if (
        previous.get("dataset_name") != result.dataset_name
        or previous.get("task_name") != record.get("task_name")
        or previous.get("dataset_revision") != result.dataset_revision
        or previous.get("label_mapping") != record.get("label_mapping")
        or previous.get("split_protocol") != record.get("split_protocol")
        or previous.get("pipeline_config") != record.get("pipeline_config")
    ):
        raise BenchmarkingError(
            "Resume dataset revision, task, label mapping, split protocol, or preprocessing differs."
        )
    old_splits = previous.get("splits", {})
    for split in ("train", "val", "test"):
        if old_splits.get(split, {}).get("sample_ids_sha256") != split_summary[split]["sample_ids_sha256"]:
            raise BenchmarkingError(f"Resume {split} sample IDs do not match the checkpoint experiment.")
    return checkpoint_path


def run_benchmark_experiment(
    dataset_name: str,
    scale: str,
    *,
    plan_path: str | Path = "configs/benchmarking.yaml",
    data_config_path: str | Path | None = None,
    pipeline_config_path: str | Path | None = None,
    root_dir: str | Path | None = None,
    seed: int | None = None,
    device: str | None = None,
    resume_checkpoint: str | Path | None = None,
    max_epochs_this_call: int | None = None,
    benchmark_result: BenchmarkLoadResult | None = None,
) -> dict[str, Any]:
    """Validate local data, train one independent task, and export its reports."""
    plan, dataset, profile = load_benchmark_plan(plan_path, dataset_name=dataset_name, scale=scale)
    actual_seed = plan.get("seed", 42) if seed is None else seed
    if isinstance(actual_seed, bool) or not isinstance(actual_seed, int) or actual_seed < 0:
        raise BenchmarkingError("seed must be a non-negative integer.")
    if max_epochs_this_call is not None and (
        isinstance(max_epochs_this_call, bool)
        or not isinstance(max_epochs_this_call, int)
        or max_epochs_this_call <= 0
    ):
        raise BenchmarkingError("max_epochs_this_call must be a positive integer or null.")
    data_path = data_config_path or plan.get("data_config", "configs/data.yaml")
    pipeline_path = pipeline_config_path or plan.get("pipeline_config", "configs/pipeline.yaml")
    output_root = Path(plan.get("output_root", "experiments/benchmarks"))
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    experiment_id = f"{dataset_name}-{scale}-seed{actual_seed}-{run_stamp}"
    output_dir = output_root / experiment_id
    output_dir.mkdir(parents=True, exist_ok=False)
    record_path = output_dir / "experiment.json"
    record: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "status": "running",
        "dataset_name": dataset_name,
        "task_name": dataset.get("task_name"),
        "modality": dataset.get("modality"),
        "scale": scale,
        "seed": actual_seed,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "data_config_path": str(data_config_path or plan.get("data_config", "configs/data.yaml")),
        "pipeline_config_path": str(
            pipeline_config_path or plan.get("pipeline_config", "configs/pipeline.yaml")
        ),
        "requested_root_dir": str(root_dir) if root_dir is not None else None,
        "run_settings": {
            "max_epochs_this_call": max_epochs_this_call,
            "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else None,
        },
        "known_warnings": [],
        "failures": [],
    }
    write_json(record_path, record)
    try:
        set_seed(actual_seed)
        overrides: dict[str, Any] = {
            "subset_limit": profile["subset_limit"],
            "test_subset_limit": profile["test_subset_limit"],
            "seed": actual_seed,
        }
        if root_dir is not None:
            overrides["root_dir"] = str(root_dir)
        result = benchmark_result or load_benchmark_samples(dataset_name, data_path, overrides=overrides)
        if result.dataset_name != dataset_name:
            raise BenchmarkingError(
                f"Loaded dataset {result.dataset_name!r} does not match requested {dataset_name!r}."
            )
        pipeline, training_config, class_names, class_to_index = _effective_configs(
            plan=plan,
            dataset=dataset,
            profile=profile,
            dataset_name=dataset_name,
            result=result,
            pipeline_config_path=pipeline_path,
            output_dir=output_dir,
            seed=actual_seed,
            device=device,
        )
        decode_failure_policy = profile.get("decode_failure_policy", "strict")
        validation_summary = validate_benchmark(
            result,
            pipeline,
            modality=dataset["modality"],
            decode_failure_policy=decode_failure_policy,
        )
        decoder_failures = validation_summary["decoder_failures"]
        if decoder_failures:
            failed_ids = {failure["sample_id"] for failure in decoder_failures}
            filtered_splits = {
                split: [sample for sample in samples if sample.sample_id not in failed_ids]
                for split, samples in result.splits.items()
            }
            empty_filtered = [split for split, samples in filtered_splits.items() if not samples]
            remaining_labels = {
                sample.label for samples in filtered_splits.values() for sample in samples
            }
            if empty_filtered or len(remaining_labels) < 2:
                raise BenchmarkingError(
                    "Reported decoder failures leave an empty split or fewer than two labels; "
                    "refusing to train on the reduced selection."
                )
            result = replace(result, splits=filtered_splits)
            validation_summary["split_counts"] = {
                split: len(samples) for split, samples in filtered_splits.items()
            }
        dataset_manifest_path = _save_selection_manifest(
            result, output_dir / "dataset_manifest.json"
        )
        split_summary = {
            name: {
                "count": len(samples),
                "sample_ids_sha256": _hash_ids(samples),
                "class_counts": {
                    str(label): count
                    for label, count in sorted(
                        Counter(sample.label for sample in samples).items(), key=lambda item: str(item[0])
                    )
                },
            }
            for name, samples in result.splits.items()
        }
        train_labels = {sample.label for sample in result.splits["train"]}
        absent_train_classes = sorted(set(class_to_index) - train_labels, key=str)
        if absent_train_classes:
            record["known_warnings"].append(
                "Classes present in evaluation but absent from the selected training set: "
                + ", ".join(map(str, absent_train_classes))
            )
        record["known_warnings"].append("Dataset license status: " + result.license_status)
        if dataset_name == "ag_news":
            record["known_warnings"].append(
                "Text uses the deterministic Phase 06 hash tokenizer; tokens have no pretrained semantic meaning."
            )
        if decoder_failures:
            record["known_warnings"].append(
                f"Excluded {len(decoder_failures)} UCF101 sample(s) after explicit video decode failures; "
                "see decoder_failures in this record."
            )
        record.update(
            {
                "status": "validated",
                "dataset_source": result.dataset_source,
                "dataset_revision": result.dataset_revision,
                "license_status": result.license_status,
                "split_protocol": result.split_protocol,
                "subset_policy": {
                    "train_validation_limit_per_official_partition": profile["subset_limit"],
                    "test_limit_per_official_partition": profile["test_subset_limit"],
                    "strategy": "seeded_class_balanced_round_robin_v1",
                    "seed": actual_seed,
                    "group_aware_validation": result.group_aware,
                    "configured_split_ratios": result.split_ratios,
                    "note": "Official test membership is preserved; test_ratio does not resample it.",
                },
                "root_dir": str(result.root_dir),
                "splits": split_summary,
                "validation": validation_summary,
                "decoder_failures": decoder_failures,
                "dataset_manifest": {
                    "path": str(dataset_manifest_path),
                    "sha256": _hash_file(dataset_manifest_path),
                    "checksums_included": False,
                },
                "label_mapping": {
                    str(label): {"class_id": index, "class_name": class_names[index]}
                    for label, index in class_to_index.items()
                },
                "training_config": training_config.to_dict(),
                "pipeline_config": _jsonable(pipeline.config.__dict__),
                "data_config_path": str(data_path),
                "pipeline_config_path": str(pipeline_path),
            }
        )
        checkpoint_to_resume = None
        if resume_checkpoint is not None:
            checkpoint_to_resume = _verify_resume_provenance(
                resume_checkpoint,
                record=record,
                training_config=training_config,
                result=result,
                split_summary=split_summary,
            )
            training_config = replace(
                training_config, checkpoint_dir=str(checkpoint_to_resume.parent)
            )
            record["training_config"] = training_config.to_dict()
            record["checkpoint_references"] = {
                "continuation_directory": str(checkpoint_to_resume.parent)
            }
        write_json(record_path, record)

        train_loader = build_training_dataloader(result, pipeline, training_config, split="train", training=True)
        validation_loader = build_training_dataloader(result, pipeline, training_config, split="val", training=False)
        test_loader = build_training_dataloader(result, pipeline, training_config, split="test", training=False)
        engine = TrainingEngine(training_config, build_task_model(training_config))
        record["hardware"] = _hardware_info(engine.device)
        if checkpoint_to_resume is not None:
            record["resumed_from"] = str(checkpoint_to_resume)
            record["resume_next_epoch"] = engine.resume(checkpoint_to_resume)
            expected_train_ids = {
                sample.sample_id for sample in result.splits["train"]
            }
            expected_validation_ids = {
                sample.sample_id for sample in result.splits["val"]
            }
            if engine.training_sample_ids != expected_train_ids:
                raise BenchmarkingError(
                    "Checkpoint's observed training IDs do not match the recorded training split."
                )
            if engine.validation_sample_ids != expected_validation_ids:
                raise BenchmarkingError(
                    "Checkpoint's observed validation IDs do not match the recorded validation split."
                )
            if engine.start_epoch > training_config.epochs:
                raise BenchmarkingError("Checkpoint has already completed the configured epoch limit.")
        record["configured_epochs"] = training_config.epochs
        model_parameters = sum(parameter.numel() for parameter in engine.model.parameters())
        started = time.perf_counter()
        history = engine.fit(
            train_loader, validation_loader, max_epochs=max_epochs_this_call
        )
        training_seconds = time.perf_counter() - started
        stopped_early = (
            training_config.early_stopping_patience is not None
            and engine.epochs_without_improvement >= training_config.early_stopping_patience
        )
        run_complete = engine.start_epoch > training_config.epochs or stopped_early
        test_analysis = None
        test_inference_seconds = None
        manager = CheckpointManager(training_config.checkpoint_dir)
        if run_complete:
            try:
                manager.load_model(engine.model, "best")
            except FileNotFoundError as exc:
                raise BenchmarkingError(
                    "Completed training has no best validation checkpoint to evaluate."
                ) from exc
        validation_predictions, validation_inference_seconds, validation_loss = engine.predict(
            validation_loader, split_name="validation"
        )
        validation_analysis = analyze_predictions(
            validation_predictions, class_names, average=training_config.metric_average
        )
        validation_analysis["metrics"]["loss"] = validation_loss
        if run_complete:
            test_predictions, test_inference_seconds, test_loss = engine.predict(
                test_loader, split_name="test"
            )
            test_analysis = analyze_predictions(
                test_predictions, class_names, average=training_config.metric_average
            )
            test_analysis["metrics"]["loss"] = test_loss
        latest_path = manager.resolve("latest").resolve()
        try:
            best_path = manager.resolve("best").resolve()
        except FileNotFoundError:
            best_path = None
        diagnostics = training_diagnostics(history.to_dict())
        record.update(
            {
                "status": "completed" if run_complete else "partial",
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "resumable": not run_complete,
                "training_history": history.to_dict(),
                "validation_evaluation": validation_analysis,
                "test_evaluation": test_analysis,
                "training_diagnostics": diagnostics,
                "timing": {
                    "training_seconds": training_seconds,
                    "validation_inference_seconds": validation_inference_seconds,
                    "test_inference_seconds": test_inference_seconds,
                    "test_seconds_per_sample": (
                        test_inference_seconds / len(test_predictions) if run_complete else None
                    ),
                },
                "model_parameter_count": model_parameters,
                "checkpoint_references": {
                    "latest": str(latest_path),
                    "best": str(best_path) if best_path else None,
                    "evaluation": "best" if run_complete else "latest",
                    "latest_size_bytes": latest_path.stat().st_size,
                    "best_size_bytes": best_path.stat().st_size if best_path else None,
                },
            }
        )
        error_report = {"experiment_id": experiment_id, "validation": validation_analysis}
        if run_complete:
            error_report["test"] = test_analysis
        write_json(output_dir / "error_report.json", error_report)
        write_json(output_dir / "training_curves.json", diagnostics)
        write_json(record_path, record)
        return record
    except Exception as exc:
        record.update(
            {
                "status": "failed",
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "failures": [{"type": type(exc).__name__, "message": str(exc)}],
            }
        )
        write_json(record_path, record)
        raise
