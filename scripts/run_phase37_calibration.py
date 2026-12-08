"""Calibrate the trained Phase 26 CIFAR-10 checkpoint and validate OOD detection.

This script is deliberately offline: it requires the local CIFAR-10 archive,
Phase 26 checkpoint, and checksum-verified Fashion-MNIST test files. It never
initializes a classifier or downloads a dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cifar10_vision import CIFAR10TensorDataset, normalized  # noqa: E402

from evox.evaluation.phase37 import (  # noqa: E402
    FASHION_MNIST_TEST_FILES,
    calibrated_confidence_threshold,
    load_fashion_mnist_test,
    reconstruct_phase26_train_validation_indices,
    split_cifar10_calibration_test_indices,
)
from evox.vision import (  # noqa: E402
    CIFAR10_CLASSES,
    confidence_metrics,
    file_sha256,
    fit_temperature,
    load_cifar10_checkpoint,
    ood_metrics,
)


def _checkpoint_identity(payload: dict[str, Any]) -> dict[str, Any]:
    """Reject checkpoints that do not carry the Phase 26 trained-run metadata."""
    training = payload.get("training")
    if not isinstance(training, dict):
        raise ValueError("The checkpoint has no Phase 26 training metadata.")
    expected = {"seed": 2026, "train_examples": 45_000, "validation_examples": 5_000}
    mismatches = {
        key: (training.get(key), value)
        for key, value in expected.items()
        if training.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Checkpoint metadata does not match the trained Phase 26 run: {mismatches}.")
    return {
        "dataset": payload["dataset"],
        "training_seed": training["seed"],
        "train_examples": training["train_examples"],
        "validation_examples": training["validation_examples"],
        "best_epoch": training.get("best_epoch"),
        "epochs": training.get("epochs"),
        "device_at_training": training.get("device"),
    }


def _collect_cifar_logits(
    model: torch.nn.Module,
    dataset: CIFAR10TensorDataset,
    indices: list[int],
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0)
    logits_out: list[torch.Tensor] = []
    labels_out: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            logits_out.append(model(normalized(images, device)).cpu())
            labels_out.append(labels.cpu())
    return torch.cat(logits_out), torch.cat(labels_out)


def _normalize_fashion_batch(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    rgb_arrays = []
    for image in images.numpy():
        rgb = Image.fromarray(image, mode="L").convert("RGB")
        rgb = rgb.resize((32, 32), resample=Image.Resampling.BILINEAR)
        rgb_arrays.append(np.asarray(rgb, dtype=np.uint8))
    batch = torch.from_numpy(np.stack(rgb_arrays)).permute(0, 3, 1, 2).contiguous()
    return normalized(batch, device)


def _collect_fashion_logits(
    model: torch.nn.Module,
    images: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    output: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            output.append(model(_normalize_fashion_batch(batch, device)).cpu())
    return torch.cat(output)


def _reliability_values(logits: torch.Tensor, labels: torch.Tensor, bins: int) -> tuple[list[float], list[float], list[int]]:
    probabilities = torch.softmax(logits, dim=1)
    confidence, prediction = probabilities.max(1)
    correct = prediction.eq(labels).float()
    edges = torch.linspace(0.0, 1.0, bins + 1)
    mean_confidence: list[float] = []
    mean_accuracy: list[float] = []
    counts: list[int] = []
    for index in range(bins):
        mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        counts.append(int(mask.sum()))
        if mask.any():
            mean_confidence.append(float(confidence[mask].mean()))
            mean_accuracy.append(float(correct[mask].mean()))
        else:
            mean_confidence.append(float("nan"))
            mean_accuracy.append(float("nan"))
    return mean_confidence, mean_accuracy, counts


def _save_plots(
    output_dir: Path,
    final_logits: torch.Tensor,
    final_labels: torch.Tensor,
    fashion_logits: torch.Tensor,
    temperature: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(6.5, 5.0))
    axis.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for name, logits in (
        ("Original", final_logits),
        ("Temperature scaled", final_logits / temperature),
    ):
        confidence, accuracy, _ = _reliability_values(logits, final_labels, bins=15)
        finite = np.isfinite(confidence) & np.isfinite(accuracy)
        axis.plot(np.asarray(confidence)[finite], np.asarray(accuracy)[finite], marker="o", label=name)
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Accuracy", title="CIFAR-10 final-test reliability")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "reliability.png", dpi=160)
    plt.close(fig)

    target = np.concatenate((np.zeros(len(final_logits)), np.ones(len(fashion_logits))))
    fig, axis = plt.subplots(figsize=(6.5, 5.0))
    for name, id_logits, ood in (
        ("Original", final_logits, fashion_logits),
        ("Temperature scaled", final_logits / temperature, fashion_logits / temperature),
    ):
        score = -torch.cat((torch.softmax(id_logits, 1).max(1).values,
                            torch.softmax(ood, 1).max(1).values)).numpy()
        false_positive, true_positive, _ = roc_curve(target, score)
        axis.plot(false_positive, true_positive, label=f"{name} (AUROC {auc(false_positive, true_positive):.3f})")
    axis.plot([0, 1], [0, 1], "k--", label="Chance")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate", title="Fashion-MNIST OOD detection")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "ood_roc.png", dpi=160)
    plt.close(fig)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def run_experiment(
    *,
    cifar_root: Path,
    ood_root: Path,
    checkpoint_path: Path,
    artifact_path: Path,
    output_dir: Path,
    device_name: str = "cpu",
    batch_size: int = 256,
    split_seed: int = 3701,
    calibration_per_class: int = 200,
    target_id_coverage: float = 0.95,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is unavailable.")
    device = torch.device(device_name)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    output_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint_payload = load_cifar10_checkpoint(checkpoint_path, device=device)
    checkpoint_metadata = _checkpoint_identity(checkpoint_payload)
    checkpoint_sha = file_sha256(checkpoint_path)

    train_dataset = CIFAR10TensorDataset(cifar_root, "train")
    test_dataset = CIFAR10TensorDataset(cifar_root, "test")
    train_indices, validation_indices = reconstruct_phase26_train_validation_indices(
        train_size=len(train_dataset.labels),
        validation_size=checkpoint_metadata["validation_examples"],
        seed=checkpoint_metadata["training_seed"],
    )
    if len(train_indices) != checkpoint_metadata["train_examples"]:
        raise ValueError("Reconstructed Phase 26 train/validation sizes do not match checkpoint metadata.")
    calibration_indices, final_test_indices = split_cifar10_calibration_test_indices(
        test_dataset.labels, calibration_per_class=calibration_per_class, seed=split_seed
    )
    if len(calibration_indices) != 10 * calibration_per_class:
        raise RuntimeError("Calibration split is not class balanced.")

    fashion_images, fashion_labels = load_fashion_mnist_test(ood_root)
    started = time.perf_counter()
    calibration_logits, calibration_labels = _collect_cifar_logits(
        model, test_dataset, calibration_indices, device=device, batch_size=batch_size
    )
    validation_logits, validation_labels = _collect_cifar_logits(
        model, train_dataset, validation_indices, device=device, batch_size=batch_size
    )
    final_logits, final_labels = _collect_cifar_logits(
        model, test_dataset, final_test_indices, device=device, batch_size=batch_size
    )
    fashion_logits = _collect_fashion_logits(model, fashion_images, device=device, batch_size=batch_size)
    inference_seconds = time.perf_counter() - started

    temperature = fit_temperature(calibration_logits, calibration_labels)
    threshold_original = calibrated_confidence_threshold(
        calibration_logits, temperature=1.0, target_id_coverage=target_id_coverage
    )
    threshold_calibrated = calibrated_confidence_threshold(
        calibration_logits, temperature=temperature, target_id_coverage=target_id_coverage
    )
    calibration_original = confidence_metrics(calibration_logits, calibration_labels)
    calibration_scaled = confidence_metrics(calibration_logits / temperature, calibration_labels)
    validation_original = confidence_metrics(validation_logits, validation_labels)
    validation_scaled = confidence_metrics(validation_logits / temperature, validation_labels)
    final_original = confidence_metrics(final_logits, final_labels)
    final_scaled = confidence_metrics(final_logits / temperature, final_labels)
    validation_confidence_original = torch.softmax(validation_logits, dim=1).max(1).values
    validation_confidence_scaled = torch.softmax(validation_logits / temperature, dim=1).max(1).values
    fashion_confidence_original = torch.softmax(fashion_logits, dim=1).max(1).values
    fashion_confidence_scaled = torch.softmax(fashion_logits / temperature, dim=1).max(1).values
    final_confidence_original = torch.softmax(final_logits, dim=1).max(1).values
    final_confidence_scaled = torch.softmax(final_logits / temperature, dim=1).max(1).values
    raw_ood = ood_metrics(
        final_confidence_original, fashion_confidence_original, threshold=threshold_original
    )
    calibrated_ood = ood_metrics(
        final_confidence_scaled, fashion_confidence_scaled, threshold=threshold_calibrated
    )
    prediction_agreement = float(
        (final_logits.argmax(1) == (final_logits / temperature).argmax(1)).float().mean().item()
    )

    cifar_files = [cifar_root / f"data_batch_{index}" for index in range(1, 6)] + [cifar_root / "test_batch"]
    fashion_files = [ood_root / name for name in FASHION_MNIST_TEST_FILES]
    metrics: dict[str, Any] = {
        "phase": 37,
        "method": "scalar temperature scaling; low calibrated max-softmax confidence for OOD",
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_sha,
            "loaded_from_trained_checkpoint": True,
            "metadata": checkpoint_metadata,
        },
        "execution": {
            "device": str(device),
            "batch_size": batch_size,
            "torch_threads": torch.get_num_threads(),
            "inference_seconds_all_splits": inference_seconds,
        },
        "datasets": {
            "cifar10": "Official CIFAR-10 Python archive, existing local copy",
            "fashion_mnist_ood": "Fashion-MNIST official test split, 10,000 grayscale images, MIT-licensed source",
            "sha256": {
                str(path): file_sha256(path) for path in (*cifar_files, *fashion_files)
            },
            "fashion_mnist_label_counts": torch.bincount(fashion_labels.long(), minlength=10).tolist(),
        },
        "split_policy": {
            "phase26_train_validation": "Reconstructed torch.randperm(seed=2026); first 5,000 official train indices are validation, remainder were model training.",
            "calibration": f"{calibration_per_class} examples per CIFAR-10 class from official test_batch; seed={split_seed}.",
            "final_test": "All remaining official test_batch samples; calibration and final-test indices are disjoint.",
            "ood": "Complete official Fashion-MNIST test split; no OOD examples used to fit temperature or threshold.",
            "validation_indices": validation_indices,
            "training_indices": train_indices,
            "calibration_indices_test_batch": calibration_indices,
            "final_test_indices_test_batch": final_test_indices,
        },
        "calibration": {
            "examples": len(calibration_labels),
            "temperature": temperature,
            "target_id_coverage": target_id_coverage,
            "original_ood_threshold": threshold_original,
            "calibrated_ood_threshold": threshold_calibrated,
            "original_metrics_fit_set_diagnostic": calibration_original,
            "calibrated_metrics_fit_set_diagnostic": calibration_scaled,
        },
        "validation": {
            "examples": len(validation_labels),
            "original": validation_original,
            "calibrated": validation_scaled,
            "original_id_false_ood_rate_at_calibration_threshold": float(
                (validation_confidence_original < threshold_original).float().mean().item()
            ),
            "calibrated_id_false_ood_rate_at_calibration_threshold": float(
                (validation_confidence_scaled < threshold_calibrated).float().mean().item()
            ),
        },
        "final_test": {
            "examples": len(final_labels),
            "original": final_original,
            "calibrated": final_scaled,
            "prediction_agreement_after_temperature_scaling": prediction_agreement,
        },
        "ood_test": {
            "dataset": "Fashion-MNIST test",
            "examples": len(fashion_labels),
            "original": raw_ood,
            "calibrated": calibrated_ood,
        },
        "artifacts": {
            "calibration_json": str(artifact_path),
            "metrics_json": str(output_dir / "metrics.json"),
            "reliability_plot": str(output_dir / "reliability.png"),
            "ood_roc_plot": str(output_dir / "ood_roc.png"),
        },
        "limitations": [
            "The final CIFAR-10 test partition is disjoint from calibration in this Phase 37 run. The frozen checkpoint's full official test set had been summarized in earlier phases, so this is not a previously unseen project-level benchmark.",
            "OOD results cover Fashion-MNIST only and should not be generalized to all unfamiliar images or domains.",
            "The fixed 95% ID-coverage threshold is calibrated from ID examples only; validation reports its held-out false-OOD rate.",
        ],
    }

    _save_plots(output_dir, final_logits, final_labels, fashion_logits, temperature)
    artifact = {
        "format_version": 1,
        "method": "temperature_scaling",
        "dataset": "cifar10",
        "temperature": temperature,
        "ood_threshold": threshold_calibrated,
        "target_id_coverage": target_id_coverage,
        "checkpoint_sha256": checkpoint_sha,
        "calibration_phase": 37,
        "calibration_examples": len(calibration_labels),
        "calibration_dataset": "CIFAR-10 official test partition; phase37 calibration subset",
        "calibration_seed": split_seed,
        "ood_dataset": "Fashion-MNIST official test split; MIT license",
    }
    _atomic_json(artifact_path, artifact)
    _atomic_json(output_dir / "metrics.json", metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar-root", type=Path, default=Path("data/raw/images/cifar10"))
    parser.add_argument("--ood-root", type=Path, default=Path("data/raw/ood/fashion_mnist"))
    parser.add_argument("--checkpoint", type=Path, default=Path("src/evox/assets/cifar10_classifier.pt"))
    parser.add_argument(
        "--artifact", type=Path, default=Path("src/evox/assets/cifar10_calibration_phase37.json")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/phase37"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--split-seed", type=int, default=3701)
    parser.add_argument("--calibration-per-class", type=int, default=200)
    parser.add_argument("--target-id-coverage", type=float, default=0.95)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not math.isfinite(args.target_id_coverage) or not 0 < args.target_id_coverage < 1:
        parser.error("--target-id-coverage must be within (0,1)")
    result = run_experiment(
        cifar_root=args.cifar_root,
        ood_root=args.ood_root,
        checkpoint_path=args.checkpoint,
        artifact_path=args.artifact,
        output_dir=args.output_dir,
        device_name=args.device,
        batch_size=args.batch_size,
        split_seed=args.split_seed,
        calibration_per_class=args.calibration_per_class,
        target_id_coverage=args.target_id_coverage,
    )
    print(json.dumps({
        "checkpoint_sha256": result["checkpoint"]["sha256"],
        "temperature": result["calibration"]["temperature"],
        "validation_original": result["validation"]["original"],
        "validation_calibrated": result["validation"]["calibrated"],
        "final_test_original": result["final_test"]["original"],
        "final_test_calibrated": result["final_test"]["calibrated"],
        "ood_original": result["ood_test"]["original"],
        "ood_calibrated": result["ood_test"]["calibrated"],
        "artifacts": result["artifacts"],
    }, indent=2))


if __name__ == "__main__":
    main()
