"""Train and benchmark EVOX's CIFAR-10 classifier on the official Python archive."""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from evox.vision import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, CIFAR10Classifier


class CIFAR10TensorDataset(Dataset):
    """In-memory uint8 dataset read from the official CIFAR-10 Python files."""

    def __init__(self, root: Path, split: str) -> None:
        files = [root / f"data_batch_{index}" for index in range(1, 6)] if split == "train" else [root / "test_batch"]
        arrays: list[np.ndarray] = []
        labels: list[int] = []
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(f"Missing CIFAR-10 batch: {path}")
            with path.open("rb") as stream:
                payload = pickle.load(stream, encoding="bytes")
            data = payload.get(b"data", payload.get("data"))
            batch_labels = payload.get(b"labels", payload.get("labels"))
            array = np.asarray(data)
            if array.ndim != 2 or array.shape[1] != 3072 or array.dtype != np.uint8 or len(array) != len(batch_labels):
                raise ValueError(f"Malformed CIFAR-10 batch: {path}")
            arrays.append(array.reshape(-1, 3, 32, 32))
            labels.extend(int(label) for label in batch_labels)
        self.images = torch.from_numpy(np.concatenate(arrays))
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


def normalized(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)
    return (images.to(device=device, dtype=torch.float32).div_(255.0) - mean) / std


def evaluate(model: CIFAR10Classifier, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    count = correct = top5_correct = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = normalized(images, device), labels.to(device)
            logits = model(images)
            loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
            correct += int((logits.argmax(1) == labels).sum())
            top5_correct += int((logits.topk(5, dim=1).indices == labels[:, None]).any(1).sum())
            count += len(labels)
    return {"loss": loss_sum / count, "accuracy": correct / count, "top5_accuracy": top5_correct / count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/images/cifar10"))
    parser.add_argument("--output", type=Path, default=Path("src/evox/assets/cifar10_classifier.pt"))
    parser.add_argument("--report", type=Path, default=Path("experiments/phase26/cifar10_report.json"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch runtime has no CUDA support.")
    train_all = CIFAR10TensorDataset(args.data_root, "train")
    test = CIFAR10TensorDataset(args.data_root, "test")
    split_rng = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(len(train_all), generator=split_rng).tolist()
    train_idx, val_idx = permutation[5000:], permutation[:5000]
    train_loader = DataLoader(Subset(train_all, train_idx), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(train_all, val_idx), batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

    model = CIFAR10Classifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_val = -1.0
    history: list[dict[str, float]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        loss_sum = correct = count = 0
        for images, labels in train_loader:
            images, labels = normalized(images, device), labels.to(device)
            flip = torch.rand(len(images), device=device) < 0.5
            images[flip] = images[flip].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            count += len(labels)
            loss_sum += float(loss.detach()) * len(labels)
            correct += int((logits.detach().argmax(1) == labels).sum())
        scheduler.step()
        validation = evaluate(model, val_loader, device)
        record = {"epoch": epoch + 1, "train_loss": loss_sum / count, "train_accuracy": correct / count, "validation": validation}
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation["accuracy"] > best_val:
            best_val = validation["accuracy"]
            torch.save({
                "format_version": 1, "dataset": "cifar10", "classes": list(CIFAR10_CLASSES),
                "mean": list(CIFAR10_MEAN), "std": list(CIFAR10_STD), "model_state_dict": model.cpu().state_dict(),
                "training": {"seed": args.seed, "epochs": args.epochs, "best_epoch": epoch + 1,
                             "batch_size": args.batch_size, "train_examples": len(train_idx),
                             "validation_examples": len(val_idx), "optimizer": "AdamW",
                             "augmentation": "random horizontal flip", "device": str(device)},
                "validation": validation,
            }, args.output)
            model.to(device)

    train_seconds = time.perf_counter() - started
    checkpoint = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device)
    model.eval()
    probe = normalized(test.images[: min(100, len(test))], device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latencies = []
    with torch.inference_mode():
        for _ in range(5):
            model(probe)
        for _ in range(20):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tick = time.perf_counter()
            model(probe)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - tick) * 1000 / len(probe))
    report = {
        "phase": "26", "dataset": "CIFAR-10 official Python archive",
        "split_policy": "45,000 train / 5,000 validation from official train; official 10,000 test evaluated once",
        "seed": args.seed, "device": str(device), "cuda_available": torch.cuda.is_available(),
        "python": platform.python_version(), "torch": torch.__version__,
        "epochs_completed": len(history), "best_epoch": checkpoint["training"]["best_epoch"],
        "training_seconds": train_seconds, "validation": checkpoint["validation"],
        "official_test": test_metrics, "batch_100_latency_ms_per_image_median": float(np.median(latencies)),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint": str(args.output), "checkpoint_bytes": args.output.stat().st_size,
        "history": history,
        "benchmark_context": {
            "phase11_small_subset": {"test_accuracy": 0.38, "test_samples": 1000},
            "phase10_smoke": {"test_accuracy": 0.103, "test_samples": 1000},
            "caveat": "Previous reports used a different 1,000-example subset and architecture; comparisons are descriptive, not like-for-like.",
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("official_test", "best_epoch", "training_seconds", "batch_100_latency_ms_per_image_median", "checkpoint_bytes")}, indent=2))


if __name__ == "__main__":
    main()
