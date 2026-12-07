"""Phase 34: 5-task Split CIFAR-10 continual learning benchmark."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, transforms

from evox.learning.continual import EWC, RetentionMetrics, lwf_distillation_loss
from evox.learning.continual_advanced import ClassBalancedReplayBuffer, OnlineEWC

OUT_DIR = Path("experiments/phase34")
SEED = 42
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_split_cifar10(max_train_per_task: int = 500, max_test_per_task: int = 100):
    tf = transforms.ToTensor()
    train_ds = datasets.CIFAR10(root="data/raw/images/cifar10", train=True, download=True, transform=tf)
    test_ds = datasets.CIFAR10(root="data/raw/images/cifar10", train=False, download=True, transform=tf)

    task_data = []
    for c0, c1 in TASKS:
        tr_idx = [i for i, y in enumerate(train_ds.targets) if y in (c0, c1)][:max_train_per_task]
        te_idx = [i for i, y in enumerate(test_ds.targets) if y in (c0, c1)][:max_test_per_task]
        tr_x = torch.stack([train_ds[i][0] for i in tr_idx])
        tr_y = torch.tensor([train_ds[i][1] for i in tr_idx], dtype=torch.long)
        te_x = torch.stack([test_ds[i][0] for i in te_idx])
        te_y = torch.tensor([test_ds[i][1] for i in te_idx], dtype=torch.long)
        task_data.append((tr_x, tr_y, te_x, te_y))
    return task_data


def run_method(method: str, task_data: list, epochs: int = 2, batch_size: int = 32) -> dict:
    torch.manual_seed(SEED)
    model = SmallCNN(num_classes=10)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    ewc = None
    if method == "ewc":
        ewc = EWC(model, strength=20.0)
    elif method in ("online_ewc", "hybrid"):
        ewc = OnlineEWC(model, strength=20.0, gamma=0.9)

    replay = None
    if method in ("class_balanced_replay", "hybrid"):
        replay = ClassBalancedReplayBuffer(capacity=200, seed=SEED)

    teacher = None
    acc_matrix: list[list[float]] = []
    t0 = time.perf_counter()

    for t_idx, (tr_x, tr_y, _, _) in enumerate(task_data):
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(tr_x))
            for start in range(0, len(tr_x), batch_size):
                idx = perm[start : start + batch_size]
                bx, by = tr_x[idx], tr_y[idx]

                if replay is not None and len(replay) > 0:
                    rep = replay.sample(min(16, len(replay)))
                    rx = torch.stack([r[0] for r in rep])
                    ry = torch.tensor([r[1] for r in rep], dtype=torch.long)
                    bx = torch.cat([bx, rx], dim=0)
                    by = torch.cat([by, ry], dim=0)

                logits = model(bx)
                loss = F.cross_entropy(logits, by)
                if ewc is not None and t_idx > 0:
                    loss = loss + ewc.penalty(model)
                if method == "lwf" and teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(bx)
                    loss = loss + lwf_distillation_loss(logits, t_logits, temperature=2.0)

                opt.zero_grad()
                loss.backward()
                opt.step()

        if replay is not None:
            for i in range(len(tr_x)):
                replay.add(tr_x[i], int(tr_y[i].item()), split="train")

        if ewc is not None:
            batches = [(tr_x[i : i + batch_size], tr_y[i : i + batch_size]) for i in range(0, len(tr_x), batch_size)]
            ewc.estimate(model, batches, lambda m, b: F.cross_entropy(m(b[0]), b[1]), max_batches=5)

        if method == "lwf":
            teacher = copy.deepcopy(model).eval()

        # Evaluate on all seen tasks 0..t_idx
        model.eval()
        row = []
        with torch.no_grad():
            for eval_idx in range(t_idx + 1):
                _, _, te_x, te_y = task_data[eval_idx]
                acc = (model(te_x).argmax(dim=-1) == te_y).float().mean().item()
                row.append(round(acc, 4))
        acc_matrix.append(row)

    train_seconds = time.perf_counter() - t0
    summary = RetentionMetrics(acc_matrix).summary()
    return {
        "method": method,
        "accuracy_matrix": acc_matrix,
        "average_accuracy": round(summary["average_accuracy"], 4),
        "average_forgetting": round(summary["average_forgetting"], 4),
        "backward_transfer": round(summary["backward_transfer"], 4),
        "train_seconds": round(train_seconds, 3),
        "replay_items": len(replay) if replay is not None else 0,
        "replay_memory_bytes": (len(replay) * 3 * 32 * 32 * 4) if replay is not None else 0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    task_data = load_split_cifar10()
    methods = ["naive", "ewc", "online_ewc", "lwf", "class_balanced_replay", "hybrid"]
    results = {m: run_method(m, task_data) for m in methods}
    (OUT_DIR / "continual_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
