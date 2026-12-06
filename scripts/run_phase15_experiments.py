"""Phase 15 sequential continual-learning strategy comparison on Split-CIFAR-10."""

import copy
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import CIFAR10Adapter
from evox.encoders.image import ImageEncoder
from evox.evaluation.metrics import compute_classification_metrics
from evox.learning.continual import (
    EWC,
    ContinualLearningConfig,
    ReplayBuffer,
    RetentionMetrics,
    lwf_distillation_loss,
)
from evox.utils.reproducibility import set_seed


class SplitCIFARModel(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.encoder = ImageEncoder(
            input_size=(32, 32),
            channels=(16, 32, 64),
            feature_dim=64,
            use_batchnorm=True,
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def _filter_classes(pairs, classes: tuple[int, ...]):
    xs, ys, samples = [], [], []
    for sample, tensor in pairs:
        if sample.label in classes:
            xs.append(tensor.float() / 255.0)
            ys.append(int(sample.label))
            samples.append(sample)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long), samples


def _eval_model(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    model.eval()
    with torch.no_grad():
        preds = model(x).argmax(dim=-1).tolist()
    return compute_classification_metrics(y.tolist(), preds, average="macro")


def run_strategy(strategy: str, cfg: ContinualLearningConfig, task_data: dict) -> dict:
    set_seed(cfg.seed)
    model = SplitCIFARModel(num_classes=4)
    crit = nn.CrossEntropyLoss()
    replay = ReplayBuffer(capacity=cfg.replay_capacity, seed=cfg.seed)
    ewc: EWC | None = None
    teacher: nn.Module | None = None

    acc_matrix: list[list[float]] = []
    t0 = time.perf_counter()

    for task_idx, classes in enumerate([(0, 1), (2, 3)]):
        x_tr, y_tr, s_tr = task_data[task_idx]["train"]
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)

        for _ in range(cfg.epochs_per_task):
            model.train()
            loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=cfg.batch_size, shuffle=True)
            for bx, by in loader:
                if strategy in {"replay", "replay_ewc"} and len(replay) > 0:
                    rep_items = replay.sample(min(len(replay), bx.shape[0] // 2))
                    rx = torch.stack([item[1][0] for item in rep_items])
                    ry = torch.tensor([item[1][1] for item in rep_items], dtype=torch.long)
                    bx = torch.cat([bx, rx], dim=0)
                    by = torch.cat([by, ry], dim=0)

                opt.zero_grad()
                logits = model(bx)
                loss = crit(logits, by)
                if strategy in {"ewc", "replay_ewc"} and ewc is not None:
                    loss = loss + ewc.penalty(model)
                if strategy == "lwf" and teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(bx)
                    loss = loss + cfg.lwf_weight * lwf_distillation_loss(
                        logits, t_logits, temperature=cfg.lwf_temperature
                    )
                loss.backward()
                opt.step()

        # Post-task updates
        if strategy in {"replay", "replay_ewc"}:
            for i in range(len(s_tr)):
                replay.add(s_tr[i], (x_tr[i], int(y_tr[i].item())), split="train")

        if strategy in {"ewc", "replay_ewc"}:
            ewc = EWC(model, strength=cfg.ewc_strength)
            est_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=cfg.batch_size)
            ewc.estimate(
                model,
                est_loader,
                lambda m, b: crit(m(b[0]), b[1]),
                max_batches=cfg.ewc_fisher_max_batches,
            )

        if strategy == "lwf":
            teacher = copy.deepcopy(model).eval()
            for p in teacher.parameters():
                p.requires_grad = False

        row = []
        for eval_idx in range(task_idx + 1):
            x_te, y_te, _ = task_data[eval_idx]["test"]
            row.append(_eval_model(model, x_te, y_te)["accuracy"])
        acc_matrix.append(row)

    elapsed = time.perf_counter() - t0
    summary = RetentionMetrics(acc_matrix).summary()
    return {
        "strategy": strategy,
        "accuracy_matrix": acc_matrix,
        "summary": summary,
        "training_seconds": elapsed,
    }


def main() -> None:
    cfg = ContinualLearningConfig.from_yaml("configs/continual_learning.yaml")
    adapter = CIFAR10Adapter("data/raw/images/cifar10")
    train_pairs = adapter.load_tensors(split="train", limit=1000, seed=cfg.seed)
    test_pairs = adapter.load_tensors(split="test", limit=400, seed=cfg.seed)

    task_data = {
        0: {"train": _filter_classes(train_pairs, (0, 1)), "test": _filter_classes(test_pairs, (0, 1))},
        1: {"train": _filter_classes(train_pairs, (2, 3)), "test": _filter_classes(test_pairs, (2, 3))},
    }

    results = {}
    for strat in ("finetune", "replay", "ewc", "lwf", "replay_ewc"):
        results[strat] = run_strategy(strat, cfg, task_data)

    out_dir = Path("experiments/phase15")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
