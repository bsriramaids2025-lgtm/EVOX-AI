"""Phase 30: 5-seed CIFAR-10 vision evaluation, calibration, and generalization."""

import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import CIFAR10Adapter
from evox.encoders.image import ImageEncoder
from evox.evaluation.calibration import TemperatureScaler, brier_score, expected_calibration_error
from evox.evaluation.metrics import compute_classification_metrics
from evox.utils.reproducibility import set_seed

SEEDS = [2024, 2025, 2026, 2027, 2028]


def _run_seed(seed: int, x_tr, y_tr, x_val, y_val, x_te, y_te) -> dict:
    set_seed(seed)
    enc = ImageEncoder(input_size=(32, 32), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True, use_residual=True)
    head = nn.Linear(64, 10)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)

    t0 = time.perf_counter()
    for _ in range(8):
        enc.train()
        head.train()
        for bx, by in loader:
            opt.zero_grad()
            crit(head(enc(bx)), by).backward()
            opt.step()
    train_sec = time.perf_counter() - t0

    enc.eval()
    head.eval()
    with torch.no_grad():
        val_logits = head(enc(x_val))
        t1 = time.perf_counter()
        te_logits = head(enc(x_te))
        infer_ms = ((time.perf_counter() - t1) / len(x_te)) * 1000.0

    probs_before = torch.softmax(te_logits, dim=-1)
    scaler = TemperatureScaler()
    temp = scaler.fit(val_logits, y_val)
    with torch.no_grad():
        probs_after = torch.softmax(scaler(te_logits), dim=-1)

    top1 = te_logits.argmax(dim=-1).tolist()
    top5 = torch.topk(te_logits, k=5, dim=-1).indices.tolist()
    y_true = y_te.tolist()
    top5_acc = sum(1 for yt, tp in zip(y_true, top5) if yt in tp) / len(y_true)
    cls_m = compute_classification_metrics(y_true, top1, average="macro")

    return {
        "seed": seed,
        "accuracy": cls_m["accuracy"],
        "top5_accuracy": top5_acc,
        "precision": cls_m["precision"],
        "recall": cls_m["recall"],
        "f1": cls_m["f1"],
        "ece_before": expected_calibration_error(probs_before, y_te),
        "ece_after": expected_calibration_error(probs_after, y_te),
        "brier_before": brier_score(probs_before, y_te),
        "brier_after": brier_score(probs_after, y_te),
        "fitted_temperature": temp,
        "training_seconds": train_sec,
        "avg_inference_ms": infer_ms,
    }


def main() -> None:
    adapter = CIFAR10Adapter("data/raw/images/cifar10")
    tr_all = adapter.load_tensors(split="train", limit=1000, seed=2026)
    te_all = adapter.load_tensors(split="test", limit=500, seed=2026)

    x_tr = torch.stack([t.float() / 255.0 for _, t in tr_all[:800]])
    y_tr = torch.tensor([s.label for s, _ in tr_all[:800]], dtype=torch.long)
    x_val = torch.stack([t.float() / 255.0 for _, t in tr_all[800:]])
    y_val = torch.tensor([s.label for s, _ in tr_all[800:]], dtype=torch.long)
    x_te = torch.stack([t.float() / 255.0 for _, t in te_all])
    y_te = torch.tensor([s.label for s, _ in te_all], dtype=torch.long)

    per_seed = [_run_seed(s, x_tr, y_tr, x_val, y_val, x_te, y_te) for s in SEEDS]
    keys = ["accuracy", "top5_accuracy", "f1", "ece_before", "ece_after", "brier_before", "brier_after", "training_seconds", "avg_inference_ms"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in per_seed]
        mean = statistics.mean(vals)
        std = statistics.stdev(vals)
        ci95 = 1.96 * std / math.sqrt(len(vals))
        summary[k] = {"mean": mean, "std": std, "ci95": ci95}

    out = {"dataset": "cifar10", "seeds": SEEDS, "per_seed": per_seed, "summary": summary}
    out_dir = Path("experiments/phase30")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "multiseed_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
