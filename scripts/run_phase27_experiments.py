"""Phase 27 confidence calibration (temperature scaling) and OOD detection on CIFAR-10."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import CIFAR10Adapter
from evox.encoders.image import ImageEncoder
from evox.evaluation.calibration import (
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
    ood_auroc,
)
from evox.utils.reproducibility import set_seed


def main() -> None:
    set_seed(2026)
    adapter = CIFAR10Adapter("data/raw/images/cifar10")
    tr_all = adapter.load_tensors(split="train", limit=1000, seed=2026)
    te_all = adapter.load_tensors(split="test", limit=500, seed=2026)

    x_tr = torch.stack([t.float() / 255.0 for _, t in tr_all[:800]])
    y_tr = torch.tensor([s.label for s, _ in tr_all[:800]], dtype=torch.long)
    x_cal = torch.stack([t.float() / 255.0 for _, t in tr_all[800:]])
    y_cal = torch.tensor([s.label for s, _ in tr_all[800:]], dtype=torch.long)
    x_te = torch.stack([t.float() / 255.0 for _, t in te_all])
    y_te = torch.tensor([s.label for s, _ in te_all], dtype=torch.long)

    enc = ImageEncoder(input_size=(32, 32), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True, use_residual=True)
    head = nn.Linear(64, 10)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)

    for _ in range(8):
        enc.train()
        head.train()
        for bx, by in loader:
            opt.zero_grad()
            crit(head(enc(bx)), by).backward()
            opt.step()

    enc.eval()
    head.eval()
    with torch.no_grad():
        cal_logits = head(enc(x_cal))
        te_logits = head(enc(x_te))
        ood_x = torch.rand_like(x_te)
        ood_logits = head(enc(ood_x))

    probs_before = torch.softmax(te_logits, dim=-1)
    ood_probs_before = torch.softmax(ood_logits, dim=-1)

    scaler = TemperatureScaler()
    fitted_temp = scaler.fit(cal_logits, y_cal)

    with torch.no_grad():
        probs_after = torch.softmax(scaler(te_logits), dim=-1)
        ood_probs_after = torch.softmax(scaler(ood_logits), dim=-1)

    results = {
        "dataset": "cifar10",
        "splits": {"train": 800, "calibration": 200, "test": 500},
        "fitted_temperature": fitted_temp,
        "before_calibration": {
            "ece": expected_calibration_error(probs_before, y_te),
            "brier": brier_score(probs_before, y_te),
            "ood_auroc": ood_auroc(probs_before, ood_probs_before),
        },
        "after_calibration": {
            "ece": expected_calibration_error(probs_after, y_te),
            "brier": brier_score(probs_after, y_te),
            "ood_auroc": ood_auroc(probs_after, ood_probs_after),
        },
    }
    out_dir = Path("experiments/phase27")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
