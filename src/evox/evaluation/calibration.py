"""Confidence calibration (temperature scaling) and OOD detection for EVOX-AI."""

from __future__ import annotations

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted strictly on a held-out calibration/validation split."""

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        if init_temperature <= 0:
            raise ValueError("init_temperature must be positive.")
        self.log_temp = nn.Parameter(torch.log(torch.tensor([init_temperature], dtype=torch.float32)))

    @property
    def temperature(self) -> float:
        return float(self.log_temp.exp().item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_temp.exp().clamp_min(1e-4)

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 50) -> float:
        """Fit temperature on validation/calibration logits using NLL."""
        opt = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            loss = F.cross_entropy(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        opt.step(_closure)
        return self.temperature


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability predictions."""
    confs, preds = probs.max(dim=-1)
    accs = preds.eq(labels).float()
    ece = torch.zeros((), dtype=torch.float32)
    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if in_bin.any():
            prop = in_bin.float().mean()
            ece += torch.abs(accs[in_bin].mean() - confs[in_bin].mean()) * prop
    return float(ece.item())


def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute multiclass Brier score."""
    num_classes = probs.shape[-1]
    one_hot = F.one_hot(labels, num_classes=num_classes).float()
    return float(((probs - one_hot) ** 2).sum(dim=-1).mean().item())


def ood_auroc(id_probs: torch.Tensor, ood_probs: torch.Tensor) -> float:
    """Compute AUROC for separating in-distribution (1) vs OOD (0) using max softmax prob."""
    id_scores = id_probs.max(dim=-1).values.detach().cpu().numpy()
    ood_scores = ood_probs.max(dim=-1).values.detach().cpu().numpy()
    y_true = [1] * len(id_scores) + [0] * len(ood_scores)
    y_score = list(id_scores) + list(ood_scores)
    return float(roc_auc_score(y_true, y_score))
