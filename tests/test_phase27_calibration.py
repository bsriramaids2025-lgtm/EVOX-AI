import torch

from evox import EVOX
from evox.evaluation.calibration import (
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
    ood_auroc,
)


def test_temperature_scaler_ece_brier_and_ood_auroc() -> None:
    logits = torch.tensor([[5.0, 0.1], [0.1, 5.0], [4.0, 0.2], [0.2, 4.0]])
    labels = torch.tensor([0, 1, 0, 1])

    scaler = TemperatureScaler()
    temp = scaler.fit(logits, labels)
    assert temp > 0

    probs = torch.softmax(scaler(logits), dim=-1)
    ece = expected_calibration_error(probs, labels)
    brier = brier_score(probs, labels)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier <= 2.0

    ood_probs = torch.tensor([[0.51, 0.49], [0.5, 0.5]])
    auroc = ood_auroc(probs, ood_probs)
    assert auroc == 1.0


def test_evox_prediction_includes_ood_flag() -> None:
    model = EVOX.from_config("configs/evox.yaml")
    model.ood_threshold = 0.99
    res = model.predict(image=torch.rand(1, 3, 64, 64))
    assert res.is_ood == [True]
