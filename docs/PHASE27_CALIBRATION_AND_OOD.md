# EVOX-AI — Phase 27: Confidence Calibration & OOD Detection

## Evaluation and Artifact Status (Corrected in Phase 36)

The existing `scripts/run_phase27_experiments.py` and
`experiments/phase27/comparison.json` do **not** validate calibration/OOD behavior
for the Phase 26 CIFAR-10 checkpoint. The script initializes a fresh, randomly
initialized `ImageEncoder` and classification head, and uses uniform random
noise as OOD input. Its saved ECE/Brier/AUROC values must not be attributed to
the trained image model. No checkpoint-bound Phase 27 calibration artifact is
present in the repository/runtime, so calibrated confidence and image OOD
warnings are currently unavailable. A valid calibration run needs a disjoint
calibration partition and a documented, representative OOD dataset.

## 1. Implementation (`src/evox/evaluation/calibration.py`)
- **`TemperatureScaler`:** Post-hoc temperature scaling fitted via LBFGS on a strictly separate calibration/validation split.
- **Metrics:** `expected_calibration_error()` (ECE), `brier_score()`, and `ood_auroc()`.
- **EVOX Integration (`src/evox/core.py`, `src/evox/deployment/ui.py`):** `EVOXPrediction.is_ood` flags low-confidence predictions below `ood_threshold` (`0.4` default) and displays an OOD warning badge in the Streamlit UI.

## 2. Running Experiments
```powershell
python scripts/run_phase27_experiments.py
```
