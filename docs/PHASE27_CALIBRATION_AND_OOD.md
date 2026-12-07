# EVOX-AI — Phase 27: Confidence Calibration & OOD Detection

## 1. Implementation (`src/evox/evaluation/calibration.py`)
- **`TemperatureScaler`:** Post-hoc temperature scaling fitted via LBFGS on a strictly separate calibration/validation split.
- **Metrics:** `expected_calibration_error()` (ECE), `brier_score()`, and `ood_auroc()`.
- **EVOX Integration (`src/evox/core.py`, `src/evox/deployment/ui.py`):** `EVOXPrediction.is_ood` flags low-confidence predictions below `ood_threshold` (`0.4` default) and displays an OOD warning badge in the Streamlit UI.

## 2. Running Experiments
```powershell
python scripts/run_phase27_experiments.py
```
