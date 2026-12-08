# EVOX-AI — Phase 27: Confidence Calibration & OOD Detection

Phase 27 introduced scalar temperature scaling and confidence-based OOD helpers.
Its original `scripts/run_phase27_experiments.py` and saved
`experiments/phase27/comparison.json` are **not valid trained-model
measurements**: they use a newly initialized random encoder/head and synthetic
uniform noise. Do not cite those numbers for the trained CIFAR-10 classifier.

## Corrected trained-checkpoint evaluation

Phase 37 supersedes the original Phase 27 experiment. It loads and hash-binds
the trained Phase 26 checkpoint, reconstructs its separate validation split,
fits temperature only on a disjoint 2,000-example CIFAR-10 calibration subset,
and reserves the other 8,000 official test examples for final evaluation. The
official Fashion-MNIST test split is used as real OOD data. Exact protocol,
split caveats, measured ECE/NLL/Brier/AUROC, and plots are in
[Phase 37 report](PHASE37_RELIABLE_IMAGE_CALIBRATION_OOD.md) and
[machine-readable results](PHASE37_CALIBRATION_OOD_METRICS.json).

Phase 37 measured final-test ECE `0.02275 → 0.00968`, NLL `0.59386 → 0.59164`,
and Brier `0.29070 → 0.28977`, with accuracy unchanged at `79.41%`. OOD AUROC
was only `0.68157` before scaling and `0.67883` after it; at the selected 95%
ID-coverage threshold, only `12.26%` of Fashion-MNIST examples were flagged.
This is limited evidence and does not validate robust OOD detection for
arbitrary unfamiliar images.

The checkpoint-bound artifact is
`src/evox/assets/cifar10_calibration_phase37.json`. EVOX core, FastAPI and
Streamlit load calibrated confidence only when the artifact SHA-256 matches
the configured trained checkpoint. Missing files or a checkpoint mismatch
must remain visible as unavailable/error states.

## Original implementation history

- `src/evox/evaluation/calibration.py` contains the original temperature,
  ECE/Brier and OOD metric primitives.
- The old experiment command below is retained as historical code only. It
  must not be used to generate claimed CIFAR-10 checkpoint metrics.

```powershell
python scripts/run_phase27_experiments.py
```
