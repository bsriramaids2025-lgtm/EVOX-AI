# Phase 37 — Reliable Image Calibration and OOD Validation

**Baseline:** `3d886ba49142bbd241a148b42fff2ee87b845055` (Phase 36)
**Checkpoint:** Phase 26 CIFAR-10, SHA-256
`03c53cf2a14f961b0b9aaa1487c6882c863a929539aef86a37be0d4586c4793a`
**Run:** Python 3.11.15, CPU, PyTorch; seed 3701 for calibration/test partitioning.

## Protocol and leakage controls

The experiment loads `src/evox/assets/cifar10_classifier.pt` using
`load_cifar10_checkpoint`; it verifies the Phase 26 training metadata (seed
2026, 45,000 training examples, 5,000 validation examples). It never creates,
trains, or evaluates a randomly initialized classifier.

The Phase 26 `torch.randperm(50_000, seed=2026)` split is reconstructed exactly:
the first 5,000 official training-partition indices are validation examples,
and the other 45,000 are the checkpoint's training examples. From the separate
official CIFAR-10 test batch, a class-stratified split reserves 200 examples
per class (2,000 total) for temperature/threshold fitting; all remaining 800
per class (8,000 total) are Phase 37 final-test examples. The index arrays are
recorded in the ignored full run output `experiments/phase37/metrics.json`.
Validation and final-test labels are not used to fit temperature or thresholds.

The checkpoint's full official CIFAR-10 test partition was summarized in
Phases 26 and 36 before this run. Phase 37's calibration and final-test indices
are strictly disjoint from one another and from validation, but the final-test
subset is therefore **not a previously unseen project-level benchmark**.
The checkpoint remained frozen and no final-test labels were used for fitting.

OOD evaluation uses the complete 10,000-image Fashion-MNIST test split. Only
the official test archives were acquired: the image gzip is 4,422,102 bytes
and the labels gzip is 5,148 bytes. They match the official MD5 checksums
(`bef4ecab320f06d8554ea6380940ec79` and
`bb300cfdad3c16e7a12a480ee83cd310`). The official
[dataset README](https://github.com/zalandoresearch/fashion-mnist/blob/master/README.md)
identifies the dataset under the MIT license and lists these test files and
checksums; preserve its [license notice](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE)
if redistributing the data. This dataset was used only as OOD evaluation data;
its labels and predictions were not used to fit temperature or the threshold.

No experiment code downloads data. The verified local files are ignored by
Git under `data/raw/ood/fashion_mnist/`. The Phase 37 helper refuses missing,
wrong-checksum, truncated, or unexpected IDX files.

## Calibration method

One positive scalar temperature is fit by LBFGS to CIFAR-10 calibration-set
cross-entropy. Probabilities are `softmax(logits / T)`. ECE uses 15 equal-width
top-label confidence bins; Brier score is the mean sum of squared multiclass
probability errors; NLL is mean cross-entropy. Temperature scaling preserves
the predicted class for every sample.

OOD scores use negative maximum softmax confidence. The OOD warning threshold
is the 5th percentile of **calibrated calibration-ID** confidence, with a
strict `< threshold` decision targeting 95% ID coverage. Validation checks the
resulting ID false-OOD rate; final test metrics and OOD AUROC are report-only.

## Measured results

The table compares original and temperature-scaled probabilities on held-out
validation and final-test subsets. Values are measured by this run; lower is
better for NLL, ECE and Brier.

| Partition | Examples | State | Accuracy | NLL | ECE | Brier | Mean max confidence |
|---|---:|---|---:|---:|---:|---:|---:|
| CIFAR-10 validation | 5,000 | Original | 80.06% | 0.56374 | 0.02653 | 0.27752 | 0.77744 |
| CIFAR-10 validation | 5,000 | Calibrated | 80.06% | 0.56008 | 0.00698 | 0.27623 | 0.79861 |
| CIFAR-10 final test | 8,000 | Original | 79.41% | 0.59386 | 0.02275 | 0.29070 | 0.77278 |
| CIFAR-10 final test | 8,000 | Calibrated | 79.41% | 0.59164 | 0.00968 | 0.28977 | 0.79478 |

Fitted temperature: **0.905331**. Final-test class predictions agreed before
and after scaling for **100%** of examples, as expected for scalar temperature
scaling. The OOD threshold is 0.405693 calibrated (0.385076 original).

| OOD evaluation against CIFAR-10 final test | AUROC | ID false-OOD rate | Fashion-MNIST detected as OOD |
|---|---:|---:|---:|
| Original maximum softmax confidence | 0.68157 | 5.29% | 12.42% |
| Temperature-scaled confidence | 0.67883 | 5.35% | 12.26% |

The 95% target is derived from the calibration-ID subset. Validation observed
5.46% false-OOD rate after scaling. The measured AUROC is modest and scaling
slightly reduced it; at the chosen operating threshold only 12.26% of
Fashion-MNIST examples were flagged. **This is not reliable broad OOD
detection.** Temperature scaling improved ECE/NLL/Brier here but does not
meaningfully improve the tested OOD separation.

Evaluation over 25,000 examples took **16.45 seconds** on CPU with batch size
256 and six PyTorch threads. No classifier training was performed.

## Artifacts and application integration

- Checkpoint-bound calibration: `src/evox/assets/cifar10_calibration_phase37.json`.
- Full metrics, all split indices, dataset/checkpoint hashes and execution
  metadata (local, ignored): `experiments/phase37/metrics.json`.
- Committed compact measured summary:
  [PHASE37_CALIBRATION_OOD_METRICS.json](PHASE37_CALIBRATION_OOD_METRICS.json).
- [Reliability plot](assets/phase37_reliability.png) and
  [OOD ROC plot](assets/phase37_ood_roc.png).

The artifact stores temperature, target coverage, calibrated confidence
threshold, calibration source/split seed, and checkpoint SHA-256. EVOX loads it
only when its digest matches the trained checkpoint. The core's
`predict_image()` retains original confidence and returns calibrated
confidence, temperature and OOD decision. FastAPI exposes those fields;
Streamlit shows both confidences and the OOD warning. Generic multimodal fusion
predictions remain untrained and are not covered by this artifact.

## Reproduction

The Phase 37 runner never downloads data and defaults to CPU:

```powershell
python scripts/run_phase37_calibration.py --device cpu
```

Required local inputs:

- Phase 26 checkpoint at `src/evox/assets/cifar10_classifier.pt`.
- CIFAR-10 Python archive at `data/raw/images/cifar10/`.
- The two official Fashion-MNIST test files at
  `data/raw/ood/fashion_mnist/` (the repository page provides links).

Outputs default to `experiments/phase37/` plus the checkpoint-bound calibration
JSON in `src/evox/assets/`. Set `--cifar-root`, `--ood-root`, `--checkpoint`,
`--artifact`, or `--output-dir` to use different local paths. Rerunning writes
fresh measurements and plots from the unchanged split seed and files.
