# Phase 26: Real Image Intelligence and Trained Vision Model

Phase 26 adds a CIFAR-10 classifier trained from scratch on the official Python
archive, an inference path attached to the EVOX core, and an image experience in
the Streamlit application. The application reports the predicted class,
confidence, top five probabilities, and model latency. Uploaded previews and the
ten most recent predictions are kept in the current Streamlit session.

## Train and evaluate

The script reads the official Python batches directly. It uses a deterministic
45,000/5,000 train/validation split from the 50,000 official training images and
the official 10,000-image test split. The test split is used only after model
selection. The compact convolutional network is trained from random initialization
with AdamW and random horizontal flip augmentation.

```powershell
python scripts/train_cifar10_vision.py --device auto --epochs 8
```

`auto` selects CUDA when the installed PyTorch supports it and otherwise uses
CPU. The default batch size is 128. Training writes a portable model checkpoint
to `src/evox/assets/cifar10_classifier.pt` and metrics/provenance to
`experiments/phase26/cifar10_report.json`. Override paths and training settings
with `--data-root`, `--output`, `--report`, `--epochs`, `--batch-size`, `--seed`,
and `--device`.

The checkpoint is wired by `image_checkpoint_path` in `configs/evox.yaml`.
`EVOX.from_config()` loads it when present; `EVOX.predict_image()` accepts one
normalized `(1, 3, 32, 32)` image. `evox.vision.preprocess_image()` decodes EXIF
orientation, converts grayscale/alpha inputs to RGB, resizes to CIFAR-10 size,
and applies the training channel statistics. The existing generic multimodal
`EVOX.predict()` interface is unchanged.

## Benchmark status

Fill this table from the generated report after an actual training run. The
Phase 10 and Phase 11 results below are context only: they used a different
1,000-example test subset and cannot support a like-for-like accuracy claim.

| Run | Train/validation/test | Best epoch | Official test accuracy | Test top-5 | Training seconds | Median batch-100 ms/image |
|---|---|---:|---:|---:|---:|---:|
| Phase 26 (CPU, seed 2026) | 45,000 / 5,000 / 10,000 | 8 | 0.7934 | 0.9912 | 771.95 | 0.7224 |
| Phase 11 context | bounded sample / bounded validation / 1,000 | — | 0.380 | — | 16.41 | — |
| Phase 10 smoke context | 824 / 176 / 1,000 | — | 0.103 | — | 2.47 | — |

The Phase 26 result used the complete official test set and a best-validation
checkpoint from the complete official training partition. CPU-only PyTorch was
available; CUDA was unavailable. The 0.7224 ms/image figure is batched model
latency for batch size 100 and excludes image decoding/preprocessing. Prior
Phase 10/11 accuracy values use different bounded test subsets and are shown
only as historical context. The local machine report is at
`experiments/phase26/cifar10_report.json` (local experiment reports remain
git-ignored).

## Verification

`tests/test_phase26_image_intelligence.py` covers image decoding and
normalization, invalid inputs, model shapes, ranked top-five confidence,
checkpoint validation/loading, core integration, and the Streamlit backend
helper. Full training and official-test results are recorded only after running
the command above with the CIFAR-10 archive available.

## Project progress and roadmap

- Phase 25.1 complete: trained AG News text inference and application audit.
- Phase 26 implementation: real CIFAR-10 classification and image upload UI;
  training results are recorded from the generated report.
- Suggested next phase (27): calibrated confidence and out-of-distribution
  detection for uploaded images, with a disjoint real-image evaluation set.
- Later work: reproducible multi-seed CIFAR-10 comparisons; latency and
  calibration comparisons on CPU and available GPU; optional ONNX export and
  deployment; then evaluate image-text retrieval only after establishing a
  legitimately usable paired dataset.

## Suggested next phase prompt

> Implement Phase 27: confidence calibration and out-of-distribution evaluation
> for EVOX image predictions. Use a documented, permitted evaluation dataset,
> keep calibration and final test samples disjoint, compare temperature scaling
> with the current softmax confidence, report ECE/Brier score and OOD AUROC,
> integrate calibrated outputs into the core and Streamlit UI, add tests and
> reproducible benchmark reports, update the project roadmap, then run the
> checks and commit/push only after verifying the environment's data and Git
> remotes.
