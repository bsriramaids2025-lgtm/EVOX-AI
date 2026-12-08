# EVOX-AI Complete Project Report (Phases 01–37)

Updated 2026-12-08. This report supersedes the Phase 36 summary and reconciles
the trained-checkpoint Phase 37 calibration/OOD evaluation with earlier
historical reports.

## Release status

- **Phase 36 final integration and QA:** complete for the local environment;
  see the final report and test report for the Phase 36 snapshot.
- **Phase 37 confidence calibration/OOD:** completed against the actual Phase
  26 checkpoint. Final-test ECE improved 0.02275→0.00968, NLL
  0.59386→0.59164 and Brier 0.29070→0.28977 with unchanged 79.41% accuracy.
  Fashion-MNIST OOD AUROC was 0.68157 raw and 0.67883 calibrated; OOD detection
  at the target 95% ID coverage was only 12.26%, so OOD behavior remains weak.
- **Full tests after Phase 37:** 203 passed, 2 skipped (205 collected) in
  43.12 seconds on the CPU verification host; both skips require CUDA.
- **Cloud deployment:** prepared, not deployed. Docker build/Compose and Cloud
  Run remain unverified. No deployed URL is claimed.
- **Phase 34 continual-learning benchmark:** **INCOMPLETE**, no benchmark
  values claimed, and the Phase 34 data download was not retried.
- **Original Phase 27 calibration/OOD metrics:** invalid for the trained model;
  they came from random weights and synthetic noise. Phase 37 supersedes those
  results with a trained-checkpoint, data-separated evaluation. Its OOD AUROC
  is modest and detection rate low.
- **Phase 33 explainability:** execution smoke tests only; the saved results do
  not explain the deployed trained models.

## Project objective and architecture

EVOX-AI is a modular research framework and local application for image,
audio, text, and video tasks; multimodal representation, fusion, reasoning and
retrieval; explanation algorithms; and continual-learning components. Its
Python package includes data adapters, modality encoders, task models, training
and evaluation helpers, a configurable EVOX core, FastAPI endpoints, and a
Streamlit UI. Docker Compose and Google Cloud Run service manifests prepare
separate API and UI deployments. Runtime model weights/data are local ignored
artifacts, not repository contents.

See [FINAL_ARCHITECTURE.md](FINAL_ARCHITECTURE.md) for the system map and
[FINAL_EVOX_AI_REPORT.md](FINAL_EVOX_AI_REPORT.md) for installation, local
execution, API, model, dataset, metric and roadmap details.

## Phase inventory

- **Phases 01–10:** project foundations, reproducibility, data schema and
  adapters, evaluation, unified batching/model architecture, training, and
  bounded real-data experiments.
- **Phases 11–16:** encoder improvements, multimodal learning/fusion,
  generalization experiments, continual learning and self-supervised methods.
- **Phases 17–24:** image/audio/text/video representation, cross-modal
  alignment, reasoning/fusion, optimization, deployment interfaces, and
  integration.
- **Phase 25 and 25.1:** Streamlit application and application audit with
  trained AG News inference.
- **Phases 26–27:** trained CIFAR-10 image model and calibration/OOD code; the
  image model metrics are verified. Phase 27's original experiment was
  invalid; Phase 37 provides the valid trained-checkpoint calibration run.
- **Phases 28–29.1:** trained audio/video checkpoints and application/API
  inference. Locally measured audio/video quality is weak and based on small
  evaluation subsets.
- **Phases 30–33:** multi-seed vision studies, ONNX experiment, multimodal
  reasoning/retrieval and explainability. The final report labels historical,
  random-feature, and synthetic evidence separately.
- **Phase 34:** advanced replay/EWC implementation; end-to-end benchmark
  incomplete.
- **Phase 35:** production settings, API health/readiness, Docker and Cloud Run
  configuration; no container build or remote deployment verified.
- **Phase 36:** final audit, model and API/UI checks, corrected integration
  warnings, final documentation and release preparation.
- **Phase 37:** real-checkpoint temperature scaling, separate calibration,
  validation and final-test data, Fashion-MNIST OOD evaluation, calibrated
  confidence in core/API/UI, reproducible metrics, and plots. OOD quality is
  explicitly limited; see the Phase 37 report.

## Principal measured results

| Phase/task | Actual recorded measurement | Scope and caveat |
|---|---|---|
| 11: CIFAR-10 / AG News / Speech Commands | 0.188→0.380 / 0.328→0.500 / 0.0286→0.1086 accuracy | Historical bounded phase report; not rerun in Phase 36. |
| 14: Fashion Product Images | Late fusion 0.9853 ± 0.0093; text-only 0.9791 ± 0.0041; image-only 0.7968 ± 0.1633 | Historical five-seed experiment; see its phase report for protocol. |
| 15: Split-CIFAR-10 continual learning | Replay average accuracy 0.5688 and forgetting 0.0; fine-tune 0.3313 and forgetting 0.3125 | Historical experiment; distinct from the unfinished Phase 34 benchmark. |
| 21: image/text retrieval | I2T Recall@10 0.2119; T2I Recall@10 0.2980 | Historical aligned subset experiment. |
| 22: fusion | Transformer fusion accuracy 0.9536, F1 0.9324 | Historical experiment. |
| 23: CPU quantization | FP32 1.90 ms / 122,017 bytes; dynamic INT8 2.50 ms / 109,141 bytes | Historical report; INT8 was smaller but slower in that run. |
| 26: CIFAR-10 trained image classifier | Full official test: 79.34% top-1, 99.12% top-5, loss 0.5888 | Re-evaluated from installed local checkpoint in Phase 36. |
| 25.1: AG News text checkpoint | 68.2% accuracy, 68.3% macro F1 | Re-evaluated on 500 held-out examples. |
| 28: Speech Commands audio checkpoint | 8.0% accuracy, 3.89% macro F1 | Re-evaluated on 175 speaker-disjoint examples; weak. |
| 29: UCF101 video checkpoint | 28.57% accuracy, 8.89% macro F1 | Seven test clips from five classes; all predictions collapsed to one class. |
| 30: five-seed CIFAR-10 runs | Mean 30.16%, population SD 2.27 percentage points | Historical bounded runs, not comparable to Phase 26 full test. |
| 31: ONNX | Saved max abs diff 2.24e-8; batch-32 PT 2.38 ms, ONNX 0.94 ms | Historical saved report, not rerun and not wired into API. |
| 32: Fashion product reasoning/retrieval | Cross-attention accuracy 84.8%; I2T R@10 12.0%; T2I R@10 10.8% | Reproduced on 250 pairs; hashed text and frozen random image features, exploratory only. |
| 34: continual learning | No score | Benchmark **INCOMPLETE**. |
| 37: trained-checkpoint CIFAR-10 calibration | Temperature 0.905331; final-test ECE 0.02275→0.00968, NLL 0.59386→0.59164, Brier 0.29070→0.28977; accuracy 79.41% unchanged | 2,000 calibration / 5,000 Phase 26 validation / 8,000 final test; Fashion-MNIST OOD AUROC 0.68157 raw / 0.67883 calibrated, with 12.26% calibrated OOD detection at 95% target ID coverage. Final test is disjoint for this run but was part of an earlier full-test summary. |

For full Phase 36/37 measurements, dataset/split definitions, latency data,
warnings and exact test outcome, see [FINAL_TEST_REPORT.md](FINAL_TEST_REPORT.md)
and [PHASE37_RELIABLE_IMAGE_CALIBRATION_OOD.md](PHASE37_RELIABLE_IMAGE_CALIBRATION_OOD.md).

## Limitations and roadmap

Generic EVOX fusion still has no trained shared checkpoint. Phase 37 confidence
calibration is measured, but OOD detection remains weak; Phase 33 trained-model
explanations and Phase 34 benchmark quality are unverified or incomplete. The audio/video classifiers are weak;
reasoning and retrieval rely on non-semantic/random features. Optional model
artifacts are not versioned. Docker and cloud deployment were not verified.

Follow [PROJECT_ROADMAP.md](PROJECT_ROADMAP.md) for Phases 38–41: the Phase 34
benchmark using only locally available data, container and real Cloud Run
verification, model quality and explainability improvements, and operational
observability/load evaluation.
