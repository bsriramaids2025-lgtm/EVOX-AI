# EVOX-AI Final Project Report

| Field | Value |
|---|---|
| Phase | 37 — Reliable Image Confidence Calibration & OOD Validation |
| Audit date | 2026-12-08 |
| Source baseline | `3d886ba49142bbd241a148b42fff2ee87b845055` (Phase 36) |
| QA host | Windows, Python 3.11.15, CPU-only PyTorch |

## Project objective and status

EVOX-AI is a research framework and local application for image, audio, text,
and video classification, multimodal representation/fusion experiments,
retrieval, explanation methods, and continual-learning components. Phase 36
audited and integrated the original repository. Phase 37 calibrated the actual
Phase 26 image checkpoint, tested OOD behavior on a permitted real dataset, and
integrated checkpoint-bound confidence into the core/API/UI. This is not a
claim that every research feature is validated or that the app has been
deployed to the cloud.

The original GitHub repository and its history are preserved. Codex is the
primary implementation agent for this phase.

## Architecture

The Python package in `src/evox` contains dataset adapters and preprocessing,
modality encoders, task-specific model heads and training helpers, fusion and
reasoning, retrieval, evaluation/explainability utilities, and replay/EWC
continual-learning primitives. The public `EVOX` core provides a configurable
multimodal interface. FastAPI exposes health and inference routes; Streamlit
provides local upload, preview, prediction history, and task pages. Docker
Compose describes separate API/UI containers; Cloud Run manifests describe
separate CPU services. Runtime model weights and datasets remain local ignored
artifacts and are not included in the source repository.

See [the architecture report](FINAL_ARCHITECTURE.md) for the package map and
deployment flow.

## Phase completion and evidence

| Phase group | Status and verified scope |
|---|---|
| 01–10: foundations, datasets, pipeline, models, training | Implemented across the repository. Data schemas, adapters, reproducibility, training/evaluation helpers and bounded real-dataset experiments are covered by tests and earlier phase reports. |
| 11–16: encoder improvements, multimodal learning/fusion, continual and self-supervised learning | Implemented. Historical reports include bounded benchmark results; results are scoped to the data, seeds and models documented in those reports. |
| 17–24: image/audio/text/video representations, alignment, reasoning, optimization and integration | Implemented as research components with tests and experiment reports. They do not imply production-grade semantic quality across modalities. |
| 25 and 25.1: Streamlit application and application audit | Implemented; API/UI paths are exercised locally. |
| 26: trained CIFAR-10 vision | Checkpoint loaded and evaluated on all 10,000 official test images. Top-1 79.34%, top-5 99.12%, loss 0.5888. |
| 27: original confidence calibration/OOD | Its saved experiment used a random encoder/head and random noise; those results remain invalid. Phase 37 supersedes them with a trained Phase 26 checkpoint evaluation. |
| 28: audio intelligence | Trained checkpoint and API/UI inference are available locally. Re-evaluation is weak (8.0% accuracy on the 175-example test subset); do not describe it as a useful classifier. |
| 29 and 29.1: video intelligence/training | Trained checkpoint and API/UI inference work locally. Seven held-out clips from five classes yielded 28.57% accuracy; all predicted labels were `BabyCrawling`. This is weak and highly limited evidence. |
| 30: multi-seed image evaluation | Bounded runs are recorded. Their 30.16% mean is not comparable to the Phase 26 full official test evaluation. |
| 31: ONNX optimization | Historical saved CPU parity/latency report exists; it was not independently rerun in Phase 36 and is not on the API inference path. |
| 32: multimodal reasoning/retrieval | Reproduced exploratory results use hashed text and frozen random image features; they do not establish semantic cross-modal quality. |
| 33: explainability | Implementations and synthetic smoke tests exist. Saved outputs use random heads or hand-coded text scoring and do not explain the trained deployed models. |
| 34: advanced continual learning | Replay/EWC code and unit tests exist. The CIFAR-10 benchmark is **INCOMPLETE** and has no results. It was not downloaded or run during Phase 36. |
| 35: production cloud preparation | Environment-backed settings, FastAPI probes, Docker/Compose and Cloud Run manifests are present. Local API/UI health checks passed. Docker image builds and remote cloud deployment remain **unverified**. |
| 36: integration and QA | Locally available checkpoints and API/UI startup were exercised; test results and limitations are recorded in [the final test report](FINAL_TEST_REPORT.md). |
| 37: reliable image calibration/OOD | Actual trained checkpoint loaded; calibration, validation, final-test and OOD partitions separated; checkpoint-bound artifact integrated into core/API/UI. Calibration metrics improve; OOD quality is weak. See [Phase 37 report](PHASE37_RELIABLE_IMAGE_CALIBRATION_OOD.md). |

The per-phase documents remain the detailed implementation history. The
[master roadmap](PROJECT_ROADMAP.md) lists evidence gaps and follow-on work.

## Audit findings and integration fixes

- The configured text, audio and video checkpoint paths were not consistently
  passed through the API. Those routes now use the environment-backed paths,
  with bounded missing-artifact behavior; repeated model loads are cached.
- Compose had the frontend calling the API's published host port from inside
  the Compose network. It now calls the API container at its internal port.
- The Streamlit video page previously accepted and previewed video but did not
  run the trained classifier. It now exposes actual video inference when the
  checkpoint and decoder are available, and flags the observed weak evaluation.
- The generic `EVOX` fusion head has no trained checkpoint. The demo and UI now
  explicitly label its class/confidence/OOD values as untrained and not
  meaningful task predictions.
- The Phase 31 ONNX exporter/benchmark is a separate experiment and is not used
  by API inference. The Phase 32 reasoning checkpoint and Phase 33 explanation
  smoke scripts are also not connected to a validated, trained multimodal
  serving path. These are inactive in production inference by design today.
- Task-specific image/text/audio/video classifiers run alongside the generic
  multimodal core and have separate task heads/checkpoint formats. Their
  results should not be interpreted as a single jointly trained model.
- The API, Compose, Dockerfiles and Cloud Run manifests have static tests, but
  Docker builds and remote deployment were impossible to verify on this host.

## Trained model descriptions and measured results

Measurements below are local Phase 36 re-evaluations where indicated. They are
not estimates and are not extrapolated to other data or deployment hardware.

| Modality/task | Data and split | Measured result | Interpretation |
|---|---|---|---|
| Image: CIFAR-10 classifier | Official CIFAR-10 test partition, 10,000 images; checkpoint selected using 45,000 train / 5,000 validation images | Phase 26: 79.34% top-1, 99.12% top-5, loss 0.5888 | Trained checkpoint; Phase 37 calibrated its confidence. |
| Text: AG News | 500-example held-out test subset | 68.2% accuracy, 68.3% macro F1 | Actual trained checkpoint evaluated; subset metric only. |
| Audio: Speech Commands | 175-example speaker-disjoint test subset, 35 classes | 8.0% accuracy, 3.89% macro F1 | Weak; near the 2.86% uniform-class chance reference in top-1 accuracy. |
| Video: UCF101 | 7 held-out clips, five selected classes | 28.57% accuracy, 8.89% macro F1 | Weak; all seven predictions were the same class; top-5 over five classes is uninformative. |
| Multimodal reasoning/retrieval | Fashion Product Images, 1,000 train / 250 validation / 250 test pairs | Cross-attention category accuracy 84.8%; I2T R@10 12.0%; T2I R@10 10.8% | Exploratory: hashed text vectors, frozen random image encoder, small split. |
| Phase 37 CIFAR-10 validation | 5,000 examples from the Phase 26 official-training validation partition | ECE 0.02653→0.00698; NLL 0.56374→0.56008; Brier 0.27752→0.27623; accuracy 80.06% unchanged | Temperature fit on a separate 2,000-example calibration subset only. |
| Phase 37 CIFAR-10 final test | 8,000 remaining official CIFAR-10 test examples | ECE 0.02275→0.00968; NLL 0.59386→0.59164; Brier 0.29070→0.28977; accuracy 79.41% unchanged | This run's calibration and test indices are disjoint; the full official test set appeared in earlier reported evaluation. |
| Phase 37 Fashion-MNIST OOD | 10,000 official test images | AUROC 0.68157 raw / 0.67883 calibrated; 12.26% OOD detection after calibration | Weak OOD separation at the 95% target ID-coverage threshold. |

The original Phase 27 saved comparison metrics are excluded because they came
from a new random model, not the Phase 26 checkpoint. Phase 34 benchmark metrics
are absent. Historical Phase 21 and Phase 31 values are labeled in the test
report and were not rerun. See [known limitations](KNOWN_LIMITATIONS.md).

## Dataset details

- **CIFAR-10:** 50,000 official training images were split 45,000/5,000 for
  train/validation; the separate official 10,000-image test set was used for
  final Phase 26 evaluation. Phase 36 used the already-present local archive
  and did not download it.
- **AG News:** Phase 25.1's checkpoint used a 2,000-example training subset and
  was evaluated here on its 500-example held-out subset.
- **Speech Commands v0.02:** Phase 28 reports 700/175/175 samples for
  train/validation/test with speaker-disjoint grouping; Phase 36 evaluated the
  175-example test subset.
- **UCF101:** Phase 29's local experiment covers five selected classes with
  12 training and 7 test clips. This is not a full UCF101 benchmark.
- **Fashion Product Images:** Phase 32 uses 1,000/250/250 train/validation/test
  pairs; image features are random-initialized and text is hashed.
- **Fashion-MNIST:** Phase 37 uses its official 10,000-example test partition
  as OOD data; only the test image and label archives were fetched. The source
  repository reports MIT licensing and official file checksums; provenance and
  reuse conditions are linked in the [Phase 37 report](PHASE37_RELIABLE_IMAGE_CALIBRATION_OOD.md).
- **Phase 37 CIFAR-10 splits:** reconstructs Phase 26's 45,000/5,000
  train/validation assignment (seed 2026); 2,000 examples (200/class) from the
  official test batch fit temperature/threshold, and 8,000 remaining test
  examples report final metrics (seed 3701). No split indices overlap.
- CIFAR-10, AG News and UCF101 reuse/redistribution terms are not verified in
  the project records. Speech Commands declares CC BY 4.0; retain attribution
  and verify applicable terms before distribution. Do not commit datasets.

## Installation and local execution

Use Python 3.11 (the verified environment was 3.11.15). On Windows, install
the compatible CPU PyTorch stack, then the project, production web dependencies
and optionally development dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.11.0+cpu torchvision==0.26.0+cpu torchaudio==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-production.txt
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

For another supported OS or GPU, choose a compatible PyTorch wheel for that
environment. EVOX model code supports CPU fallback; this Phase 37 verification
ran on CPU.

```powershell
# Run the generic demonstration. Its untrained generic fusion output is warned
# about and must not be treated as a trained prediction.
python scripts/run_evox_demo.py

# Start API and UI in separate terminals.
python -m uvicorn evox.deployment.api:create_app --factory --host 127.0.0.1 --port 8000
python -m streamlit run src\evox\deployment\ui.py --server.port 8501

# Run automated tests.
python -m pytest -q
```

Install local ignored model files from their own experiment outputs to enable
optional text/audio/video endpoints. A clean Git checkout does not contain
those checkpoints or the Phase 26 image weights. When an optional artifact is
missing, readiness/model status reports it and the corresponding endpoint
returns a bounded error.

## API usage

Open `http://127.0.0.1:8000/docs` for the generated OpenAPI page. The tested
routes include:

- `GET /health`, `GET /health/live`, `GET /health/ready`.
- `GET /models` (reports configured/available local model artifacts).
- `POST /predict/image`: multipart image upload; response includes class,
  raw and calibrated confidence, temperature, top-five values, latency, OOD
  threshold and warning. Calibration/OOD fields appear only if a compatible
  artifact is present and its checkpoint SHA matches.
- `POST /predict/text`: JSON `{"texts":["example news text"]}`; needs the
  trained checkpoint and its vocabulary.
- `POST /predict/audio` and `POST /predict/video`: multipart file uploads;
  availability depends on checkpoint and decoder artifacts.

Set `EVOX_API_TOKEN` to require bearer authentication on inference/model
routes. Production also requires explicit `EVOX_CORS_ORIGINS` rather than a
wildcard. Health/liveness remain public for platform probes. Do not log
payloads or place populated secrets in source control.

## Deployment status

**Prepared target:** Google Cloud Run, with separate API and Streamlit service
manifests under `deploy/cloudrun/`. **Verified deployment:** none. Manifests
need a project, image tags, Secret Manager setup, service URL wiring, model
artifact provisioning, and an explicit invocation IAM policy. Docker Engine was unavailable on the QA host, therefore
image build and Compose container checks were not run. Cloud Run startup,
public URL, authentication, and inference were not verified remotely. Follow
[Phase 35 deployment instructions](PHASE35_PRODUCTION_CLOUD_DEPLOYMENT.md) and
read the deployment limitations before publishing.

## Performance and quality assurance

In the local ASGI API checks, cold/warm end-to-end request times were 99.6/26.7
ms image, 84.8/18.4 ms text, 114.6/38.6 ms audio, and 605.9/317.5 ms video.
These are one-host smoke observations, not service SLOs. In-process RSS rose
about 49.8 MiB after loading/running all four paths in an already imported
process; this is not a container limit test. Full test counts, warnings,
startup/health outcomes and benchmark provenance are in the final test report.

Phase 37 evaluated 25,000 images in 16.45 seconds on CPU (batch size 256, six
threads). One actual API cold/warm request pair completed in 40.75/6.56 ms; the
model-reported forward times were 4.21/2.50 ms. Repeated predictions preserved
class, raw/calibrated confidence and OOD fields. These are host-specific smoke
observations, not deployment SLOs.

## Limitations and next research directions

Phase 37 validates calibration on the trained checkpoint, but OOD detection is
weak: AUROC 0.67883 and 12.26% Fashion-MNIST detection at the chosen threshold.
Only one OOD dataset was evaluated. The final CIFAR-10 test subset is disjoint
from calibration in this run, but the full official test set was summarized
historically. Improve the audio and video datasets, class balance, training
and evaluation size. Train and
validate generic fusion heads and semantic encoders on genuinely paired
multimodal data. Run Phase 34 with locally available data and report replay/EWC
retention. Connect explanation methods to trained checkpoints and verify their
faithfulness. Finally build, scan and exercise containers, provision durable
model storage, and verify a real Cloud Run deployment before claiming
production availability.

See [the roadmap](PROJECT_ROADMAP.md) for the sequenced next phases and
[known limitations](KNOWN_LIMITATIONS.md) for the full caveat list.
