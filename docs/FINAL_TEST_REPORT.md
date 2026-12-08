# EVOX-AI Final Test and Benchmark Report (Phases 36–37)

Updated 2026-12-08. Phase 36 used locally available datasets. Phase 37 acquired
only the official Fashion-MNIST test images (4,422,102 bytes) and labels
(5,148 bytes) after no locally available OOD image set with verified reuse
terms was found. The experiment script never downloads datasets.

## Automated verification

- Full suite: **203 passed, 2 skipped** (205 collected) in 43.12 seconds.
  Both skips are CUDA-only tests; this verification host has CPU-only PyTorch.
- Existing coverage includes data validation, training/checkpoint paths,
  image/audio/text/video encoders, fusion/reasoning, retrieval, explainability,
  continual learning, deployment optimization and earlier API routes.
- Phase 36 tests cover env validation, production token/CORS restrictions,
  readiness, API auth, input/upload limits, image/text inference response
  contracts, audio/video artifact path routing, and Docker/Cloud Run YAML.
- Phase 37 tests cover deterministic disjoint splits, temperature/ECE/Brier/NLL,
  OOD threshold/AUROC, offline checksum validation, checkpoint-hash binding,
  core/API calibration fields, and the Streamlit API adapter.
- Warnings: FastAPI/Starlette test-client httpx deprecation, PyTorch quantization
  deprecations, ONNX exporter deprecation, and encoder tracing warnings.
- `python -m py_compile` passed for changed Python modules. `git diff --check`
  passed after the final code and documentation edits.
- Heuristic source/config credential scan found no likely hard-coded secrets.
  `.env.example` contains blank values; populated `.env` stays ignored.

## Dataset-backed model verification

| Checkpoint/task | Verification split | Measured result | QA observation |
|---|---|---|---|
| Phase 26 CIFAR-10 | Official test, 10,000 images | Loss 0.5888; top-1 79.34%; top-5 99.12% | Re-evaluated locally from the installed checkpoint and matched the saved Phase 26 report. |
| Phase 25.1 AG News | 500-example held-out test subset | Accuracy 68.2%; macro precision 68.7%; macro recall 68.2%; macro F1 68.3% | Re-evaluated locally; matched saved metrics. API and helper returned trained-checkpoint predictions. |
| Phase 28 Speech Commands | 175-example speaker-disjoint test subset; 35 classes | Accuracy 8.0%; macro precision 3.14%; macro recall 8.0%; macro F1 3.89% | Re-evaluated locally; weak model. |
| Phase 29 UCF101 | 7 clips; five selected classes | Accuracy 28.57%; macro precision 5.71%; macro recall 20%; macro F1 8.89% | Re-evaluated locally; predicted `BabyCrawling` for all seven clips. Top-5 is 100% over five classes and is not informative. |
| Original Phase 27 calibration/OOD | Saved experiment record | Invalid for trained-model evaluation | Script used a random encoder/head and uniform random noise; superseded by Phase 37. |
| Phase 37 CIFAR-10 calibration | 2,000 calibration / 5,000 validation / 8,000 final test | T=0.905331; final ECE 0.02275→0.00968; NLL 0.59386→0.59164; Brier 0.29070→0.28977; 79.41% accuracy unchanged | Actual Phase 26 checkpoint; calibration and final-test indices disjoint, but test was included in an earlier full-test summary. |
| Phase 37 Fashion-MNIST OOD | Complete official test, 10,000 images | AUROC 0.68157 raw / 0.67883 calibrated; 12.26% calibrated OOD detection | Weak result, one OOD dataset; threshold targets 95% ID coverage. |
| Phase 32 paired reasoning/retrieval | 250 Fashion Product Images test pairs | Cross-attention category accuracy 84.8%; I2T R@10 12.0%; T2I R@10 10.8% | Re-ran the local script and reproduced metrics; uses hashed text and frozen random image features, so exploratory only. |
| Phase 33 explainability | Synthetic smoke inputs | No trained-model quality result | Tests pass, but saved explanation outputs are from random heads/handwritten text scoring. |
| Phase 34 continual learning | Unit tests only | No benchmark result | CIFAR-10 benchmark remains **INCOMPLETE**; it was not run or downloaded during Phase 36. |

### Historical experiment context

- Phase 30 five-seed CIFAR-10 sample runs averaged 30.16% top-1 (population
  standard deviation 2.27 percentage points); these bounded runs are not
  comparable to Phase 26’s full official test result.
- Phase 21 image-text alignment reported I2T Recall@10 21.19% and T2I
  Recall@10 29.80% on 151 test pairs. This is a separate earlier dataset/run.
- Phase 31 saved CPU ONNX report: maximum absolute output difference
  `2.24e-8`; saved batch-32 latencies were PyTorch 2.38 ms and ONNX Runtime
  0.94 ms. These are historical report values, not re-run in Phase 36.

## CPU latency, loading and memory observations

Measured on the Windows Python 3.11 CPU host, after models were locally
available. Inference values depend on warm-up, cache state, and input decoding.

| Model/API | Cold request wall time | Warm request wall time | In-model timing / loading |
|---|---:|---:|---:|
| CIFAR-10 image API | 99.6 ms | 26.7 ms | Cached model load 44.8 ms; forward 5.7 ms. |
| AG News text API | 84.8 ms | 18.4 ms | First prediction 4.9 ms; includes tokenization/model work. |
| Speech Commands API | 114.6 ms | 38.6 ms | Warm helper 24.7 ms, including audio load/preprocessing. |
| UCF101 API | 605.9 ms | 317.5 ms | Warm helper 286.4 ms, including video decode/preprocessing. |

In one in-process ASGI smoke session, RSS increased from 337.4 MiB to 387.2 MiB
after loading and running all four APIs (about 49.8 MiB incremental in that
already-imported process). This is not a container memory-limit test. Image
benchmark report’s batch-100 median is 0.7224 ms/image; it excludes decode and
does not represent single-upload end-to-end latency.

Phase 37 evaluated 25,000 examples in 16.45 seconds on CPU (batch size 256,
six threads). One actual API cold/warm request pair took 40.75/6.56 ms end to
end; model forward timings were 4.21/2.50 ms. These are host-specific smoke
observations, not deployment SLOs.

## Local startup and endpoint checks

- Uvicorn `GET /health/live`: HTTP 200.
- Uvicorn `GET /health/ready`: HTTP 200, reports artifact availability.
- Streamlit `GET /_stcore/health`: HTTP 200 (`ok`).
- API image/text/audio/video multipart/JSON requests: HTTP 200 with local
  trained checkpoints; repeated warm requests stayed successful.
- Phase 37 readiness reported the image checkpoint and SHA-matched calibration
  artifact available. Repeated real image requests returned the same class,
  raw confidence, calibrated confidence, temperature, threshold and OOD flag.
- Streamlit status reported the calibration artifact available; the UI's API
  adapter preserved calibrated confidence and threshold fields.
- API docs route `/docs` and legacy route contract exercised by tests.
- `python scripts/run_evox_demo.py` runs and now prints a warning that generic
  fusion outputs are untrained and not meaningful predictions.
- Docker executable was not present. Docker image build and Compose-up were not
  run. Cloud Run was not deployed.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/run_evox_demo.py
.\.venv\Scripts\python.exe -m uvicorn evox.deployment.api:create_app --factory --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run src\evox\deployment\ui.py --server.port 8501
```
