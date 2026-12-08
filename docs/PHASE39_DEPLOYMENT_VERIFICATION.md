# Phase 39 — Deployment Verification & Production Reliability

## Status

Local reliability fixes and tests are complete. Docker verification is blocked
because the Docker executable is unavailable on this host. Cloud deployment was
not attempted; no cloud credentials, project, or paid-resource authorization
were supplied.

## Architecture and artifact policy

The FastAPI service is the inference API and the Streamlit service is the UI.
The API's required inference artifact is the trained CIFAR-10 image checkpoint.
The calibration file is optional when absent (image inference remains usable
without calibrated confidence), but a present calibration file must match the
checkpoint SHA-256 or readiness fails. Text checkpoint plus vocabulary,
audio checkpoint/decoder, and video checkpoint/decoder are optional services;
their absence is reported per modality and does not block image readiness.
Streamlit has its own `/_stcore/health` process health check.

`/health/live` reports process liveness. `/health/ready` returns 200 only if
the required image checkpoint exists and any installed calibration artifact is
compatible; otherwise it returns 503 with per-artifact status. A missing
optional calibration artifact is reported as unavailable but does not block
readiness. Checkpoint loading validates CIFAR-10 metadata and strict model
state-dict compatibility. Calibration loading checks the checkpoint digest.
The process cache includes SHA-256 digests of the checkpoint and calibration in
its key, so replacing either file at the same path selects a fresh model.

The generic fusion head remains untrained. The UI labels it as an integration
path and suppresses prediction/confidence output unless a trained checkpoint
is loaded. Image predictions use the trained Phase 26 classifier.

## Verification results

- **Verified:** FastAPI production/auth/upload/configuration tests and Phase 37
  calibration/artifact tests pass: `22 passed` (focused run).
- **Verified:** the local CIFAR-10 checkpoint loads on CPU, the local
  calibration artifact matches it, and a generated RGB fixture produced an
  image-classification response with `checkpoint_loaded=True`, five ranked
  classes, and calibrated confidence. This fixture verifies plumbing only; it
  is not a model-quality measurement.
- **Verified:** Cloud Run YAML parses in the existing configuration tests and
  specifies API port 8080, UI port 8501, health probes, CPU/memory limits,
  runtime token Secret Manager references, and explicit checkpoint/calibration
  paths.
- **Blocked:** Docker image builds, Compose startup, container health and
  container-to-container connectivity were not run because `docker` is not
  installed/available on PATH.
- **Not attempted:** Cloud Run deployment. The UI manifest still requires the
  API URL to replace `https://SET_AFTER_API_DEPLOY`; image names require a
  project ID and pushed images. Deployment also requires a billing-enabled
  project, Secret Manager token, service account access, and model artifacts.

Run the local tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase35_production.py tests/test_phase37_calibration.py -q
.\.venv\Scripts\python.exe -m pytest -q
```

## Cloud Run preparation (not deployed)

1. Build and push backend/frontend images from the existing Dockerfiles to
   Artifact Registry using a configured Google Cloud project and region.
2. Provide the trained image checkpoint and its matching calibration file in
   the API image or provision them through authenticated persistent artifact
   storage. The current manifests use image paths under `/app/src/evox/assets`;
   optional modality artifacts are configured under `/app/models`.
3. Create the `evox-api-token` Secret Manager secret and grant the runtime
   service account secret accessor permission. Keep API invocation IAM
   restricted to intended clients; application bearer authentication is an
   additional check.
4. Replace `PROJECT_ID`, image tags, and `EVOX_API_BASE_URL`; deploy API then UI.
5. Verify live/ready and authenticated inference against the deployed URLs.
   Set billing budgets and alerts before creating resources.

Cloud Run instances have ephemeral local storage. The current manifests do not
configure a persistent artifact volume or download-at-start mechanism, so
artifact inclusion/provisioning must be solved and validated for the target
image before deployment. This report makes no claim of a live deployment.
