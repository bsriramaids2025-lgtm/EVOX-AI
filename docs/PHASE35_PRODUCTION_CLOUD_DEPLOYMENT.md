# Phase 35: Production Cloud Deployment

## Architecture audit and implementation

The project pairs Streamlit (`evox.deployment.ui`) with FastAPI
(`evox.deployment.api`). The API retains `/health`, `/models`, `/predict/text`,
`/predict/audio`, and `/predict/video`; it adds liveness, readiness, and CIFAR-10
image inference. Image inference uses the existing EVOX core, validated Phase
26 checkpoint loader, checkpoint-matched Phase 37 calibration artifact when installed, CPU
inference, and a process cache so the checkpoint is not reloaded per request.
Existing Streamlit text/audio/video helpers now cache model instances too.
Audio, text, and video API paths remain optional and return bounded errors when
a model or decoder is unavailable.

Production settings validate environment values, optional bearer tokens, CORS
origins, upload media types/sizes, and text request shape. Request logs use JSON
and omit payloads and credentials. Streamlit uses `EVOX_API_BASE_URL` for hosted
image inference and keeps local inference as the default. Local Compose mounts
model files through a named volume and keeps container filesystems read-only
apart from temporary storage.

## Environment and secrets

Copy `.env.example` to `.env` locally. `.env` is ignored by Git. In production,
set `EVOX_ENV=production`, provide `EVOX_API_TOKEN` through the host's secret
manager, and configure explicit `EVOX_CORS_ORIGINS` (never `*`). Health probes
remain public; model and inference routes require the bearer token when set.
Other settings include `EVOX_LOG_LEVEL`, `EVOX_MAX_UPLOAD_BYTES`,
`EVOX_IMAGE_CHECKPOINT`, `EVOX_IMAGE_CALIBRATION`, and `EVOX_CONFIG_PATH`. The
default upload limit is 10 MiB (maximum 100 MiB). Never put secrets in Docker
build arguments, manifests, or source control.

## Local Docker deployment

Docker Engine and Compose are required. Docker CLI is unavailable on the
implementation host; image builds and container smoke tests have not run.

```powershell
Copy-Item .env.example .env
# Optional: provide ignored model artifacts for the containers.
New-Item -ItemType Directory -Force models
Copy-Item src/evox/assets/cifar10_classifier.pt models/
Copy-Item src/evox/assets/cifar10_calibration_phase37.json models/
# Add optional modality artifacts when they are available locally.
Copy-Item experiments/phase25_1/ag_news_text.pt models/ -ErrorAction SilentlyContinue
Copy-Item experiments/phase25_1/ag_news_vocab.json models/ -ErrorAction SilentlyContinue
Copy-Item experiments/phase28/speech_commands_audio.pt models/ -ErrorAction SilentlyContinue
Copy-Item experiments/phase29/ucf101_video.pt models/ -ErrorAction SilentlyContinue
# Set a long random EVOX_API_TOKEN before changing EVOX_ENV to production.
docker compose build
docker compose up -d
Invoke-RestMethod http://localhost:8000/health/live
Invoke-RestMethod http://localhost:8000/health/ready
```

Place the trained checkpoint and optional calibration JSON in the ignored local
`models/` directory, mounted read-only at `/app/models/`. Compose binds ports to loopback.
API docs are at `http://localhost:8000/docs`; Streamlit is at
`http://localhost:8501`.

## Cloud target: Google Cloud Run

Cloud Run is the selected production-capable serverless target. Two service
manifests are under `deploy/cloudrun/`, allowing the UI and API to scale and
health-check independently. They configure scale-to-zero, max one instance,
CPU-only limits (API 1 vCPU / 2 GiB; UI 1 vCPU / 1 GiB), and an API token from
Secret Manager. Replace project/image placeholders, deploy the API, set its URL
in the UI manifest, then deploy the UI. The sample image does not include
ignored model files by default. Put the trained file at
`src/evox/assets/cifar10_classifier.pt` in the local build context; the Docker
ignore rule explicitly allows this artifact into the image. Keep the image
private. An alternative is to add authenticated object-storage provisioning.
For a local Docker Engine, create the Artifact Registry repository, build/tag/
push the two services, replace the manifest image names with those tags, then
run (PowerShell):

```powershell
gcloud artifacts repositories create evox --repository-format=docker --location=us-central1 --project PROJECT_ID
gcloud auth configure-docker us-central1-docker.pkg.dev
$apiImage = "us-central1-docker.pkg.dev/PROJECT_ID/evox/evox-api:phase35"
$uiImage = "us-central1-docker.pkg.dev/PROJECT_ID/evox/evox-ui:phase35"
docker build -f docker/backend.Dockerfile -t $apiImage .
docker push $apiImage
docker build -f docker/frontend.Dockerfile -t $uiImage .
docker push $uiImage
# Replace the image fields in the manifests with $apiImage and $uiImage.
gcloud run services replace deploy/cloudrun/api-service.yaml --region us-central1 --project PROJECT_ID
# Update EVOX_API_BASE_URL in ui-service.yaml from the API's service URL.
gcloud run services replace deploy/cloudrun/ui-service.yaml --region us-central1 --project PROJECT_ID
```

Create the `evox-api-token` Secret Manager secret before deploying and grant the
Cloud Run runtime service account `roles/secretmanager.secretAccessor`. Ensure
the API and UI image tags point at the same code revision.

Cloud Run service invocation IAM is configured separately from these Knative
service manifests. Before exposing the UI, explicitly decide whether users
authenticate through Cloud Run IAM or whether the UI is public. Restrict API
invokers to the intended caller (and retain the application bearer-token check)
instead of making the API broadly invokable by default.

Cloud Run's free tier is usage-based and needs a billing-enabled Google Cloud
project. The current request-based allowance includes 180,000 vCPU-seconds,
360,000 GiB-seconds, and 2 million requests each month; egress and other usage
can still incur charges. Free tier is not a guaranteed zero-cost production
plan. Set budgets and alerts. Instances have disposable local filesystems, so
use object storage for durable model files. See [Cloud Run
pricing](https://cloud.google.com/run/pricing) and [Cloud Run filesystem
behavior](https://docs.cloud.google.com/run/docs/overview/what-is-cloud-run).

Render free web services sleep after inactivity, have ephemeral files, and are
not recommended by Render for production. Hugging Face Spaces sleep after
inactivity and currently require a paid plan to create compute-backed Spaces.
Those constraints make them less suitable for this always-available target.
See [Render free services](https://render.com/docs/free) and [Spaces
overview](https://huggingface.co/docs/hub/en/spaces-overview).

No cloud deployment has been performed or verified in this phase.

## API contract and operational behavior

- `GET /health` and `GET /health/live`: compatibility health and liveness.
- `GET /health/ready`: process readiness and optional image checkpoint presence.
- `GET /models`: registered/optional model status; bearer token required when
  configured.
- `POST /predict/image`: multipart JPEG/PNG/WebP/BMP. Returns predicted class,
  confidence, calibrated confidence/OOD status when available, top five, and
  model latency.
- `POST /predict/text`: JSON `{"texts": ["..."]}`; needs a loaded text engine.
- `POST /predict/audio` and `/predict/video`: bounded multipart uploads and
  optional model/decoder support.

FastAPI OpenAPI docs are available at `/docs`. Put the API behind HTTPS
termination. Optional checkpoints and decoders are not included in the Git
repository and may be unavailable in a clean deployment.

## Verification

Verification performed on the implementation host:

- Focused Phase 35, legacy deployment, and video API tests: **11 passed**.
- Full suite: **189 passed, 2 skipped**. The skips are optional tests that
  require local model/data artifacts. Existing dependency deprecation/tracing
  warnings remain.
- Local Uvicorn `GET /health/live` and `GET /health/ready`: **200**.
- Local Streamlit `GET /_stcore/health`: **200**.
- Local `POST /predict/image` with the available ignored CIFAR-10 checkpoint:
  **200**, returning class, top five, confidence, and measured latency.
- Python compilation and Git whitespace checks: passed.
- Docker image build: **not run**, because Docker CLI is unavailable.
- Remote cloud deployment: **not performed or verified**.

## Phase 34 benchmark correction

The Phase 34 continual-learning CIFAR-10 benchmark is **INCOMPLETE**. Unit tests
cover the replay buffer, Online EWC, and retention metrics, but no end-to-end
benchmark result is verified. No Phase 34 benchmark metrics are claimed. Phase
35 did not retry the prior dataset download, per instruction.
