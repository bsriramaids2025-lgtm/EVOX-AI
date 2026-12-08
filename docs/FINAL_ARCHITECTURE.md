# EVOX-AI Final Architecture

Audited against the Phase 35 baseline on 2026-12-08 and updated for Phase 37
calibration integration. The exact implementation/result boundary is documented
in the phase report.

## System map

```mermaid
flowchart LR
  subgraph Data[Data and experiment layer]
    DS[CIFAR-10 / AG News / Speech Commands / UCF101 / paired fashion data]
    AD[Adapters, loaders, splits, manifests]
    TR[Per-task training and evaluation scripts]
    CK[Local checkpoints and reports, ignored by Git]
    DS --> AD --> TR --> CK
  end
  subgraph Core[EVOX Python core]
    ENC[Image, audio, text, video encoders]
    FUS[Mask-aware fusion and reasoning]
    HEAD[Task heads, alignment/retrieval, continual-learning utilities]
    ENC --> FUS --> HEAD
  end
  CK --> ENC
  subgraph Runtime[Serving]
    API[FastAPI: health, image/text/audio/video inference]
    UI[Streamlit: uploads, previews, histories, diagnostics]
    API <--> UI
  end
  HEAD --> API
  API --> UI
```

## Package responsibilities

- `src/evox/data`: dataset adapters, schema/validation, deterministic splits,
  manifests, modality loaders, and batching pipeline.
- `src/evox/encoders`: image/audio/text/video encoders.
- `src/evox/fusion`, `src/evox/models`, `src/evox/core.py`: mask-aware fusion,
  configurable multimodal model, EVOX public interface, and trained CIFAR-10
  classifier attachment.
- `src/evox/learning`: contrastive alignment and retrieval, reasoning, SSL,
  replay/EWC and Phase 34 advanced continual-learning primitives.
- `src/evox/evaluation`: classification/calibration metrics, deterministic
  Phase 37 split/OOD data validation, and explanation algorithms. Phase 37
  calibrates the trained image checkpoint; Phase 33 remains a synthetic
  explanation smoke test.
- `src/evox/training`: task heads, configs, checkpoint/history helpers, and
  supervised training engine.
- `src/evox/deployment`: cached inference helpers, environment settings, FastAPI
  API and Streamlit UI. Production mode is CPU compatible; optional modality
  artifacts are surfaced as unavailable when absent.

## Model/checkpoint map

| Task | Model/artifact | Local integration status |
|---|---|---|
| CIFAR-10 image | `src/evox/assets/cifar10_classifier.pt` | Present locally; checkpoint validated; full official test verified. Phase 37 calibration is in the SHA-256-bound `cifar10_calibration_phase37.json`. |
| Fashion-MNIST OOD | Official 10,000-example test split | Real MIT-licensed test data used for Phase 37 AUROC/detection evaluation; the experiment never downloads data. |
| AG News text | `experiments/phase25_1/ag_news_text.pt` plus vocabulary | Present locally; helper and API use the trained checkpoint and cache model objects. |
| Speech Commands audio | `experiments/phase28/speech_commands_audio.pt` | Present locally; API/UI inference works; measured quality is weak. |
| UCF101 video | `experiments/phase29/ucf101_video.pt` | Present locally; API/UI inference works on the five-class subset; measured quality is weak and test set is tiny. |
| Generic EVOX fusion | `configs/evox.yaml`, `checkpoint_path: null` | Randomly initialized shared head; output is not a trained task prediction. Phase 36 warns and suppresses those labels in the UI/demo. |
| Phase 32 reasoning | `experiments/phase32/multimodal_reasoning.pt` | Locally produced; based on hashed text and frozen random image features; exploratory only and not wired into generic EVOX UI inference. |
| Phase 31 ONNX | ignored local ONNX artifact/report | CPU export and parity smoke were reported; not part of the current API path. |

## Serving and deployment

Local Compose builds separate API and frontend containers. Model files can be
placed in the ignored `models/` directory and mounted read-only. The API serves
on internal port 8080 and Streamlit on 8501. Dockerfiles use a non-root user,
read-only root filesystem at runtime, temporary storage, and container health
checks.

Cloud Run manifests define separate CPU-only services, startup/liveness probes,
scale-to-zero/max-one instance limits, and Secret Manager token injection.
Model weights and raw datasets are not committed; the deployment operator must
provide the matching CIFAR-10 checkpoint in the image build context. The small
checkpoint-bound calibration metadata is committed, but must be paired with the
exact checkpoint digest. Manifests are prepared but not deployed or verified.
See [Phase 35 deployment notes](PHASE35_PRODUCTION_CLOUD_DEPLOYMENT.md).
