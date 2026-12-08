# EVOX-AI

**Experience-Driven Self-Adaptive Multimodal Intelligence.**

EVOX-AI is a modular research and engineering framework for multimodal intelligence, continual learning, and experience-driven adaptation across image, audio, text, and video modalities.

Phase 15 adds opt-in continual-learning primitives. See
[the technical notes](docs/PHASE15_CONTINUAL_LEARNING.md); no real continual
learning experiment results are claimed.

## Repository Structure

```text
EVOX-AI/
├── configs/                 # Experiment and model configuration files
├── data/                    # Local data directory (raw, processed, manifests)
├── docs/                    # Architecture notes and design documentation
├── experiments/             # Experiment outputs (baseline, continual_learning)
├── notebooks/               # Exploratory Jupyter notebooks
├── scripts/                 # Utility and automation scripts
├── src/
│   └── evox/                # Core Python package
│       ├── data/            # Dataset loaders and preprocessing
│       ├── encoders/        # Modality-specific encoders
│       ├── fusion/          # Multimodal fusion modules
│       ├── models/          # Configurable multimodal model architecture
│       ├── training/        # Supervised training, checkpoints, and history
│       ├── learning/        # Continual and self-adaptive learning logic
│       ├── memory/          # Experience replay and memory buffers
│       ├── tasks/           # Downstream task definitions
│       └── utils/           # Shared utilities
├── tests/                   # Pytest test suite
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements-gpu.txt
└── requirements-dev.txt
```

## Environment Requirements

- **OS:** Windows 10/11 (primary), Linux/macOS compatible
- **Python:** `3.11`–`3.13` supported (`>=3.11,<3.14`); the local suite is run with `3.11.15`.
- **PyTorch Stack (CPU):**
  - `torch==2.11.0+cpu`
  - `torchvision==0.26.0+cpu`
  - `torchaudio==2.11.0+cpu`

## Windows Installation

1. **Create and activate a virtual environment (Python 3.11):**

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install PyTorch CPU wheels:**

   ```powershell
   pip install torch==2.11.0+cpu torchvision==0.26.0+cpu torchaudio==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
   ```

3. **Install core dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

   For the API and Streamlit app, install the production web dependencies too:

   ```powershell
   pip install -r requirements-production.txt
   ```

4. **Install development dependencies (optional):**

   ```powershell
   pip install -r requirements-dev.txt
   ```

5. **Install `evox` in editable mode:**

   ```powershell
   pip install -e . --no-deps
   ```

### Colab / Kaggle GPU Environment

`requirements-gpu.txt` does not declare or replace `torch`, `torchvision`, or `torchaudio`.
The project metadata supports Python 3.11–3.13. Keep the notebook's existing CUDA PyTorch stack and install the project dependencies with:

```bash
pip install -r requirements-gpu.txt
pip install -e . --no-deps
```

For AG News Parquet ingestion, install the optional extra:

```bash
pip install -e ".[ag_news]"
```

The optional `video` extra installs OpenCV for video decoding: `pip install -e ".[video]"`.

## Running Tests

```powershell
pytest -v
```

## Core Infrastructure (Sprint 03)

EVOX-AI provides foundational utilities for configuration, reproducibility, device management, logging, and abstract modality/memory interfaces:

### Configuration (`evox.utils.config`)

```python
from evox.utils import load_config

cfg = load_config("configs/default.yaml", overrides={"project": {"seed": 123}})
```

### Reproducibility (`evox.utils.reproducibility`)

```python
from evox.utils import set_seed

set_seed(seed=42, deterministic=True)
```

### Device Management (`evox.utils.device`)

```python
from evox.utils import get_device_info, select_device

device = select_device("auto")  # "auto" | "cpu" | "cuda"
info = get_device_info(device)
```

### Logging (`evox.utils.logging`)

```python
from evox.utils import get_logger

logger = get_logger("training", level="INFO", log_file="experiments/logs/run.log")
logger.info("Initialized EVOX-AI")
```

### Modality & Experience Memory Interfaces

- **Encoders (`evox.encoders`):** `BaseImageEncoder`, `BaseAudioEncoder`, `BaseTextEncoder`, and `BaseVideoEncoder` define the abstract `encode(inputs) -> torch.Tensor` contract returning `(batch_size, embedding_dim)` representations.
- **Memory (`evox.memory`):** `BaseExperienceMemory` defines the abstract `store(experience)`, `retrieve(query, top_k)`, and `clear()` contract for future continual learning and experience replay.

## Data Foundation & Evaluation (Sprints 04–05)

- **Schema & Validation (`evox.data.schemas`, `evox.data.validation`):** Unified `MultimodalSample` dataclass and `validate_manifest()` for manifest records, duplicate IDs, and optional file existence checks.
- **Registry & Splits (`evox.data.registry`, `evox.data.splits`):** `DatasetRegistry` for dataset metadata and `split_samples()` for deterministic, group-aware train/val/test splitting.
- **Modality Loaders (`evox.data.loaders`):** `load_image`, `load_audio`, `load_text`, and lazy-backend `load_video_frames` / `inspect_video_metadata`.
- **Evaluation (`evox.evaluation`):** `compute_classification_metrics()` and `ClassificationEvaluationProtocol` with `EvaluationMetadata`.
- **Dataset adapters:** CIFAR-10 Python batches, AG News Parquet, Speech Commands WAV split lists, and UCF101 split protocols 1–3.
- **Configuration:** `load_benchmark_samples("cifar10")` reads `configs/data.yaml`, returns explicit split lists, and creates validation from the official training partition where the dataset has no official validation split. Official train/test membership stays separate; the configured `subset_limit` also caps test samples. Use `null` for a full test partition.
- **CIFAR-10 image input:** `CIFAR10Adapter.load_tensors()` and `evox.data.loaders.load_image_sample()` decode indexed images from the pickle archive into `(3, 32, 32)` RGB `uint8` tensors.
- **Manifests:** A `BenchmarkLoadResult` can save a JSON provenance manifest with `result.save_manifest("data/manifests/run.json", include_checksums=True)`. Checksum calculation reads every referenced source file and can take time for audio/video sets.
- **License status:** CIFAR-10, AG News, and UCF101 terms are not treated as verified here. Speech Commands v0.02 declares CC BY 4.0; follow its attribution terms. Verify each source's terms before reuse or redistribution.
- **Docs:** See [DATASET_GUIDE.md](docs/DATASET_GUIDE.md) for directory layouts and [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) for split policy.

## Unified Data Pipeline (Phase 06)

`UnifiedDataPipeline` adapts Phase 05 `MultimodalSample` records or explicitly
constructed `PipelineSample` records into CPU tensors and PyTorch batches. It
does not create cross-modal pairs: examples in one batch must share dataset and
task, while missing modalities are represented with zero padding and presence
masks. See [DATA_PIPELINE.md](docs/DATA_PIPELINE.md) for tensor contracts and
configuration.

```python
from evox.data import UnifiedDataPipeline, load_benchmark_samples

benchmark = load_benchmark_samples("cifar10")
pipeline = UnifiedDataPipeline.from_yaml("configs/pipeline.yaml")
batch = next(iter(pipeline.build_dataloader(benchmark, split="train")))
images = batch["modalities"]["image"]  # float32 (B, 3, 224, 224), CPU
labels = batch["labels"]              # int64 (B,)
```

## Multimodal Model Architecture (Phase 07)

The configurable `MultimodalModel` provides lightweight image, audio, text,
and video encoders, modality-specific projections, and mask-aware concatenation
or mean fusion. It consumes Phase 06 batch mappings and returns structured
features; it does not train models or establish semantic alignment between the
independent benchmark datasets. See [MODEL_ARCHITECTURE.md](docs/MODEL_ARCHITECTURE.md).

```python
from evox.models import ModelConfig, MultimodalModel

model = MultimodalModel(ModelConfig.from_yaml("configs/model.yaml"))
output = model(batch)
fused_features = output.fused_embedding  # (B, 128)
```

## Training Infrastructure (Phase 08)

`evox.training` adds configurable task-specific classification heads and a
training engine over the Phase 07 backbone. Train image, audio, text, or video
benchmarks independently, with separate task label spaces, validation,
metrics, reproducible loaders, schedulers, early stopping, and resumable
checkpoints. Fused supervised training requires explicit per-sample alignment
provenance; the independent benchmark datasets are not paired and do not
demonstrate cross-modal semantic understanding. See [TRAINING.md](docs/TRAINING.md)
and the [example config](configs/training.yaml).

## Trained Image Intelligence (Phase 26)

Phase 26 adds CIFAR-10 training and a trained image-classification path to the
EVOX core and Streamlit UI. The UI provides image upload and preview, predicted
class, confidence, top-five results, inference latency, and session prediction
history. Training uses the official train/validation/test boundaries, selects
the checkpoint on validation data, and evaluates the official test set after
selection. Run `python scripts/train_cifar10_vision.py --device auto --epochs 8`
to train and produce the checkpoint and benchmark report. The device setting
falls back to CPU when CUDA is unavailable. See
[PHASE26_REAL_IMAGE_INTELLIGENCE.md](docs/PHASE26_REAL_IMAGE_INTELLIGENCE.md)
for preprocessing, checkpoint integration, benchmark context, and the next
phase prompt.

## Production Cloud Deployment (Phase 35)

The FastAPI service provides health/readiness checks and bounded inference
routes; Streamlit can call the API for hosted image predictions. Production
settings, Docker Compose, and Google Cloud Run service manifests are documented
in [PHASE35_PRODUCTION_CLOUD_DEPLOYMENT.md](docs/PHASE35_PRODUCTION_CLOUD_DEPLOYMENT.md).
No remote deployment is claimed. The Phase 34 CIFAR-10 benchmark remains
incomplete, with no metrics claimed.

## Final integration and release QA (Phase 36)

The final audit, local inference measurements, known model-quality limitations,
installation/run/API instructions, and verified/unverified release checks are in
the [final project report](docs/FINAL_EVOX_AI_REPORT.md),
[architecture](docs/FINAL_ARCHITECTURE.md),
[test report](docs/FINAL_TEST_REPORT.md), and
[known limitations](docs/KNOWN_LIMITATIONS.md). Phase 27 calibration/OOD
results from its original random-model experiment remain invalid, and Phase 33
explainability scores remain synthetic. Codex was the primary implementation
agent for Phase 36.

## Reliable Image Calibration and OOD Validation (Phase 37)

Phase 37 calibrates the actual Phase 26 CIFAR-10 checkpoint with disjoint
calibration, validation, and final-test indices, and evaluates OOD detection on
the licensed Fashion-MNIST test split. Final-test ECE improved from 0.02275 to
0.00968, NLL from 0.59386 to 0.59164, and Brier score from 0.29070 to 0.28977;
accuracy remained 79.41%. Fashion-MNIST OOD AUROC was 0.68157 before and 0.67883
after scaling, with only 12.26% of OOD samples detected at the chosen 95% ID
coverage threshold. This does not establish reliable general OOD detection.
The experiment requires local data and never downloads automatically. See
[Phase 37 protocol and results](docs/PHASE37_RELIABLE_IMAGE_CALIBRATION_OOD.md),
[metrics JSON](docs/PHASE37_CALIBRATION_OOD_METRICS.json), and the committed
[reliability](docs/assets/phase37_reliability.png) and
[OOD ROC](docs/assets/phase37_ood_roc.png) plots.

## Real Dataset Experiments (Phase 10)

The acquisition workflow downloads and validates the official CIFAR-10,
Speech Commands, and UCF101 sources plus the pinned AG News Parquet conversion.
The four datasets have been ingested and trained as separate CPU smoke
experiments; reports, checkpoints, and acquisition manifests stay local and
are excluded from Git. These bounded runs are not full-scale benchmark claims.
See [REAL_DATA_EXPERIMENTS.md](docs/REAL_DATA_EXPERIMENTS.md) for actual
results, split counts, dataset-term restrictions, and reproducible commands.

CIFAR-10, AG News, and UCF101 do not have a verified reuse license recorded in
this project. Speech Commands declares CC BY 4.0. Do not redistribute raw
datasets. The independent tasks do not demonstrate cross-modal understanding.

## Development Workflow

- **Primary Implementation (Phases 36–37):** Codex
- **Earlier Phase Contributions:** Antigravity and other contributors, as noted in the repository history
- **Architecture & Technical Review:** ChatGPT
- **Version Control:** GitHub (`main` branch)
