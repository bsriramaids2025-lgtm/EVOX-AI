# EVOX-AI

**Experience-Driven Self-Adaptive Multimodal Intelligence.**

EVOX-AI is a modular research and engineering framework for multimodal intelligence, continual learning, and experience-driven adaptation across vision, audio, and text modalities.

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
│       ├── learning/        # Continual and self-adaptive learning logic
│       ├── memory/          # Experience replay and memory buffers
│       ├── tasks/           # Downstream task definitions
│       └── utils/           # Shared utilities
├── tests/                   # Pytest test suite
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Environment Requirements

- **OS:** Windows 10/11 (primary), Linux/macOS compatible
- **Python:** `3.11.15` (`>=3.11,<3.12`)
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

4. **Install development dependencies (optional):**

   ```powershell
   pip install -r requirements-dev.txt
   ```

5. **Install `evox` in editable mode:**

   ```powershell
   pip install -e . --no-deps
   ```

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

## Data Foundation & Evaluation (Sprint 04)

- **Schema & Validation (`evox.data.schemas`, `evox.data.validation`):** Unified `MultimodalSample` dataclass and `validate_manifest()` for manifest records, duplicate IDs, and optional file existence checks.
- **Registry & Splits (`evox.data.registry`, `evox.data.splits`):** `DatasetRegistry` for dataset metadata and `split_samples()` for deterministic, group-aware train/val/test splitting.
- **Modality Loaders (`evox.data.loaders`):** `load_image`, `load_audio`, `load_text`, and lazy-backend `load_video_frames` / `inspect_video_metadata`.
- **Evaluation (`evox.evaluation`):** `compute_classification_metrics()` and `ClassificationEvaluationProtocol` with `EvaluationMetadata`.
- **Docs:** See [DATASET_GUIDE.md](docs/DATASET_GUIDE.md) and [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).

## Development Workflow

- **Primary Implementation:** Antigravity
- **Secondary Coding & Review:** Codex
- **Architecture & Technical Review:** ChatGPT
- **Version Control:** GitHub (`main` branch)
