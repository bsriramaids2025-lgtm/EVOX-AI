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
pytest
```

## Development Workflow

- **Primary Implementation:** Antigravity
- **Secondary Coding & Review:** Codex
- **Architecture & Technical Review:** ChatGPT
- **Version Control:** GitHub (`main` branch)
