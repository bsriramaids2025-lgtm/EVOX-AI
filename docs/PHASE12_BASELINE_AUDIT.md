# EVOX-AI — Phase 12 Baseline Audit

## 1. Repository & Test Baseline
- **Branch:** `main...origin/main` at `01e615b` (`Complete Phase 11 model performance improvements`).
- **Pytest Suite:** `123 passed, 2 skipped` (CUDA tests skipped on local CPU).
- **Existing Multimodal Support:** `MultimodalModel` (`src/evox/models/multimodal.py`) and `ConcatenationFusion` / `MaskedMeanFusion` (`src/evox/fusion/modules.py`) already support mask-aware fusion over `(B, D)` projected modality embeddings and `modality_presence` `(B, M)` boolean masks.

## 2. UCF101 Video Decoding Root Cause
- **Check:** `.venv\Scripts\python.exe -c "import cv2"` -> `ModuleNotFoundError: No module named 'cv2'`.
- **Root Cause:** `opencv-python` is not installed in the local `.venv` (it is listed as an optional dependency under `[project.optional-dependencies] video` in `pyproject.toml`).
- **Resolution Path:** Video frame decoding in `evox.data.loaders.video` raises `VideoBackendError` gracefully without breaking `evox` imports. Real UCF101 video training requires installing `opencv-python` (and is recommended on Colab/Kaggle GPU).
