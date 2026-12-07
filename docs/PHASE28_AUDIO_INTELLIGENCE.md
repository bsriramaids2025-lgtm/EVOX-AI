# EVOX-AI — Phase 28: End-to-End Audio Intelligence

## 1. Dataset & Training (`scripts/train_speech_commands_audio.py`)
- **Dataset:** Google Speech Commands v0.02 (`700` train / `175` val / `175` test, 35 classes, speaker-disjoint official splits, `seed=2026`).
- **Model:** `MultiScaleResNetAudioEncoder` (16 kHz, 64-bin log-mel spectrogram) + `Linear(64, 35)`.
- **Measured Results:**
  - Best Val Accuracy: `0.1086`
  - Test Accuracy: `0.0800` | Macro Precision: `0.0314` | Macro Recall: `0.0800` | Macro F1: `0.0389`
  - Avg Inference Latency: `1.78 ms / sample` on CPU.

## 2. Deployment Integration
- **Helper (`src/evox/deployment/ui_helpers.py`):** `predict_speech_commands_audio()` with silent-audio rejection, 16 kHz resampling, 1s padding/cropping, and top-k predictions.
- **FastAPI (`src/evox/deployment/api.py`):** `POST /predict/audio` endpoint.
- **Streamlit (`src/evox/deployment/ui.py`):** Audio Intelligence page connected to `predict_speech_commands_audio()`.
