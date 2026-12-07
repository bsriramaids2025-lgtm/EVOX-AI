# EVOX-AI — Phase 29 & 29.1: End-to-End Video Intelligence

## 1. Real UCF101 Subset Training (`scripts/train_ucf101_video.py`)
- **Environment:** `opencv-python==5.1.0.95` installed in `.venv` (CPU).
- **Dataset:** UCF101 (`trainlist01.txt` / `testlist01.txt`, 5-class subset: `ApplyEyeMakeup`, `ApplyLipstick`, `Archery`, `BabyCrawling`, `BalanceBeam`; `12` train clips, `7` test clips, `8` frames/clip, `64x64`).
- **Model:** `TemporalTransformerVideoEncoder` + `Linear(64, 5)`.
- **Measured Results (`experiments/phase29/video_metrics.json`):**
  - Top-1 Accuracy: `0.2857` | Top-5 Accuracy: `1.0000` | Macro F1: `0.0889`
  - Training Time: `0.28s` | Avg Inference Latency: `1.60 ms / clip`
