# EVOX-AI — Phase 16: Self-Supervised Learning & Representation Learning

## 1. SSL Architecture (`src/evox/learning/ssl.py`, `configs/ssl.yaml`)
- **Image (`CIFAR-10`):** SimCLR two-view contrastive learning (`augment_image_views` + `ImageEncoder` + `SSLProjectionHead` + `nt_xent_loss`).
- **Audio (`Speech Commands`):** Two-view contrastive learning over log-mel spectrograms (`augment_audio_views` + `LogMelAudioEncoder` + `nt_xent_loss`).
- **Text (`AG News`):** Masked token prediction (`mask_text_tokens` + `TextEncoder`).
- **Video (`Synthetic`):** Two-view clip contrastive learning (`augment_video_views` + `VideoEncoder(temporal_modeling=True)` + `nt_xent_loss`). Real UCF101 SSL requires `opencv-python`.
- **Downstream Evaluation:** `linear_probe_eval()` freezes the encoder and trains a linear classifier on top of extracted representations, comparing SSL-pretrained vs. randomly initialized encoders.

## 2. Running SSL Experiments
```powershell
python scripts/run_phase16_experiments.py
```
