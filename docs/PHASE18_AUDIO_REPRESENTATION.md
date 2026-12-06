# EVOX-AI — Phase 18: Advanced Audio Representation Learning

## 1. Architecture & Augmentations
- **Encoder (`MultiScaleResNetAudioEncoder` in `src/evox/encoders/audio.py`):** Log-mel spectrogram (`torchaudio.transforms.MelSpectrogram`) + per-sample normalization + residual 2D CNN stages with `BatchNorm2d`, `GELU`, and multi-scale global average pooling. Supports variable-length `attention_mask`.
- **Augmentations (`AdvancedAudioAugmenter`):** Random gain, Gaussian noise, and random time-shift during training; deterministic pass-through during evaluation.
- **Configuration ([configs/audio_representation.yaml](file:///c:/Users/Sriram/Documents/EVOX-AI/configs/audio_representation.yaml)):** `AudioRepresentationConfig.from_yaml()`.

## 2. Running Phase 18 Experiments
```powershell
python scripts/run_phase18_experiments.py
```
