# EVOX-AI — Phase 11 Baseline Performance Audit

## 1. Phase 10 Smoke Benchmark Summary

From `experiments/phase10-smoke/comparison.json` (seed `2026`, `scale="small"`, CPU):

| Modality | Dataset | Classes | Train / Val / Test | Params | Accuracy | Macro F1 |
|----------|---------|---------|--------------------|--------|----------|----------|
| Image | `cifar10` | 10 | 824 / 176 / 1000 | 16,490 | 0.103 | 0.0348 |
| Text | `ag_news` | 4 | 824 / 176 / 1000 | 2,037,252 | 0.328 | 0.3226 |
| Audio | `speech_commands` | 35 | 1000 / 1000 / 1000 | 12,707 | 0.028 | 0.0016 |
| Video | `ucf101` | 101 | 823 / 183 / 1005 | 17,685 | 0.010 | 0.0002 |

All four modalities performed near random chance (`1/10 = 0.10`, `1/4 = 0.25`, `1/35 = 0.0286`, `1/101 = 0.0099`).

## 2. Root Causes by Modality

1. **Image (`ImageEncoder`, `src/evox/encoders/image.py`):**
   - Shallow 3-layer strided CNN without `BatchNorm2d` or residual connections.
   - No image data augmentation (random crop, horizontal flip) or dataset-specific normalization.
   - Only 3 epochs on 824 training samples without LR scheduling.

2. **Text (`TextEncoder`, `src/evox/encoders/text.py`):**
   - Relies on a deterministic hash tokenizer, causing hash collisions and noisy token-ID assignments.
   - Needs a vocabulary-based tokenizer (`VocabTokenizer`) built on the training split only (no val/test leakage) with `<PAD>`/`<UNK>` handling.

3. **Audio (`AudioEncoder`, `src/evox/encoders/audio.py`):**
   - Raw 1D waveform `Conv1d` with only 3 layers (`12,707` params) and no `BatchNorm1d`.
   - Raw waveforms at 16 kHz (16,000 samples) are difficult to learn from scratch in 3 epochs; **log-mel spectrogram** features (`torchaudio.transforms.MelSpectrogram` + log compression) + 2D/1D Conv with BatchNorm are much stronger.

4. **Video (`VideoEncoder`, `src/evox/encoders/video.py`):**
   - Uses a weak `ImageEncoder` without `BatchNorm2d` and simple mean-pooling across frames, discarding temporal order.
   - Needs stronger frame encoding and lightweight temporal modeling (e.g., temporal 1D conv / residual block or attention pooling) while preserving `frame_mask`.
