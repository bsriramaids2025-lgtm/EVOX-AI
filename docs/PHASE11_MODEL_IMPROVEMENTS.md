# EVOX-AI — Phase 11 Model Performance Improvements

## 1. Summary of Changes

- **Image (`src/evox/encoders/image.py`):** Added `use_batchnorm`, `use_residual` (`_ResidualConv2dBlock`), and `ImageAugmenter` (random crop with reflection padding + horizontal flip).
- **Text (`src/evox/encoders/text.py`):** Added `VocabTokenizer` (built strictly from training texts with `<PAD>`/`<UNK>` handling) to replace hash-collision tokenization.
- **Audio (`src/evox/encoders/audio.py`):** Added `LogMelAudioEncoder` (`torchaudio.transforms.MelSpectrogram` + log compression + per-sample normalization + 2D CNN with `BatchNorm2d`).
- **Video (`src/evox/encoders/video.py`):** Added `temporal_modeling=True` option (lightweight residual `Conv1d` over valid frame sequences).

## 2. Controlled Experiment Results (`experiments/phase11/comparison.json`, seed `2026`, CPU)

| Dataset | Baseline Acc / F1 | Improved Acc / F1 | Key Changes |
|---------|-------------------|-------------------|-------------|
| `cifar10` (1000 tr / 500 te) | `0.188` / `0.080` | **`0.380` / `0.360`** | `BatchNorm2d`, residual blocks, `ImageAugmenter`, cosine LR |
| `ag_news` (1000 tr / 500 te) | `0.328` / `0.323` (Phase 10) | **`0.500` / `0.497`** | `VocabTokenizer` (train-only vocab), cosine LR |
| `speech_commands` (350 tr / 175 te) | `0.029` / `0.002` | **`0.109` / `0.057`** | `LogMelAudioEncoder` (64-bin log-mel + `BatchNorm2d`) |
| `ucf101` | `0.010` / `0.0002` (Phase 10) | **Not executed** | `opencv-python` not installed in local CPU `.venv` |
