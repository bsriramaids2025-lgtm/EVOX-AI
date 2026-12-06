# EVOX-AI — Phase 20: Advanced Video Representation Learning

## 1. Architecture & Augmentations
- **Encoder (`TemporalTransformerVideoEncoder` in `src/evox/encoders/video.py`):** Applies a spatial `ImageEncoder` to valid frames, adds temporal positional embeddings, processes the sequence with a `TransformerEncoder` (`src_key_padding_mask=~frame_mask`), and performs masked temporal mean pooling.
- **Augmentations (`AdvancedVideoAugmenter`):** Spatial horizontal flip and Gaussian noise during training; deterministic pass-through during evaluation.
- **Configuration ([configs/video_representation.yaml](file:///c:/Users/Sriram/Documents/EVOX-AI/configs/video_representation.yaml)):** `VideoRepresentationConfig.from_yaml()`.

## 2. UCF101 Status
- `opencv-python` (`cv2`) is not installed in the local CPU `.venv`. Real UCF101 video SSL remains pending for a GPU environment with `opencv-python`. `scripts/run_phase20_experiments.py` runs a clearly labelled synthetic clip SSL smoke experiment.
