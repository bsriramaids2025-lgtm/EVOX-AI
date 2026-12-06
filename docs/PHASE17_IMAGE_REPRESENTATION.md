# EVOX-AI — Phase 17: Advanced Image Representation Learning

## 1. Architecture & Augmentations
- **Encoder (`MultiScaleResNetImageEncoder` in `src/evox/encoders/image.py`):** Residual convolutional stages with `BatchNorm2d`, `GELU`, and multi-scale global average pooling concatenated across all stages.
- **Augmentations (`AdvancedImageAugmenter`):** `RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter`, `RandomGrayscale`, `GaussianBlur`, and `RandomErasing` during training; deterministic `Resize` during evaluation.
- **SSL Objectives (`src/evox/learning/ssl.py`):** Supports `SimCLR` (`nt_xent_loss`) and `BYOL` (`byol_loss`), configured via `configs/image_representation.yaml`.

## 2. Running Phase 17 Experiments
```powershell
python scripts/run_phase17_experiments.py
```
