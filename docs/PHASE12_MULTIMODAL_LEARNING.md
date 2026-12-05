# EVOX-AI — Phase 12: Real Multimodal Data Alignment and Fusion

## 1. Selected Aligned Multimodal Dataset
- **Dataset:** `ashraq/fashion-product-images-small` (Hugging Face Parquet shard 0: `train-00000-of-00002-6cff4c59f91661c3.parquet`, `136,091,680` bytes, `22,036` rows, `gated: False`).
- **Genuine Alignment:** Every row pairs a product `image` (PNG/JPEG bytes), `productDisplayName` (text), and `masterCategory` label under a unique `id`.
- **Subset Used:** `1,000` aligned samples (`700` train / `150` val / `150` test, `seed=2026`) across 4 categories (`Apparel`, `Accessories`, `Footwear`, `Personal Care`).

## 2. Architecture & Leakage Prevention
- **Adapter (`src/evox/data/multimodal_aligned.py`):** `FashionProductAdapter` validates required columns, rejects duplicate IDs and empty payloads, and `validate_aligned_splits()` enforces zero `sample_id` / `group_id` leakage across splits.
- **Fusion (`scripts/run_phase12_experiments.py`):** `AlignedFusionClassifier` combines `ImageEncoder` (`BatchNorm2d`, `64x64` RGB) and `TextEncoder` (`VocabTokenizer` fit strictly on train split) via mask-aware `ConcatenationFusion`.

## 3. Video (UCF101) Status
- `opencv-python` (`cv2`) is not installed in the local CPU `.venv`. Real UCF101 video training remains pending for a GPU environment with `opencv-python` installed.
