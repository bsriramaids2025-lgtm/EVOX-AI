# EVOX-AI — Phase 13 Multimodal Fusion Audit

## 1. Phase 12 Baseline Summary
From `experiments/phase12/comparison.json` (`ashraq/fashion-product-images-small`, `700` train / `150` val / `150` test, `seed=2026`):
- **Image-only:** `accuracy = 0.6800`, `macro_f1 = 0.5412`
- **Text-only:** `accuracy = 0.8533`, `macro_f1 = 0.8385`
- **Image + Text Fusion:** `accuracy = 0.4533`, `macro_f1 = 0.1560`
- **Image + Text Fusion (missing text):** `accuracy = 0.4533`, `macro_f1 = 0.1560`

## 2. Root Cause A: Majority-Class Collapse
1. **Joint Optimization Bottleneck:** Training `ImageEncoder`, `TextEncoder`, `ConcatenationFusion`, and the classification head simultaneously from scratch for only 6 epochs on 700 samples caused slow/unstable joint gradient flow.
2. **Class Imbalance:** `Apparel` is the majority class (~45.3% of the dataset). Early in joint training, minimizing cross-entropy converged to predicting `Apparel` for every sample (`recall = 0.25` across 4 classes).

## 3. Root Cause B: Identical Missing-Text Results
- `ConcatenationFusion` correctly zeros out absent modality embeddings when `presence[:, 1] = False`.
- However, because the Phase 12 checkpoint had collapsed to a constant majority-class predictor (`Apparel` for all 150 test samples), zeroing out text features still yielded the exact same constant `Apparel` predictions—resulting in identical `0.4533` accuracy.
