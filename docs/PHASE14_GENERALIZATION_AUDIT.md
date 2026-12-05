# EVOX-AI — Phase 14 Generalization Audit

## 1. Repository & Dataset Baseline
- **Branch:** `main...origin/main` at `d389c48` (`Complete Phase 13 multimodal fusion optimization`).
- **Dataset:** `ashraq/fashion-product-images-small` (`train-00000.parquet`: `22,036` rows, 4 target `masterCategory` classes: `Apparel`, `Accessories`, `Footwear`, `Personal Care`).
- **Phase 13 Limitation:** Evaluated on a single `1,000`-sample subset (`150` test samples) and a single seed (`2026`), where `NormalizedConcatFusion` (`0.9200`) exceeded `text_only` (`0.9133`) by only 1 sample.

## 2. Generalization Risks Identified
1. **Class Imbalance:** `Apparel` (~48.5%), `Accessories` (~25.6%), `Footwear` (~20.9%), `Personal Care` (~4.8%). Stratified splitting is required so `Personal Care` is consistently represented.
2. **Text Leakage / Cue Strength:** `productDisplayName` often contains explicit category/product words (e.g., `"Shirt"`, `"Watch"`, `"Shoes"`), making `text_only` a very strong baseline (~91%+).
3. **Compute Profile:** Local CPU execution supports `small` (`1,000` samples) and `medium` (`5,000` samples) across 3 seeds (`2026`, `2027`, `2028`); `large` (`10,000–20,000` samples) is prepared for Colab/Kaggle GPU.
