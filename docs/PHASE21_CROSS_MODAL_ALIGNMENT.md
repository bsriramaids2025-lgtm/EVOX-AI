# EVOX-AI — Phase 21: Cross-Modal Representation Alignment

## 1. Architecture (`src/evox/learning/alignment.py`)
- **`CrossModalAlignmentModel`:** Separate 2-layer MLP projection heads for `image`, `audio`, `text`, and `video` mapping into a shared L2-normalized embedding space with learnable `logit_scale`.
- **`clip_contrastive_loss()`:** Symmetric CLIP-style cross-entropy loss over genuinely paired embeddings.
- **`CrossModalRetriever`:** Cosine-similarity Top-K retrieval and `evaluate_retrieval()` computing Recall@1, Recall@5, Recall@10, MRR, and Median Rank.
- **Configuration ([configs/cross_modal_alignment.yaml](file:///c:/Users/Sriram/Documents/EVOX-AI/configs/cross_modal_alignment.yaml)):** `CrossModalAlignmentConfig.from_yaml()`.

## 2. Running Phase 21 Experiments
```powershell
python scripts/run_phase21_experiments.py
```
