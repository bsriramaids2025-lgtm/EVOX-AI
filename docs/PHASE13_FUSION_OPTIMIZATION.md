# EVOX-AI — Phase 13 Multimodal Fusion Optimization

## 1. Implemented Fusion Strategies (`src/evox/fusion/modules.py`)
- `NormalizedConcatFusion`: L2-normalizes present modality embeddings before concatenation fusion.
- `WeightedFusion`: Learned scalar-gated weighted average over present modality embeddings.
- `LateFusionHead`: Mask-aware weighted average over per-modality classification logits.
- **Training Protocol:** Frozen unimodal encoders for 4 epochs (fusion-head warm-up) followed by 4 epochs of end-to-end fine-tuning, with validation-based checkpoint selection.

## 2. Controlled Experiment Results (`experiments/phase13/comparison.json`, `700` tr / `150` va / `150` te, `seed=2026`)

| Strategy | Accuracy | Macro F1 | Missing Text Acc | Missing Image Acc |
|----------|----------|----------|------------------|-------------------|
| `image_only` | `0.2133` | `0.1035` | — | — |
| `text_only` | `0.9133` | `0.9112` | — | — |
| `late_fusion` | `0.9133` | `0.8927` | `0.2133` | `0.9133` |
| `normalized_concat_fusion` | **`0.9200`** | **`0.9098`** | **`0.7000`** | **`0.9067`** |
| `weighted_fusion` | `0.8867` | `0.8847` | — | — |
