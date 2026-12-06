# EVOX-AI — Phase 22: Advanced Multimodal Reasoning & Fusion

## 1. Fusion Architectures (`src/evox/fusion/advanced.py`)
- **`CrossAttentionFusion`:** Multi-head self-attention across modality tokens with `key_padding_mask=~presence` and masked mean pooling.
- **`GatedMultimodalFusion`:** Dynamic input-dependent softmax gating over present modalities (`-inf` masking for absent modalities).
- **`TransformerMultimodalFusion`:** Learnable modality embeddings + `TransformerEncoder` over modality tokens with `src_key_padding_mask=~presence`.
- **Configuration ([configs/advanced_multimodal_fusion.yaml](file:///c:/Users/Sriram/Documents/EVOX-AI/configs/advanced_multimodal_fusion.yaml)):** `AdvancedFusionConfig.from_yaml()`.

## 2. Running Phase 22 Experiments
```powershell
python scripts/run_phase22_experiments.py
```
