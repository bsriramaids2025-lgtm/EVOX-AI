# EVOX-AI — Phase 19: Advanced Text Representation Learning

## 1. Architecture & Tokenization
- **Tokenizer (`AdvancedVocabTokenizer` in `src/evox/encoders/text.py`):** Train-only vocabulary with special tokens (`<PAD>=0`, `<UNK>=1`, `<CLS>=2`, `<SEP>=3`, `<MASK>=4`) and JSON `save_vocab()` / `load_vocab()`.
- **Encoder (`AdvancedTextEncoder`):** Transformer encoder with `encode_sequence()` for token-level Masked Language Modeling (MLM) and `encode()` supporting `cls` or `mean` pooling.
- **Configuration ([configs/text_representation.yaml](file:///c:/Users/Sriram/Documents/EVOX-AI/configs/text_representation.yaml)):** `TextRepresentationConfig.from_yaml()`.

## 2. Running Phase 19 Experiments
```powershell
python scripts/run_phase19_experiments.py
```
