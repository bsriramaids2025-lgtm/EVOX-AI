# EVOX-AI — Phase 14 Multi-Seed & Multi-Scale Experiments

## 1. Experimental Setup
- **Dataset:** `ashraq/fashion-product-images-small` (`train-00000.parquet`), stratified splits (`70%` train / `15%` val / `15%` test).
- **Seeds:** `2026`, `2027`, `2028` (mean ± std reported).
- **Executed Profiles:** `small` (`1,000` samples) and `medium` (`5,000` samples) on local CPU (`6m25s` total).
- **Prepared (Not Executed):** `large` (`10,000–20,000` samples) prepared for Colab/Kaggle GPU.

## 2. Results (Mean ± Std Across 3 Seeds)

### Small (`1,000` samples)
| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| `image_only` | `0.5475 ± 0.1062` | `0.3394 ± 0.0338` |
| `text_only` | `0.8653 ± 0.0441` | `0.8247 ± 0.0640` |
| `late_fusion` | `0.8653 ± 0.0465` | `0.7643 ± 0.1001` |
| `normalized_concat_fusion` | `0.8653 ± 0.0563` | **`0.8357 ± 0.1190`** |
| `weighted_fusion` | **`0.8962 ± 0.0101`** | `0.8291 ± 0.0466` |
| `normalized_concat_corrupted` | `0.5077 ± 0.1261` | `0.4263 ± 0.1620` |

### Medium (`5,000` samples)
| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| `image_only` | `0.7968 ± 0.1633` | `0.6879 ± 0.2587` |
| `text_only` | `0.9791 ± 0.0041` | `0.9728 ± 0.0021` |
| `late_fusion` | **`0.9853 ± 0.0093`** | **`0.9820 ± 0.0101`** |
| `normalized_concat_fusion` | `0.9586 ± 0.0387` | `0.9482 ± 0.0368` |
| `weighted_fusion` | `0.8053 ± 0.3107` | `0.7764 ± 0.3478` |
| `normalized_concat_corrupted` | `0.6185 ± 0.0263` | `0.5055 ± 0.0298` |
