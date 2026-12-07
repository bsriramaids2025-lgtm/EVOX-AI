# EVOX-AI — Phase 30: Multi-Seed Vision Evaluation & Generalization

## 1. Experimental Design (`scripts/run_phase30_multiseed_vision.py`)
- **Dataset:** CIFAR-10 (`800` train / `200` validation+calibration / `500` official test).
- **Model:** `ImageEncoder(input_size=(32, 32), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True, use_residual=True)` + `Linear(64, 10)`.
- **Seeds:** `2024`, `2025`, `2026`, `2027`, `2028` (5 independent runs).
- **Calibration:** `TemperatureScaler` fitted strictly on the 200-sample validation split per seed.
