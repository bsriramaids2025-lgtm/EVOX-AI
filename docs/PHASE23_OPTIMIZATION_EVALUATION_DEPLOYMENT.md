# EVOX-AI — Phase 23: Model Optimization, Evaluation & Deployment

## 1. Architecture
- **Optimization (`src/evox/deployment/optimization.py`):** `apply_dynamic_quantization()`, `benchmark_inference()`, `count_parameters()`, `model_size_bytes()`.
- **Inference (`src/evox/deployment/inference.py`):** `InferenceEngine` and `DeploymentConfig` ([configs/deployment.yaml](file:///c:/Users/Sriram/Documents/EVOX-AI/configs/deployment.yaml)).
- **REST API & UI:** FastAPI app (`src/evox/deployment/api.py`) and Streamlit demo (`src/evox/deployment/ui.py`) with optional dependency checks.

## 2. Running Benchmarks
```powershell
python scripts/run_phase23_benchmarks.py
```
