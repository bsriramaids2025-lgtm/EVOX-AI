# EVOX-AI — Phase 31: ONNX Optimization & Cross-Platform Inference

## 1. Implementation (`src/evox/deployment/onnx_backend.py`)
- **`export_to_onnx()`:** Exports PyTorch models with dynamic batch axes and constant folding (opset 17).
- **`ONNXInferenceSession`:** Cross-platform ONNX Runtime wrapper with CPU/CUDA provider detection (`CPUExecutionProvider` / `CUDAExecutionProvider`).

## 2. Running Benchmarks
```powershell
python scripts/run_phase31_onnx.py
```
