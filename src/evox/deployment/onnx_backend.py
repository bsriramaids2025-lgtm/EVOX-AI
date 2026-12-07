"""ONNX export and ONNX Runtime inference backend for EVOX-AI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def export_to_onnx(
    model: nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    output_path: str | Path,
    *,
    input_names: list[str],
    output_names: list[str] | None = None,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    opset_version: int = 17,
) -> Path:
    """Export a PyTorch model to ONNX format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    torch.onnx.export(
        model_cpu,
        sample_inputs,
        str(out),
        input_names=input_names,
        output_names=output_names or ["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    return out


class ONNXInferenceSession:
    """Cross-platform ONNX Runtime inference wrapper with CPU/CUDA provider detection."""

    def __init__(self, onnx_path: str | Path, prefer_cuda: bool = False) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: '{self.onnx_path}'.")

        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if prefer_cuda and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        t0 = time.perf_counter()
        self.session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        self.load_seconds = time.perf_counter() - t0
        self.providers = self.session.get_providers()

    def predict(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        outputs = self.session.run(None, inputs)
        return outputs[0]

