"""Model optimization utilities for EVOX-AI deployment."""

from __future__ import annotations

import io
import time
from typing import Any

import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters())


def model_size_bytes(model: nn.Module) -> int:
    """Measure serialized state_dict size in bytes."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def apply_dynamic_quantization(model: nn.Module) -> nn.Module:
    """Apply dynamic int8 quantization to Linear layers on CPU."""
    model_cpu = model.to("cpu").eval()
    return torch.ao.quantization.quantize_dynamic(
        model_cpu, {nn.Linear}, dtype=torch.qint8
    )


def benchmark_inference(
    model: nn.Module,
    sample_inputs: tuple[Any, ...],
    *,
    warmup: int = 3,
    iters: int = 20,
) -> dict[str, float]:
    """Measure average inference latency (ms) and throughput (samples/sec)."""
    model.eval()
    batch_size = sample_inputs[0].shape[0] if isinstance(sample_inputs[0], torch.Tensor) else 1
    with torch.no_grad():
        for _ in range(warmup):
            model(*sample_inputs)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(*sample_inputs)
        elapsed = time.perf_counter() - t0
    avg_sec = elapsed / max(1, iters)
    return {
        "latency_ms": avg_sec * 1000.0,
        "throughput_samples_per_sec": batch_size / max(avg_sec, 1e-9),
    }
