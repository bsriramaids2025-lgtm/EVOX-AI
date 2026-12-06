"""Deployment, optimization, and inference utilities for EVOX-AI."""

from evox.deployment.inference import DeploymentConfig, InferenceEngine, PredictionResult
from evox.deployment.optimization import (
    apply_dynamic_quantization,
    benchmark_inference,
    count_parameters,
    model_size_bytes,
)

__all__ = [
    "DeploymentConfig",
    "InferenceEngine",
    "PredictionResult",
    "apply_dynamic_quantization",
    "benchmark_inference",
    "count_parameters",
    "model_size_bytes",
]
