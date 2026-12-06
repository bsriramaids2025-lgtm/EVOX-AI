"""Phase 23 optimization, latency/throughput benchmarking, and robustness evaluation."""

import json
from pathlib import Path

import torch
from torch import nn

from evox.deployment import (
    DeploymentConfig,
    InferenceEngine,
    apply_dynamic_quantization,
    benchmark_inference,
    count_parameters,
    model_size_bytes,
)
from evox.encoders.image import ImageEncoder
from evox.encoders.text import TextEncoder
from evox.utils.reproducibility import set_seed


def main() -> None:
    cfg = DeploymentConfig.from_yaml("configs/deployment.yaml")
    set_seed(42)

    # 1. Image model benchmark
    img_model = nn.Sequential(
        ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True),
        nn.Linear(64, 10),
    )
    img_x = (torch.rand(cfg.batch_size, 3, 64, 64),)
    img_fp32 = {
        "params": count_parameters(img_model),
        "size_bytes": model_size_bytes(img_model),
        **benchmark_inference(img_model, img_x),
    }
    img_q = apply_dynamic_quantization(img_model)
    img_int8 = {
        "size_bytes": model_size_bytes(img_q),
        **benchmark_inference(img_q, img_x),
    }

    # 2. Text model benchmark
    txt_model = nn.Sequential(
        TextEncoder(vocab_size=3000, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128),
        nn.Linear(64, 4),
    )
    txt_x = (torch.randint(1, 3000, (cfg.batch_size, 32)),)
    txt_fp32 = {
        "params": count_parameters(txt_model),
        "size_bytes": model_size_bytes(txt_model),
        **benchmark_inference(txt_model, txt_x),
    }
    try:
        txt_q = apply_dynamic_quantization(txt_model)
        txt_int8 = {
            "size_bytes": model_size_bytes(txt_q),
            **benchmark_inference(txt_q, txt_x),
        }
    except Exception as exc:
        txt_int8 = {"status": "unsupported", "reason": str(exc)}

    # 3. InferenceEngine smoke test
    engine = InferenceEngine(img_model, device=cfg.device)
    pred = engine.predict(torch.rand(4, 3, 64, 64))

    results = {
        "device": cfg.device,
        "batch_size": cfg.batch_size,
        "image_model": {"fp32": img_fp32, "dynamic_int8": img_int8},
        "text_model": {"fp32": txt_fp32, "dynamic_int8": txt_int8},
        "inference_engine_smoke": {
            "num_predictions": len(pred.predicted_classes),
            "latency_ms": pred.latency_ms,
        },
    }
    out_dir = Path("experiments/phase23")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
