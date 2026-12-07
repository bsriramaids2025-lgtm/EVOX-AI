"""Phase 31: ONNX export, numerical validation, and PyTorch vs. ONNX Runtime benchmarks."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evox.deployment.onnx_backend import ONNXInferenceSession, export_to_onnx
from evox.encoders.image import ImageEncoder
from evox.utils.reproducibility import set_seed


def _bench_pytorch(model: nn.Module, x: torch.Tensor, iters: int = 30) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(x)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
    return ((time.perf_counter() - t0) / iters) * 1000.0


def _bench_onnx(sess: ONNXInferenceSession, x_np: np.ndarray, input_name: str, iters: int = 30) -> float:
    for _ in range(5):
        sess.predict({input_name: x_np})
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.predict({input_name: x_np})
    return ((time.perf_counter() - t0) / iters) * 1000.0


def main() -> None:
    set_seed(2026)
    out_dir = Path("experiments/phase31")
    out_dir.mkdir(parents=True, exist_ok=True)

    img_model = nn.Sequential(
        ImageEncoder(input_size=(32, 32), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True, use_residual=True),
        nn.Linear(64, 10),
    ).eval()

    x_single = torch.rand(1, 3, 32, 32)
    x_batch = torch.rand(32, 3, 32, 32)
    onnx_path = export_to_onnx(
        img_model,
        (x_single,),
        out_dir / "image_classifier.onnx",
        input_names=["image"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )

    sess = ONNXInferenceSession(onnx_path, prefer_cuda=False)
    with torch.no_grad():
        pt_out = img_model(x_batch).numpy()
    ort_out = sess.predict({"image": x_batch.numpy()})
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    pt_single_ms = _bench_pytorch(img_model, x_single)
    pt_batch_ms = _bench_pytorch(img_model, x_batch)
    ort_single_ms = _bench_onnx(sess, x_single.numpy(), "image")
    ort_batch_ms = _bench_onnx(sess, x_batch.numpy(), "image")

    results = {
        "image_classifier": {
            "onnx_size_bytes": onnx_path.stat().st_size,
            "onnx_load_seconds": sess.load_seconds,
            "providers": sess.providers,
            "max_abs_diff": max_abs_diff,
            "pytorch_single_ms": pt_single_ms,
            "onnx_single_ms": ort_single_ms,
            "pytorch_batch32_ms": pt_batch_ms,
            "onnx_batch32_ms": ort_batch_ms,
            "pytorch_throughput": 32.0 / (pt_batch_ms / 1000.0),
            "onnx_throughput": 32.0 / (ort_batch_ms / 1000.0),
        }
    }
    (out_dir / "onnx_benchmarks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
