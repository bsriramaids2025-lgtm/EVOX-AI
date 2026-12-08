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


def test_deployment_config_yaml() -> None:
    cfg = DeploymentConfig.from_yaml("configs/deployment.yaml")
    assert cfg.device == "cpu"
    assert cfg.batch_size == 32
    assert cfg.quantization == "dynamic"


def test_inference_engine_and_optimization() -> None:
    model = nn.Sequential(
        ImageEncoder(input_size=(32, 32), channels=(8, 16), feature_dim=16, use_batchnorm=True),
        nn.Linear(16, 4),
    )
    assert count_parameters(model) > 0
    fp32_size = model_size_bytes(model)

    engine = InferenceEngine(model, device="cpu")
    res = engine.predict(torch.rand(3, 3, 32, 32))
    assert len(res.predicted_classes) == 3
    assert len(res.confidences) == 3
    assert res.latency_ms >= 0.0

    q_model = apply_dynamic_quantization(model)
    assert model_size_bytes(q_model) > 0
    bench = benchmark_inference(q_model, (torch.rand(2, 3, 32, 32),), warmup=1, iters=2)
    assert bench["latency_ms"] >= 0.0


def test_fastapi_openapi_and_endpoints() -> None:
    from fastapi.testclient import TestClient
    from evox.deployment.api import create_app
    from evox.deployment.production import ProductionSettings

    client = TestClient(create_app(settings=ProductionSettings(
        text_checkpoint="missing-text.pt", text_vocabulary="missing-vocab.json"
    )))
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    assert "/predict/text" in openapi_resp.json()["paths"]

    assert client.get("/docs").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/predict/text", json={"texts": ["hello"]}).status_code == 404
