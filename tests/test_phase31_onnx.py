from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from evox.deployment.onnx_backend import ONNXInferenceSession, export_to_onnx
from evox.encoders.image import ImageEncoder


def test_onnx_export_and_numerical_agreement(tmp_path: Path) -> None:
    model = nn.Sequential(
        ImageEncoder(input_size=(32, 32), channels=(8, 16), feature_dim=16, use_batchnorm=True),
        nn.Linear(16, 4),
    ).eval()

    x = torch.rand(2, 3, 32, 32)
    onnx_file = export_to_onnx(
        model,
        (x[:1],),
        tmp_path / "test_img.onnx",
        input_names=["image"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )
    assert onnx_file.is_file()

    sess = ONNXInferenceSession(onnx_file, prefer_cuda=False)
    with torch.no_grad():
        pt_out = model(x).numpy()
    ort_out = sess.predict({"image": x.numpy()})
    assert ort_out.shape == (2, 4)
    assert np.allclose(pt_out, ort_out, atol=1e-4)

    with pytest.raises(FileNotFoundError):
        ONNXInferenceSession(tmp_path / "missing.onnx")
