import io
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from evox.data.multimodal_aligned import (
    AlignedMultimodalSample,
    AlignmentValidationError,
    FashionProductAdapter,
    split_aligned_samples,
    validate_aligned_splits,
)
from evox.encoders.image import ImageEncoder
from evox.encoders.text import TextEncoder
from evox.fusion.modules import ConcatenationFusion


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(120, 60, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_fashion_adapter_and_leakage_prevention(tmp_path: Path) -> None:
    img_bytes = _png_bytes()
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "productDisplayName": [
                "Blue Cotton Shirt",
                "Leather Belt",
                "Running Shoes",
                "Face Wash",
                "Denim Jeans",
                "Sports Watch",
            ],
            "masterCategory": [
                "Apparel",
                "Accessories",
                "Footwear",
                "Personal Care",
                "Apparel",
                "Accessories",
            ],
            "image": [{"bytes": img_bytes} for _ in range(6)],
        }
    )
    df.to_parquet(tmp_path / "train-00000.parquet", index=False)

    adapter = FashionProductAdapter(tmp_path)
    samples = adapter.load_samples()
    assert len(samples) == 6
    assert samples[0].decode_image((64, 64)).shape == (3, 64, 64)

    tr, va, te = split_aligned_samples(samples, seed=42)
    validate_aligned_splits(tr, va, te)

    with pytest.raises(AlignmentValidationError, match="leakage"):
        validate_aligned_splits(tr, va + [tr[0]], te)


def test_mask_aware_image_text_fusion_forward_backward() -> None:
    img_enc = ImageEncoder(input_size=(64, 64), channels=(8, 16), feature_dim=32, use_batchnorm=True)
    txt_enc = TextEncoder(vocab_size=50, embedding_dim=32, feature_dim=32, max_length=16, num_heads=2, num_layers=1, feedforward_dim=32)
    fusion = ConcatenationFusion(modalities=("image", "text"), embedding_dim=32)

    imgs = torch.rand(2, 3, 64, 64)
    toks = torch.randint(1, 50, (2, 16))
    tmask = torch.ones(2, 16, dtype=torch.bool)
    presence = torch.tensor([[True, True], [True, False]])

    fused = fusion({"image": img_enc(imgs), "text": txt_enc(toks, tmask)}, presence, ("image", "text"))
    assert fused.shape == (2, 32)
    fused.sum().backward()
