import io

import pytest
import torch
from PIL import Image

from evox import EVOX
from evox.deployment.ui_helpers import (
    get_system_status,
    load_json_safe,
    preprocess_image_file,
    preprocess_text_input,
    run_evox_inference,
)


def test_ui_helpers_preprocessing_and_inference() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 120, 220)).save(buf, format="PNG")
    buf.seek(0)
    img_t = preprocess_image_file(buf, size=(64, 64))
    assert img_t.shape == (1, 3, 64, 64)

    toks, mask = preprocess_text_input("blue cotton shirt", max_length=32)
    assert toks.shape == (1, 32)
    assert mask.shape == (1, 32)

    with pytest.raises(ValueError, match="non-empty"):
        preprocess_text_input("   ")

    model = EVOX.from_config("configs/evox.yaml")
    res = run_evox_inference(model, image=img_t, text_str="blue cotton shirt")
    assert res.used_modalities == ("image", "text")
    assert len(res.predictions) == 1

    status = get_system_status()
    assert "device" in status
    assert load_json_safe("experiments/final/final_results.json") is not None
