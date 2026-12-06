from pathlib import Path

import pytest
import torch

from evox import EVOX


def test_evox_unified_interface_and_missing_modalities(tmp_path: Path) -> None:
    model = EVOX.from_config("configs/evox.yaml")
    assert model.checkpoint_loaded is False

    img = torch.rand(2, 3, 64, 64)
    toks = torch.randint(1, 5000, (2, 32))
    tmask = torch.ones(2, 32, dtype=torch.bool)

    r_img = model.predict(image=img)
    assert r_img.used_modalities == ("image",)
    assert len(r_img.predictions) == 2

    r_txt = model.predict(text=toks, text_mask=tmask)
    assert r_txt.used_modalities == ("text",)

    r_mm = model.predict(image=img, text=toks, text_mask=tmask)
    assert r_mm.used_modalities == ("image", "text")

    with pytest.raises(ValueError, match="At least one"):
        model.predict()

    ckpt_path = tmp_path / "evox.pt"
    torch.save(model.state_dict(), ckpt_path)
    restored = EVOX.from_config("configs/evox.yaml", checkpoint_path=ckpt_path, strict_checkpoint=True)
    assert restored.checkpoint_loaded is True
