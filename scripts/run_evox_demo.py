"""End-to-end demonstration of the unified EVOX-AI multimodal system."""

import torch

from evox import EVOX
from evox.utils.reproducibility import set_seed


def main() -> None:
    set_seed(2026)
    model = EVOX.from_config("configs/evox.yaml")

    img = torch.rand(2, 3, 64, 64)
    toks = torch.randint(1, 5000, (2, 32))
    tmask = torch.ones(2, 32, dtype=torch.bool)

    res_img = model.predict(image=img)
    print("Image-only:", res_img)

    res_txt = model.predict(text=toks, text_mask=tmask)
    print("Text-only:", res_txt)

    res_mm = model.predict(image=img, text=toks, text_mask=tmask)
    print("Image+Text Multimodal:", res_mm)


if __name__ == "__main__":
    main()
