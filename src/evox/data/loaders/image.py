"""Image modality loader for EVOX-AI."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError


class ImageLoadError(RuntimeError):
    """Raised when an image file cannot be found, decoded, or converted."""


def load_image(path: str | Path) -> torch.Tensor:
    """Load an image file as an RGB ``torch.Tensor`` of shape ``(3, H, W)``.

    Preserves the original spatial resolution and ``uint8`` pixel values
    without applying arbitrary resizing or normalization.

    Args:
        path: Path to the image file.

    Returns:
        ``torch.Tensor`` with shape ``(3, H, W)`` and dtype ``torch.uint8``.

    Raises:
        ImageLoadError: If the file is missing, corrupt, or unsupported.
    """
    img_path = Path(path)
    if not img_path.is_file():
        raise ImageLoadError(f"Image file not found: '{img_path}'.")

    try:
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            array = np.array(rgb_img, dtype=np.uint8, copy=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"Failed to load image '{img_path}': {exc}") from exc

    return torch.from_numpy(array).permute(2, 0, 1).contiguous()
