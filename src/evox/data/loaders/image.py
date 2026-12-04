"""Image modality loader for EVOX-AI."""

import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from evox.data.schemas import MultimodalSample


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


def load_image_sample(
    sample: MultimodalSample,
    *,
    root_dir: str | Path,
    batch_cache: dict[str, np.ndarray] | None = None,
) -> torch.Tensor:
    """Load an image sample, including indexed images in the CIFAR-10 archive.

    ``MultimodalSample.data_ref`` is resolved relative to ``root_dir``. CIFAR
    samples reference a pickle batch and carry its row index in metadata.
    """
    if sample.modality != "image":
        raise ImageLoadError(f"Expected an image sample, got modality {sample.modality!r}.")
    if not sample.data_ref:
        raise ImageLoadError(f"Image sample '{sample.sample_id}' has no data_ref.")

    base = Path(root_dir)
    ref = Path(sample.data_ref)
    path = ref if ref.is_absolute() else base / ref
    if sample.metadata.get("dataset_format") != "cifar10_python_pickle":
        return load_image(path)

    try:
        key = str(path.resolve())
        if batch_cache is not None and key in batch_cache:
            data = batch_cache[key]
        else:
            with path.open("rb") as f:
                payload = pickle.load(f, encoding="bytes")
            if not isinstance(payload, dict):
                raise ValueError("batch payload must be a dictionary")
            raw_data = payload.get(b"data", payload.get("data"))
            data = np.asarray(raw_data)
            if data.ndim != 2 or data.shape[1] != 3072 or data.dtype != np.uint8:
                raise ValueError(f"invalid CIFAR batch data shape/dtype: {data.shape}/{data.dtype}")
            if batch_cache is not None:
                batch_cache[key] = data
        row_index = sample.metadata.get("batch_index")
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise ValueError("CIFAR sample is missing an integer batch_index")
        if row_index < 0 or row_index >= len(data):
            raise ValueError(f"batch_index {row_index} is outside the batch")
        from evox.data.adapters import CIFAR10Adapter

        return CIFAR10Adapter.decode_image(data[row_index])
    except (
        OSError,
        EOFError,
        ImportError,
        AttributeError,
        ValueError,
        TypeError,
        KeyError,
        pickle.PickleError,
    ) as exc:
        raise ImageLoadError(f"Failed to decode image sample '{sample.sample_id}': {exc}") from exc
