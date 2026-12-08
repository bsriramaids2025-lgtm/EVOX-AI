"""Reproducible Phase 37 CIFAR-10 calibration/OOD data utilities.

These helpers never download data. Fashion-MNIST is admitted only from the
official test IDX files after verifying the dataset's published MD5 values.
"""

from __future__ import annotations

import gzip
import hashlib
import math
import struct
from pathlib import Path

import numpy as np
import torch

FASHION_MNIST_TEST_FILES = {
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def reconstruct_phase26_train_validation_indices(
    *, train_size: int = 50_000, validation_size: int = 5_000, seed: int = 2026
) -> tuple[list[int], list[int]]:
    """Reproduce the Phase 26 torch.randperm partition exactly."""
    if isinstance(train_size, bool) or not isinstance(train_size, int) or train_size < 2:
        raise ValueError("train_size must be an integer of at least 2.")
    if (
        isinstance(validation_size, bool)
        or not isinstance(validation_size, int)
        or not 1 <= validation_size < train_size
    ):
        raise ValueError("validation_size must be between 1 and train_size - 1.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    permutation = torch.randperm(train_size, generator=torch.Generator().manual_seed(seed)).tolist()
    validation_indices = permutation[:validation_size]
    training_indices = permutation[validation_size:]
    if set(training_indices).intersection(validation_indices):
        raise RuntimeError("Phase 26 train/validation reconstruction produced overlapping indices.")
    return training_indices, validation_indices


def split_cifar10_calibration_test_indices(
    labels: torch.Tensor | np.ndarray | list[int], *, calibration_per_class: int = 200, seed: int = 3701
) -> tuple[list[int], list[int]]:
    """Make stratified, pairwise-disjoint calibration and final-test indices."""
    values = torch.as_tensor(labels, dtype=torch.long)
    if values.ndim != 1 or not len(values) or (values < 0).any() or (values >= 10).any():
        raise ValueError("CIFAR-10 labels must be a non-empty vector containing class IDs 0..9.")
    if isinstance(calibration_per_class, bool) or not isinstance(calibration_per_class, int) or calibration_per_class < 1:
        raise ValueError("calibration_per_class must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    generator = torch.Generator().manual_seed(seed)
    calibration: list[int] = []
    final_test: list[int] = []
    for class_id in range(10):
        class_indices = torch.where(values == class_id)[0]
        if len(class_indices) <= calibration_per_class:
            raise ValueError(
                f"Class {class_id} needs more than {calibration_per_class} examples "
                "to leave examples for final testing."
            )
        shuffled = class_indices[torch.randperm(len(class_indices), generator=generator)].tolist()
        calibration.extend(shuffled[:calibration_per_class])
        final_test.extend(shuffled[calibration_per_class:])
    if set(calibration).intersection(final_test) or len(calibration) + len(final_test) != len(values):
        raise RuntimeError("CIFAR-10 calibration/test split is not a disjoint partition.")
    return calibration, final_test


def calibrated_confidence_threshold(
    id_logits: torch.Tensor, *, temperature: float, target_id_coverage: float = 0.95
) -> float:
    """Set a low-confidence OOD threshold using calibration-ID examples only.

    The ``higher`` empirical quantile and strict ``confidence < threshold``
    decision are conservative: ties at the boundary remain in-distribution.
    """
    if id_logits.ndim != 2 or id_logits.shape[0] == 0 or id_logits.shape[1] < 2:
        raise ValueError("id_logits must have shape (N, C), with N > 0 and C >= 2.")
    if not torch.isfinite(id_logits).all():
        raise ValueError("id_logits must contain only finite values.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite.")
    if not math.isfinite(target_id_coverage) or not 0 < target_id_coverage < 1:
        raise ValueError("target_id_coverage must be within (0,1).")
    confidence = torch.softmax(id_logits.detach().float() / temperature, dim=1).max(dim=1).values
    quantile = torch.tensor(1.0 - target_id_coverage, dtype=confidence.dtype, device=confidence.device)
    return float(torch.quantile(confidence, quantile, interpolation="higher").item())


def _read_verified_gzip(root: Path, filename: str) -> bytes:
    path = root / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Fashion-MNIST test file is missing: '{path}'. Download only the official test files; "
            "the experiment intentionally does not download datasets."
        )
    compressed = path.read_bytes()
    observed = hashlib.md5(compressed, usedforsecurity=False).hexdigest()
    expected = FASHION_MNIST_TEST_FILES[filename]
    if observed != expected:
        raise ValueError(f"Fashion-MNIST file checksum mismatch for '{filename}'.")
    return gzip.decompress(compressed)


def load_fashion_mnist_test(root: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the verified official Fashion-MNIST test split without network I/O."""
    root_path = Path(root)
    images_raw = _read_verified_gzip(root_path, "t10k-images-idx3-ubyte.gz")
    labels_raw = _read_verified_gzip(root_path, "t10k-labels-idx1-ubyte.gz")
    if len(images_raw) < 16 or len(labels_raw) < 8:
        raise ValueError("Fashion-MNIST IDX payload is truncated.")
    image_magic, image_count, rows, columns = struct.unpack_from(">IIII", images_raw)
    label_magic, label_count = struct.unpack_from(">II", labels_raw)
    if image_magic != 2051 or label_magic != 2049 or rows != 28 or columns != 28:
        raise ValueError("Fashion-MNIST IDX headers are invalid.")
    if image_count != 10_000 or label_count != image_count:
        raise ValueError("Expected the complete 10,000-image Fashion-MNIST test split.")
    if len(images_raw) != 16 + image_count * rows * columns or len(labels_raw) != 8 + label_count:
        raise ValueError("Fashion-MNIST IDX payload lengths do not match their headers.")
    images = np.frombuffer(images_raw, dtype=np.uint8, offset=16).reshape(image_count, rows, columns).copy()
    labels = np.frombuffer(labels_raw, dtype=np.uint8, offset=8).copy()
    if (labels > 9).any():
        raise ValueError("Fashion-MNIST labels must be in the range 0..9.")
    return torch.from_numpy(images), torch.from_numpy(labels.astype(np.int64))
