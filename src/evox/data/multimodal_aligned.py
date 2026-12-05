"""Aligned multimodal dataset adapter and validation for EVOX-AI."""

import io
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from evox.data.splits import _validate_ratios


class AlignmentValidationError(ValueError):
    """Raised when aligned multimodal samples or splits fail validation."""


@dataclass(frozen=True)
class AlignedMultimodalSample:
    """Single recording/item with genuinely aligned modalities."""

    sample_id: str
    image_bytes: bytes
    text: str
    label: str
    group_id: str
    source: str = "ashraq/fashion-product-images-small"
    metadata: dict[str, Any] = field(default_factory=dict)

    def decode_image(self, size: tuple[int, int] = (64, 64)) -> torch.Tensor:
        """Decode image bytes into float32 RGB ``(3, H, W)`` tensor in ``[0, 1]``."""
        with Image.open(io.BytesIO(self.image_bytes)) as img:
            rgb = img.convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def validate_aligned_splits(
    train: list[AlignedMultimodalSample],
    val: list[AlignedMultimodalSample],
    test: list[AlignedMultimodalSample],
) -> None:
    """Ensure zero sample_id or group_id leakage across train/val/test splits."""
    tr_ids = {s.sample_id for s in train}
    va_ids = {s.sample_id for s in val}
    te_ids = {s.sample_id for s in test}
    if tr_ids & va_ids or tr_ids & te_ids or va_ids & te_ids:
        raise AlignmentValidationError("Sample ID leakage detected across splits.")

    tr_grp = {s.group_id for s in train}
    va_grp = {s.group_id for s in val}
    te_grp = {s.group_id for s in test}
    if tr_grp & va_grp or tr_grp & te_grp or va_grp & te_grp:
        raise AlignmentValidationError("Group ID leakage detected across splits.")


class FashionProductAdapter:
    """Adapter for ``ashraq/fashion-product-images-small`` Parquet shards."""

    ALLOWED_CATEGORIES = ("Apparel", "Accessories", "Footwear", "Personal Care")

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)

    def load_samples(
        self,
        limit: int | None = None,
        seed: int = 42,
    ) -> list[AlignedMultimodalSample]:
        if not self.root_dir.is_dir():
            raise AlignmentValidationError(f"Dataset directory not found: '{self.root_dir}'.")
        parquet_files = sorted(self.root_dir.glob("*.parquet"))
        if not parquet_files:
            raise AlignmentValidationError(f"No Parquet files found in '{self.root_dir}'.")

        df = pd.read_parquet(parquet_files[0])
        required_cols = {"id", "image", "productDisplayName", "masterCategory"}
        if not required_cols.issubset(df.columns):
            raise AlignmentValidationError(
                f"Parquet missing required columns: {required_cols - set(df.columns)}."
            )

        seen_ids: set[str] = set()
        samples: list[AlignedMultimodalSample] = []
        for _, row in df.iterrows():
            cat = row["masterCategory"]
            if cat not in self.ALLOWED_CATEGORIES:
                continue
            sid = str(row["id"])
            if sid in seen_ids:
                raise AlignmentValidationError(f"Duplicate sample_id '{sid}' in dataset.")
            text = row["productDisplayName"]
            img_obj = row["image"]
            if not isinstance(text, str) or not text.strip():
                continue
            if not isinstance(img_obj, dict) or not isinstance(img_obj.get("bytes"), (bytes, bytearray)):
                continue
            seen_ids.add(sid)
            samples.append(
                AlignedMultimodalSample(
                    sample_id=f"fashion:{sid}",
                    image_bytes=bytes(img_obj["bytes"]),
                    text=text.strip(),
                    label=str(cat),
                    group_id=f"fashion:{sid}",
                    metadata={
                        "subCategory": str(row.get("subCategory", "")),
                        "articleType": str(row.get("articleType", "")),
                    },
                )
            )
            if limit is not None and len(samples) >= limit * 3:
                break

        if limit is not None and len(samples) > limit:
            rng = random.Random(seed)
            rng.shuffle(samples)
            samples = samples[:limit]

        if not samples:
            raise AlignmentValidationError("No valid aligned multimodal samples loaded.")
        return samples


def split_aligned_samples(
    samples: list[AlignedMultimodalSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[AlignedMultimodalSample], list[AlignedMultimodalSample], list[AlignedMultimodalSample]]:
    """Deterministically split aligned samples with zero leakage."""
    _validate_ratios(train_ratio, val_ratio, test_ratio)
    if len(samples) < 3:
        raise AlignmentValidationError("Need at least 3 samples to form train/val/test splits.")

    rng = random.Random(seed)
    items = list(samples)
    rng.shuffle(items)

    n = len(items)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    train = items[:n_train]
    val = items[n_train : n_train + n_val]
    test = items[n_train + n_val :]
    validate_aligned_splits(train, val, test)
    return train, val, test


def stratified_split_aligned_samples(
    samples: list[AlignedMultimodalSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[AlignedMultimodalSample], list[AlignedMultimodalSample], list[AlignedMultimodalSample]]:
    """Deterministically split aligned samples with class stratification and zero leakage."""
    from collections import defaultdict

    _validate_ratios(train_ratio, val_ratio, test_ratio)
    if len(samples) < 3:
        raise AlignmentValidationError("Need at least 3 samples to form train/val/test splits.")

    rng = random.Random(seed)
    by_label: dict[str, list[AlignedMultimodalSample]] = defaultdict(list)
    for s in samples:
        by_label[s.label].append(s)

    train: list[AlignedMultimodalSample] = []
    val: list[AlignedMultimodalSample] = []
    test: list[AlignedMultimodalSample] = []

    for label in sorted(by_label.keys()):
        bucket = list(by_label[label])
        rng.shuffle(bucket)
        n = len(bucket)
        n_tr = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n - 1)
        n_va = max(1, int(round(n * val_ratio))) if n - n_tr >= 2 else 0
        train.extend(bucket[:n_tr])
        val.extend(bucket[n_tr : n_tr + n_va])
        test.extend(bucket[n_tr + n_va :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    validate_aligned_splits(train, val, test)
    return train, val, test
