"""Deterministic train/validation/test splitting with group-aware leakage prevention."""

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from evox.data.schemas import MultimodalSample


class SplitError(ValueError):
    """Raised when split ratios or inputs are invalid."""


@dataclass(frozen=True)
class DatasetSplits:
    """Container for deterministic train, validation, and test sample splits."""

    train: list[MultimodalSample]
    val: list[MultimodalSample]
    test: list[MultimodalSample]


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(r < 0.0 or r > 1.0 for r in ratios):
        raise SplitError(f"Split ratios must be in [0.0, 1.0], got {ratios}.")
    total = sum(ratios)
    if abs(total - 1.0) > 1e-6:
        raise SplitError(f"Split ratios must sum to 1.0 (within 1e-6), got {total:.6f}.")


def split_samples(
    samples: Sequence[MultimodalSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_aware: bool = True,
) -> DatasetSplits:
    """Deterministically split samples into train, validation, and test sets.

    When ``group_aware=True``, samples sharing the same ``group_id`` are kept
    together in the same split to prevent data leakage across related samples
    (e.g., frames from the same video or turns from the same conversation).

    Limitations on very small datasets:
        When the number of samples (or groups) is smaller than 3, one or more
        splits may be empty because each indivisible unit (sample or group) can
        only be assigned to a single split.

    Args:
        samples: Sequence of ``MultimodalSample`` instances.
        train_ratio: Fraction of units assigned to train.
        val_ratio: Fraction of units assigned to validation.
        test_ratio: Fraction of units assigned to test.
        seed: Random seed for deterministic shuffling.
        group_aware: Whether to group by ``sample.group_id`` before splitting.

    Returns:
        ``DatasetSplits`` containing ``train``, ``val``, and ``test`` lists.

    Raises:
        SplitError: If ratios are invalid or ``samples`` is empty.
    """
    _validate_ratios(train_ratio, val_ratio, test_ratio)
    if not samples:
        raise SplitError("Cannot split an empty sample sequence.")

    rng = random.Random(seed)

    if group_aware:
        groups: dict[str, list[MultimodalSample]] = defaultdict(list)
        for sample in samples:
            key = sample.group_id if sample.group_id is not None else f"__ungrouped__{sample.sample_id}"
            groups[key].append(sample)
        units: list[list[MultimodalSample]] = [groups[k] for k in sorted(groups.keys())]
    else:
        units = [[s] for s in samples]

    rng.shuffle(units)

    n_units = len(units)
    n_train = int(round(n_units * train_ratio))
    n_val = int(round(n_units * val_ratio))
    if n_train + n_val > n_units:
        n_val = max(0, n_units - n_train)

    train_units = units[:n_train]
    val_units = units[n_train : n_train + n_val]
    test_units = units[n_train + n_val :]

    return DatasetSplits(
        train=[s for unit in train_units for s in unit],
        val=[s for unit in val_units for s in unit],
        test=[s for unit in test_units for s in unit],
    )
