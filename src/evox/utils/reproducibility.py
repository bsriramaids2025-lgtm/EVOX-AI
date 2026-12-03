"""Reproducibility and random seed utilities for EVOX-AI."""

import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch random number generators.

    Seeds Python's ``random`` module, ``numpy.random``, PyTorch CPU RNG, and
    all available CUDA devices (when CUDA is available).

    Note on determinism:
        Setting ``deterministic=True`` enables ``torch.use_deterministic_algorithms(True)``
        and sets ``torch.backends.cudnn.deterministic = True`` / ``benchmark = False``
        when cuDNN is present. However, exact bit-for-bit reproducibility is not
        guaranteed across different hardware architectures (e.g., CPU vs. GPU),
        different PyTorch/CUDA versions, or operations without deterministic
        implementations.

    Args:
        seed: Non-negative integer seed value.
        deterministic: Whether to enable PyTorch deterministic algorithms.

    Returns:
        The seed value that was applied.

    Raises:
        ValueError: If ``seed`` is negative or not an integer.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer, got {seed!r}.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    else:
        torch.use_deterministic_algorithms(False)

    return seed
