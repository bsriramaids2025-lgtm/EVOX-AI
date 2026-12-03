import random

import numpy as np
import pytest
import torch

from evox.utils.reproducibility import set_seed


def test_set_seed_reproducibility() -> None:
    set_seed(42, deterministic=True)
    py_a = random.random()
    np_a = np.random.rand(4)
    th_a = torch.rand(4)

    set_seed(42, deterministic=True)
    py_b = random.random()
    np_b = np.random.rand(4)
    th_b = torch.rand(4)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.equal(th_a, th_b)

    # Reset deterministic flag after test
    set_seed(42, deterministic=False)


def test_set_seed_invalid_value() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        set_seed(-5)
