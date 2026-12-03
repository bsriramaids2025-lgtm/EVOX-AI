from typing import Any

import pytest
import torch

from evox.encoders import (
    BaseAudioEncoder,
    BaseImageEncoder,
    BaseTextEncoder,
    BaseVideoEncoder,
)
from evox.memory import BaseExperienceMemory


@pytest.mark.parametrize(
    "cls",
    [BaseImageEncoder, BaseAudioEncoder, BaseTextEncoder, BaseVideoEncoder],
)
def test_encoder_interfaces_are_abstract(cls: type) -> None:
    with pytest.raises(TypeError):
        cls(embedding_dim=128)


def test_concrete_image_encoder_contract() -> None:
    class DummyImageEncoder(BaseImageEncoder):
        def encode(self, inputs: torch.Tensor) -> torch.Tensor:
            return torch.zeros(inputs.shape[0], self.embedding_dim)

    encoder = DummyImageEncoder(embedding_dim=64)
    assert encoder.modality == "image"
    out = encoder.encode(torch.rand(2, 3, 32, 32))
    assert out.shape == (2, 64)


def test_memory_interface_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseExperienceMemory()


def test_concrete_memory_contract() -> None:
    class DummyMemory(BaseExperienceMemory):
        def __init__(self) -> None:
            self._items: list[dict[str, Any]] = []

        def store(self, experience: dict[str, Any]) -> None:
            self._items.append(experience)

        def retrieve(self, query: Any, top_k: int = 5) -> list[dict[str, Any]]:
            return self._items[:top_k]

        def clear(self) -> None:
            self._items.clear()

    mem = DummyMemory()
    mem.store({"id": 1, "modality": "image"})
    assert len(mem.retrieve("query", top_k=5)) == 1
    mem.clear()
    assert mem.retrieve("query", top_k=5) == []
