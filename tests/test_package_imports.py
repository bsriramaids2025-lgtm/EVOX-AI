import importlib
import pytest

import evox


def test_evox_version() -> None:
    assert evox.__version__ == "0.1.0"


@pytest.mark.parametrize(
    "module_name",
    [
        "evox.data",
        "evox.benchmarking",
        "evox.encoders",
        "evox.fusion",
        "evox.learning",
        "evox.memory",
        "evox.models",
        "evox.tasks",
        "evox.training",
        "evox.utils",
    ],
)
def test_evox_subpackage_imports(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module is not None
