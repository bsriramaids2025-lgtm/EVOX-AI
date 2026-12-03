import importlib
import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "evox.data",
        "evox.encoders",
        "evox.fusion",
        "evox.learning",
        "evox.memory",
        "evox.tasks",
        "evox.utils",
    ],
)
def test_evox_subpackage_imports(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module is not None
