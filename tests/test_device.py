import pytest
import torch

from evox.utils.device import DeviceError, get_device_info, select_device


def test_select_device_cpu() -> None:
    device = select_device("cpu")
    assert device == torch.device("cpu")


def test_select_device_auto_on_cpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device = select_device("auto")
    assert device == torch.device("cpu")


def test_select_device_cuda_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(DeviceError, match="CUDA is not available"):
        select_device("cuda")


def test_invalid_device_preference_raises() -> None:
    with pytest.raises(DeviceError, match="Invalid device preference"):
        select_device("mps")


def test_get_device_info_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = get_device_info(torch.device("cpu"))
    assert info["device"] == "cpu"
    assert info["type"] == "cpu"
    assert info["cuda_available"] is False
    assert info["cuda_device_count"] == 0
    assert info["device_name"] == "CPU"
