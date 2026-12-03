"""Device detection and selection utilities for EVOX-AI."""

from typing import Any

import torch


class DeviceError(RuntimeError):
    """Raised when a requested compute device is invalid or unavailable."""


def select_device(preference: str = "auto") -> torch.device:
    """Select a PyTorch compute device based on availability and preference.

    Args:
        preference: One of ``"auto"``, ``"cpu"``, or ``"cuda"``.
            - ``"auto"``: selects ``cuda`` if available, otherwise ``cpu``.
            - ``"cpu"``: always selects ``cpu``.
            - ``"cuda"``: selects ``cuda`` or raises ``DeviceError`` if unavailable.

    Returns:
        Selected ``torch.device``.

    Raises:
        DeviceError: If ``preference`` is invalid or ``"cuda"`` is requested
            when CUDA is unavailable.
    """
    normalized = preference.strip().lower()
    if normalized not in ("auto", "cpu", "cuda"):
        raise DeviceError(
            f"Invalid device preference {preference!r}. Expected 'auto', 'cpu', or 'cuda'."
        )

    if normalized == "cpu":
        return torch.device("cpu")

    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise DeviceError(
                "CUDA device requested, but CUDA is not available in this environment."
            )
        return torch.device("cuda")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device_info(device: torch.device | None = None) -> dict[str, Any]:
    """Return structured metadata about the active or selected compute device.

    Args:
        device: Optional ``torch.device`` to inspect. Defaults to ``select_device("auto")``.

    Returns:
        Dictionary containing device type, CUDA availability, and device count/name.
    """
    target = device if device is not None else select_device("auto")
    cuda_available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "device": str(target),
        "type": target.type,
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
    }
    if target.type == "cuda" and cuda_available:
        index = target.index if target.index is not None else torch.cuda.current_device()
        info["device_name"] = torch.cuda.get_device_name(index)
    else:
        info["device_name"] = "CPU"
    return info
