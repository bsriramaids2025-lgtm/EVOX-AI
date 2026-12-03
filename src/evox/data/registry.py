"""Lightweight dataset registry for EVOX-AI."""

from dataclasses import dataclass, field
from typing import Any

from evox.data.schemas import VALID_MODALITIES


class DatasetRegistryError(KeyError):
    """Raised on duplicate registration or lookup of an unknown dataset."""


@dataclass
class DatasetEntry:
    """Metadata record for a registered dataset.

    Does not automatically download datasets or assume local files exist.
    """

    name: str
    modality: str
    source: str
    local_path: str
    splits: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Dataset 'name' must be a non-empty string.")
        if self.modality not in VALID_MODALITIES:
            raise ValueError(
                f"Invalid modality {self.modality!r}. Must be one of {VALID_MODALITIES}."
            )


class DatasetRegistry:
    """In-memory registry for named multimodal dataset definitions."""

    def __init__(self) -> None:
        self._entries: dict[str, DatasetEntry] = {}

    def register(self, entry: DatasetEntry, *, replace: bool = False) -> None:
        """Register a dataset entry.

        Args:
            entry: ``DatasetEntry`` to register.
            replace: If ``True``, allow overwriting an existing entry with the
                same name. Defaults to ``False``.

        Raises:
            DatasetRegistryError: If ``entry.name`` is already registered and
                ``replace`` is ``False``.
        """
        if entry.name in self._entries and not replace:
            raise DatasetRegistryError(
                f"Dataset '{entry.name}' is already registered. Pass replace=True to overwrite."
            )
        self._entries[entry.name] = entry

    def get(self, name: str) -> DatasetEntry:
        """Retrieve a registered dataset entry by name.

        Raises:
            DatasetRegistryError: If ``name`` is not registered.
        """
        if name not in self._entries:
            available = sorted(self._entries.keys())
            raise DatasetRegistryError(
                f"Unknown dataset '{name}'. Registered datasets: {available}"
            )
        return self._entries[name]

    def list_datasets(self) -> list[str]:
        """Return sorted list of registered dataset names."""
        return sorted(self._entries.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._entries
