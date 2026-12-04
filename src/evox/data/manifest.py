"""Validated, reproducible dataset manifest serialization for EVOX-AI."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from evox.data.schemas import VALID_MODALITIES

_VALID_SPLITS = {"train", "val", "validation", "test"}
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """Raised when a dataset manifest is invalid or cannot be serialized."""


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ManifestError(f"Cannot compute checksum; file not found: '{file_path}'.")
    digest = hashlib.sha256()
    try:
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ManifestError(f"Cannot read file for checksum '{file_path}': {exc}") from exc
    return digest.hexdigest()


@dataclass(frozen=True)
class SampleManifest:
    """Serializable reference to a sample and its source record."""

    sample_id: str
    modality: str
    split: str
    label: int | str | None = None
    data_ref: str | None = None
    source_file: str | None = None
    group_id: str | None = None
    checksum: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ManifestError("SampleManifest.sample_id must be a non-empty string.")
        if self.modality not in VALID_MODALITIES:
            raise ManifestError(f"Invalid sample modality {self.modality!r}.")
        if self.split not in _VALID_SPLITS:
            raise ManifestError(f"Invalid sample split {self.split!r}.")
        if self.label is not None and (
            isinstance(self.label, bool) or not isinstance(self.label, (int, str))
        ):
            raise ManifestError("SampleManifest.label must be an integer, string, or null.")
        for field_name in ("data_ref", "source_file", "group_id"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ManifestError(f"SampleManifest.{field_name} must be a non-empty string or null.")
        if self.checksum is not None and (
            not isinstance(self.checksum, str) or not _SHA256_PATTERN.fullmatch(self.checksum)
        ):
            raise ManifestError("SampleManifest.checksum must be a lowercase SHA-256 hex digest or null.")
        if not isinstance(self.metadata, dict):
            raise ManifestError("SampleManifest.metadata must be a dictionary.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SampleManifest":
        if not isinstance(data, dict):
            raise ManifestError("SampleManifest payload must be a dictionary.")
        try:
            return cls(
                sample_id=data["sample_id"],
                modality=data["modality"],
                split=data["split"],
                label=data.get("label"),
                data_ref=data.get("data_ref"),
                source_file=data.get("source_file"),
                group_id=data.get("group_id"),
                checksum=data.get("checksum"),
                metadata=data.get("metadata", {}),
            )
        except KeyError as exc:
            raise ManifestError(f"Missing required sample manifest field: {exc}") from exc


@dataclass
class DatasetManifest:
    """Reproducible benchmark dataset manifest with validated JSON serialization."""

    dataset_name: str
    modality: str
    dataset_revision: str
    source_url: str
    split_protocol: str
    seed: int
    license_status: str
    label_mapping: dict[str, int | str] = field(default_factory=dict)
    preprocessing: dict[str, Any] = field(default_factory=dict)
    subset_selection: dict[str, Any] = field(default_factory=dict)
    dataset_metadata: dict[str, Any] = field(default_factory=dict)
    samples: list[SampleManifest] = field(default_factory=list)

    def __post_init__(self) -> None:
        for field_name in (
            "dataset_name",
            "dataset_revision",
            "source_url",
            "split_protocol",
            "license_status",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ManifestError(f"DatasetManifest.{field_name} must be a non-empty string.")
        if self.modality not in VALID_MODALITIES:
            raise ManifestError(f"Invalid dataset modality {self.modality!r}.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ManifestError("DatasetManifest.seed must be a non-negative integer.")
        if not isinstance(self.label_mapping, dict) or any(
            not isinstance(key, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, str))
            for key, value in self.label_mapping.items()
        ):
            raise ManifestError("DatasetManifest.label_mapping must map strings to integer/string labels.")
        for field_name in ("preprocessing", "subset_selection", "dataset_metadata"):
            if not isinstance(getattr(self, field_name), dict):
                raise ManifestError(f"DatasetManifest.{field_name} must be a dictionary.")
        if not isinstance(self.samples, list) or any(
            not isinstance(sample, SampleManifest) for sample in self.samples
        ):
            raise ManifestError("DatasetManifest.samples must be a list of SampleManifest records.")
        ids = [sample.sample_id for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ManifestError("DatasetManifest.samples contains duplicate sample_id values.")
        if any(sample.modality != self.modality for sample in self.samples):
            raise ManifestError("Every sample modality must match DatasetManifest.modality.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "modality": self.modality,
            "dataset_revision": self.dataset_revision,
            "source_url": self.source_url,
            "split_protocol": self.split_protocol,
            "seed": self.seed,
            "license_status": self.license_status,
            "label_mapping": dict(self.label_mapping),
            "preprocessing": dict(self.preprocessing),
            "subset_selection": dict(self.subset_selection),
            "dataset_metadata": dict(self.dataset_metadata),
            "samples": [sample.to_dict() for sample in self.samples],
        }

    def to_json(self, indent: int = 2) -> str:
        try:
            return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ManifestError(f"Manifest contains non-JSON data: {exc}") from exc

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(self.to_json(), encoding="utf-8")
        except (OSError, TypeError, ValueError) as exc:
            raise ManifestError(f"Cannot write manifest '{out_path}': {exc}") from exc
        return out_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetManifest":
        if not isinstance(data, dict):
            raise ManifestError("DatasetManifest payload must be a dictionary.")
        try:
            raw_samples = data.get("samples", [])
            if not isinstance(raw_samples, list):
                raise ManifestError("DatasetManifest.samples must be a list.")
            return cls(
                dataset_name=data["dataset_name"],
                modality=data["modality"],
                dataset_revision=data["dataset_revision"],
                source_url=data["source_url"],
                split_protocol=data["split_protocol"],
                seed=data["seed"],
                license_status=data["license_status"],
                label_mapping=data.get("label_mapping", {}),
                preprocessing=data.get("preprocessing", {}),
                subset_selection=data.get("subset_selection", {}),
                dataset_metadata=data.get("dataset_metadata", {}),
                samples=[SampleManifest.from_dict(item) for item in raw_samples],
            )
        except KeyError as exc:
            raise ManifestError(f"Missing required manifest field: {exc}") from exc

    @classmethod
    def from_json(cls, json_str: str) -> "DatasetManifest":
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ManifestError(f"Malformed manifest JSON: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def load_json(cls, path: str | Path) -> "DatasetManifest":
        in_path = Path(path)
        if not in_path.is_file():
            raise ManifestError(f"Manifest file not found: '{in_path}'.")
        try:
            contents = in_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ManifestError(f"Cannot read manifest '{in_path}': {exc}") from exc
        return cls.from_json(contents)
