"""Unified multimodal sample schema for EVOX-AI.

Design Decision:
    EVOX-AI uses a single ``MultimodalSample`` schema with an extensible
    ``metadata`` dictionary rather than four unrelated per-modality schemas.
    This keeps dataset registries, manifest validation, deterministic splitting,
    and evaluation pipelines modality-agnostic while allowing each modality
    (image, audio, text, video) to carry modality-specific attributes in
    ``metadata`` without forcing all raw payloads into a single data type.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

VALID_MODALITIES = ("image", "audio", "text", "video")


class SchemaError(ValueError):
    """Raised when a multimodal sample fails schema validation."""


@dataclass
class MultimodalSample:
    """Validated representation of a single multimodal data sample.

    Attributes:
        sample_id: Unique non-empty identifier for the sample.
        modality: One of ``"image"``, ``"audio"``, ``"text"``, or ``"video"``.
        data_ref: File path or reference for file-backed modalities (optional for
            inline text).
        text: Inline text payload (used for ``"text"`` modality when not file-backed).
        label: Optional target label (int or str).
        timestamp: Optional numeric timestamp (e.g., seconds or unix epoch).
        source: Optional source or dataset identifier.
        group_id: Optional group/conversation/video identifier for leakage-safe
            splitting.
        metadata: Extensible dictionary for lightweight modality-specific metadata.
            Large binary arrays must not be stored here.
    """

    sample_id: str
    modality: str
    data_ref: str | None = None
    text: str | None = None
    label: int | str | None = None
    timestamp: float | None = None
    source: str | None = None
    group_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise SchemaError("'sample_id' must be a non-empty string.")
        if self.modality not in VALID_MODALITIES:
            raise SchemaError(
                f"Invalid modality {self.modality!r}. Must be one of {VALID_MODALITIES}."
            )
        if self.modality == "text":
            has_ref = isinstance(self.data_ref, str) and bool(self.data_ref.strip())
            has_text = isinstance(self.text, str) and bool(self.text.strip())
            if not (has_ref or has_text):
                raise SchemaError(
                    "Text samples require either a non-empty 'data_ref' or non-empty 'text'."
                )
        else:
            if not isinstance(self.data_ref, str) or not self.data_ref.strip():
                raise SchemaError(
                    f"Modality {self.modality!r} requires a non-empty 'data_ref' path."
                )
        if self.timestamp is not None and isinstance(self.timestamp, bool):
            raise SchemaError("'timestamp' must be a float or int, not bool.")
        if not isinstance(self.metadata, dict):
            raise SchemaError("'metadata' must be a dictionary.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the sample to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MultimodalSample":
        """Deserialize and validate a sample from a dictionary."""
        if not isinstance(data, dict):
            raise SchemaError("Sample payload must be a dictionary.")
        return cls(
            sample_id=data.get("sample_id", ""),
            modality=data.get("modality", ""),
            data_ref=data.get("data_ref"),
            text=data.get("text"),
            label=data.get("label"),
            timestamp=data.get("timestamp"),
            source=data.get("source"),
            group_id=data.get("group_id"),
            metadata=data.get("metadata") if data.get("metadata") is not None else {},
        )
