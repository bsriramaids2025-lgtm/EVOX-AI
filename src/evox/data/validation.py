"""Reusable manifest and sample validation utilities for EVOX-AI."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evox.data.schemas import MultimodalSample, SchemaError


class DataValidationError(ValueError):
    """Raised when manifest records or sample collections fail validation."""


def validate_manifest(
    records: Sequence[dict[str, Any]],
    *,
    root_dir: str | Path | None = None,
    check_files_exist: bool = False,
) -> list[MultimodalSample]:
    """Validate a sequence of raw manifest dictionaries into ``MultimodalSample`` objects.

    Checks:
        - Required fields and valid modality via ``MultimodalSample.from_dict``.
        - Duplicate ``sample_id`` values.
        - Non-empty text for inline text samples.
        - Optional file existence when ``check_files_exist=True``.

    Args:
        records: Sequence of raw manifest dictionaries.
        root_dir: Optional base directory prepended to relative ``data_ref`` paths.
        check_files_exist: If ``True``, verify that ``data_ref`` files exist on disk.

    Returns:
        List of validated ``MultimodalSample`` instances.

    Raises:
        DataValidationError: If any record is invalid, duplicated, or missing a file.
    """
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise DataValidationError("Manifest 'records' must be a sequence of dictionaries.")

    seen_ids: set[str] = set()
    validated: list[MultimodalSample] = []
    base = Path(root_dir) if root_dir is not None else None

    for idx, record in enumerate(records):
        try:
            sample = MultimodalSample.from_dict(record)
        except SchemaError as exc:
            raise DataValidationError(f"Record at index {idx} failed schema validation: {exc}") from exc

        if sample.sample_id in seen_ids:
            raise DataValidationError(
                f"Duplicate sample_id '{sample.sample_id}' found at index {idx}."
            )
        seen_ids.add(sample.sample_id)

        if check_files_exist and sample.data_ref is not None:
            ref_path = Path(sample.data_ref)
            resolved = base / ref_path if base is not None and not ref_path.is_absolute() else ref_path
            if not resolved.is_file():
                raise DataValidationError(
                    f"Missing file for sample '{sample.sample_id}' at '{resolved}'."
                )

        validated.append(sample)

    return validated
