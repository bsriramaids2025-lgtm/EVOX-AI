from pathlib import Path

import pytest

from evox.data.schemas import MultimodalSample
from evox.data.splits import SplitError, split_samples
from evox.data.validation import DataValidationError, validate_manifest


def _make_samples(n: int = 12) -> list[MultimodalSample]:
    return [
        MultimodalSample(
            sample_id=f"s_{i}",
            modality="text",
            text=f"sample text {i}",
            group_id=f"grp_{i // 2}",
        )
        for i in range(n)
    ]


def test_deterministic_splits_and_no_group_leakage() -> None:
    samples = _make_samples(12)
    split_a = split_samples(samples, seed=42, group_aware=True)
    split_b = split_samples(samples, seed=42, group_aware=True)
    split_c = split_samples(samples, seed=99, group_aware=True)

    assert [s.sample_id for s in split_a.train] == [s.sample_id for s in split_b.train]
    assert [s.sample_id for s in split_a.val] == [s.sample_id for s in split_b.val]
    assert [s.sample_id for s in split_a.test] == [s.sample_id for s in split_b.test]
    assert [s.sample_id for s in split_a.train] != [s.sample_id for s in split_c.train]

    train_groups = {s.group_id for s in split_a.train}
    val_groups = {s.group_id for s in split_a.val}
    test_groups = {s.group_id for s in split_a.test}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_invalid_split_ratios() -> None:
    samples = _make_samples(6)
    with pytest.raises(SplitError, match="sum to 1.0"):
        split_samples(samples, train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)
    with pytest.raises(SplitError, match="empty"):
        split_samples([])


def test_manifest_validation_duplicates_and_missing_files(tmp_path: Path) -> None:
    img_file = tmp_path / "img.png"
    img_file.write_bytes(b"fake")

    valid_records = [
        {"sample_id": "1", "modality": "image", "data_ref": "img.png"},
        {"sample_id": "2", "modality": "text", "text": "hello"},
    ]
    validated = validate_manifest(valid_records, root_dir=tmp_path, check_files_exist=True)
    assert len(validated) == 2

    dup_records = [
        {"sample_id": "1", "modality": "text", "text": "a"},
        {"sample_id": "1", "modality": "text", "text": "b"},
    ]
    with pytest.raises(DataValidationError, match="Duplicate sample_id"):
        validate_manifest(dup_records)

    missing_records = [{"sample_id": "3", "modality": "image", "data_ref": "missing.png"}]
    with pytest.raises(DataValidationError, match="Missing file"):
        validate_manifest(missing_records, root_dir=tmp_path, check_files_exist=True)
