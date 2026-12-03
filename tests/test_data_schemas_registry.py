import pytest

from evox.data.registry import DatasetEntry, DatasetRegistry, DatasetRegistryError
from evox.data.schemas import MultimodalSample, SchemaError


def test_schema_serialization_roundtrip() -> None:
    sample = MultimodalSample(
        sample_id="s1",
        modality="image",
        data_ref="data/raw/images/s1.png",
        label=1,
        timestamp=12.5,
        source="synthetic",
        group_id="g1",
        metadata={"width": 64, "height": 64},
    )
    payload = sample.to_dict()
    restored = MultimodalSample.from_dict(payload)
    assert restored == sample


def test_schema_invalid_modality_and_missing_id() -> None:
    with pytest.raises(SchemaError, match="sample_id"):
        MultimodalSample(sample_id="  ", modality="image", data_ref="a.png")
    with pytest.raises(SchemaError, match="Invalid modality"):
        MultimodalSample(sample_id="s1", modality="lidar", data_ref="a.bin")
    with pytest.raises(SchemaError, match="Text samples require"):
        MultimodalSample(sample_id="s2", modality="text", text="   ")


def test_dataset_registry_register_get_duplicate_unknown() -> None:
    registry = DatasetRegistry()
    entry = DatasetEntry(
        name="toy_ds",
        modality="image",
        source="synthetic",
        local_path="data/raw/images",
    )
    registry.register(entry)
    assert "toy_ds" in registry
    assert registry.get("toy_ds") == entry

    with pytest.raises(DatasetRegistryError, match="already registered"):
        registry.register(entry)

    registry.register(entry, replace=True)
    with pytest.raises(DatasetRegistryError, match="Unknown dataset"):
        registry.get("nonexistent")
