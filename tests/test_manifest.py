from pathlib import Path

import pytest

from evox.data.manifest import (
    DatasetManifest,
    ManifestError,
    SampleManifest,
    compute_file_sha256,
)


def test_manifest_json_roundtrip_and_checksum(tmp_path: Path) -> None:
    dummy_file = tmp_path / "sample.txt"
    dummy_file.write_text("hello evox", encoding="utf-8")
    checksum = compute_file_sha256(dummy_file)

    manifest = DatasetManifest(
        dataset_name="ag_news",
        modality="text",
        dataset_revision="v1.0",
        source_url="https://example.test/ag_news",
        split_protocol="official_train_test",
        seed=42,
        license_status="unknown",
        label_mapping={"World": 0, "Sports": 1},
        preprocessing={"lowercase": False},
        subset_selection={"subset_limit": 100},
        dataset_metadata={"license": "Unknown / verify authoritative terms"},
        samples=[
            SampleManifest(
                sample_id="ag_news:0",
                modality="text",
                split="train",
                label=0,
                checksum=checksum,
            )
        ],
    )

    out_path = tmp_path / "manifest.json"
    manifest.save_json(out_path)
    loaded = DatasetManifest.load_json(out_path)

    assert loaded.dataset_name == "ag_news"
    assert loaded.seed == 42
    assert loaded.split_protocol == "official_train_test"
    assert loaded.samples[0].checksum == checksum
    assert loaded.samples[0].source_file is None


def test_manifest_rejects_malformed_records_and_duplicate_ids() -> None:
    with pytest.raises(ManifestError, match="Invalid sample split"):
        SampleManifest(sample_id="x", modality="image", split="validation2")

    with pytest.raises(ManifestError, match="duplicate sample_id"):
        DatasetManifest(
            dataset_name="images",
            modality="image",
            dataset_revision="unversioned",
            source_url="https://example.test/images",
            split_protocol="train_test",
            seed=1,
            license_status="unverified",
            samples=[
                SampleManifest(sample_id="x", modality="image", split="train"),
                SampleManifest(sample_id="x", modality="image", split="test"),
            ],
        )

    with pytest.raises(ManifestError, match="Missing required manifest field"):
        DatasetManifest.from_json('{"dataset_name":"incomplete"}')

    with pytest.raises(ManifestError, match="checksum"):
        SampleManifest(
            sample_id="x",
            modality="text",
            split="train",
            checksum="not-a-sha256",
        )
