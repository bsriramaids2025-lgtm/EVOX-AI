import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import wavfile

from evox.data.adapters import (
    AGNewsAdapter,
    CIFAR10Adapter,
    DatasetAdapterError,
    SpeechCommandsAdapter,
    UCF101Adapter,
    load_benchmark_samples,
    register_default_datasets,
)
from evox.data.loaders.audio import load_audio
from evox.data.loaders.image import load_image_sample
from evox.data.manifest import DatasetManifest
from evox.data.registry import DatasetEntry, DatasetRegistry
from evox.data.splits import SplitError, split_samples
from evox.utils.config import ConfigError


def _create_full_cifar10_fixture(root: Path, n_per_batch: int = 4) -> None:
    for i in range(1, 6):
        rows = np.zeros((n_per_batch, 3072), dtype=np.uint8)
        rows[:, :1024] = i
        rows[:, 1024:2048] = i + 1
        rows[:, 2048:] = i + 2
        batch = {
            b"data": rows,
            b"labels": [j % 10 for j in range(n_per_batch)],
        }
        (root / f"data_batch_{i}").write_bytes(pickle.dumps(batch))
    test_rows = np.zeros((n_per_batch, 3072), dtype=np.uint8)
    test_rows[:, :1024] = 11
    test_rows[:, 1024:2048] = 22
    test_rows[:, 2048:] = 33
    test_batch = {
        b"data": test_rows,
        b"labels": [j % 10 for j in range(n_per_batch)],
    }
    (root / "test_batch").write_bytes(pickle.dumps(test_batch))


def _write_test_wav(path: Path) -> None:
    wavfile.write(path, 16_000, np.zeros(320, dtype=np.int16))


def test_register_default_datasets_idempotent_and_preserves_custom() -> None:
    registry = DatasetRegistry()
    custom = DatasetEntry(
        name="cifar10",
        modality="image",
        source="custom_source",
        local_path="custom/path",
    )
    registry.register(custom)

    register_default_datasets(registry, data_root="data/raw")
    register_default_datasets(registry, data_root="data/raw")

    assert set(registry.list_datasets()) == {"ag_news", "cifar10", "speech_commands", "ucf101"}
    assert registry.get("cifar10").source == "custom_source"


def test_cifar10_adapter_full_archive_tensors_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CIFAR10Adapter, "BATCH_SIZE", 4)
    _create_full_cifar10_fixture(tmp_path, n_per_batch=4)
    adapter = CIFAR10Adapter(tmp_path)

    train_samples = adapter.load_samples(split="train")
    test_samples = adapter.load_samples(split="test")
    assert len(train_samples) == 20
    assert len(test_samples) == 4
    assert all(s.metadata["official_split"] == "train" for s in train_samples)
    assert all(s.metadata["official_split"] == "test" for s in test_samples)

    tensor_pairs = adapter.load_tensors(split="test", limit=2, seed=42)
    assert len(tensor_pairs) == 2
    assert tensor_pairs[0][1].shape == (3, 32, 32)
    assert tensor_pairs[0][1].dtype == torch.uint8
    assert tensor_pairs[0][1][:, 0, 0].tolist() == [11, 22, 33]
    assert load_image_sample(tensor_pairs[0][0], root_dir=tmp_path).equal(tensor_pairs[0][1])

    balanced_a = adapter.load_samples(split="test", limit=3, seed=42)
    balanced_b = adapter.load_samples(split="test", limit=3, seed=42)
    assert [s.sample_id for s in balanced_a] == [s.sample_id for s in balanced_b]
    assert len({s.label for s in balanced_a}) == 3

    # Missing training batch
    (tmp_path / "data_batch_3").unlink()
    with pytest.raises(DatasetAdapterError, match="missing training batch"):
        adapter.load_samples(split="train")

    # Missing test batch
    (tmp_path / "test_batch").unlink()
    with pytest.raises(DatasetAdapterError, match="missing test batch"):
        adapter.load_samples(split="test")


def test_cifar10_adapter_invalid_shape_and_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CIFAR10Adapter, "BATCH_SIZE", 2)
    _create_full_cifar10_fixture(tmp_path, n_per_batch=2)
    bad_shape = {b"data": np.zeros((2, 100), dtype=np.uint8), b"labels": [0, 1]}
    (tmp_path / "test_batch").write_bytes(pickle.dumps(bad_shape))

    adapter = CIFAR10Adapter(tmp_path)
    with pytest.raises(DatasetAdapterError, match="Invalid CIFAR-10 data/label structure"):
        adapter.load_samples(split="test")

    bad_label = {b"data": np.zeros((2, 3072), dtype=np.uint8), b"labels": [0, 99]}
    (tmp_path / "test_batch").write_bytes(pickle.dumps(bad_label))
    with pytest.raises(DatasetAdapterError, match="Invalid CIFAR-10 label"):
        adapter.load_samples(split="test")

    empty_batch = {b"data": np.zeros((0, 3072), dtype=np.uint8), b"labels": []}
    (tmp_path / "test_batch").write_bytes(pickle.dumps(empty_batch))
    with pytest.raises(DatasetAdapterError, match="Invalid CIFAR-10 data/label structure"):
        adapter.load_samples(split="test")


def test_cifar10_adapter_rejects_incomplete_batch_rows(tmp_path: Path) -> None:
    partial = {b"data": np.zeros((9_999, 3072), dtype=np.uint8), b"labels": [0] * 9_999}
    (tmp_path / "test_batch").write_bytes(pickle.dumps(partial))
    with pytest.raises(DatasetAdapterError, match="must contain 10000"):
        CIFAR10Adapter(tmp_path).load_samples(split="test")


def test_ag_news_adapter_real_parquet_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df_train = pd.DataFrame({"text": ["World news", "Sports update"], "label": [0, 1]})
    df_test = pd.DataFrame({"text": ["Tech release"], "label": [3]})
    # Hugging Face's repository layout stores split shards below data/.
    hub_data_dir = tmp_path / "data"
    hub_data_dir.mkdir()
    df_train.to_parquet(hub_data_dir / "train-00000-of-00001.parquet", index=False)
    test_data_dir = tmp_path / "test"
    test_data_dir.mkdir()
    test_file = test_data_dir / "00000.parquet"
    df_test.to_parquet(test_file, index=False)

    adapter = AGNewsAdapter(tmp_path)
    train_samples = adapter.load_samples(split="train")
    test_samples = adapter.load_samples(split="test")
    assert len(train_samples) == 2
    assert train_samples[0].text == "World news"
    assert train_samples[0].metadata["official_split"] == "train"
    assert len(test_samples) == 1
    assert test_samples[0].metadata["official_split"] == "test"
    assert len(adapter.load_samples()) == 3
    config = tmp_path / "ag_news.yaml"
    config.write_text(
        "splits:\n  train_ratio: 0.7\n  val_ratio: 0.15\n  test_ratio: 0.15\n"
        "  seed: 21\n  group_aware: true\n"
        f"benchmarks:\n  ag_news:\n    root_dir: '{tmp_path.as_posix()}'\n"
        "    subset_limit: 2\n",
        encoding="utf-8",
    )
    configured = load_benchmark_samples("ag_news", config_path=config)
    assert configured.seed == 21
    assert len(configured.splits["train"]) + len(configured.splits["val"]) == 2
    assert len(configured.splits["test"]) == 1
    assert configured.label_mapping["3"] == "Sci/Tech"
    assert configured.load_inputs("train")[0][1]

    # An empty Parquet table is not a usable split.
    pd.DataFrame({"text": [], "label": []}).to_parquet(test_file, index=False)
    with pytest.raises(DatasetAdapterError, match="is empty"):
        adapter.load_samples(split="test")
    df_test.to_parquet(test_file, index=False)

    # Invalid label
    pd.DataFrame({"text": ["Bad label"], "label": [9]}).to_parquet(test_file, index=False)
    with pytest.raises(DatasetAdapterError, match="Invalid AG News label"):
        adapter.load_samples(split="test")

    # Empty text
    pd.DataFrame({"text": ["   "], "label": [0]}).to_parquet(test_file, index=False)
    with pytest.raises(DatasetAdapterError, match="Empty or non-string text"):
        adapter.load_samples(split="test")

    df_test.to_parquet(test_file, index=False)
    test_file.unlink()
    with pytest.raises(DatasetAdapterError, match="missing official.*test"):
        adapter.load_samples()

    # Missing Parquet engine handling
    def raise_import_err(*_args, **_kwargs):
        raise ImportError("No module named 'pyarrow'")

    monkeypatch.setattr(pd, "read_parquet", raise_import_err)
    with pytest.raises(DatasetAdapterError, match="pyarrow"):
        adapter.load_samples(split="train")


def test_speech_commands_adapter_strict_splits_and_leakage(tmp_path: Path) -> None:
    (tmp_path / "yes").mkdir()
    (tmp_path / "no").mkdir()
    (tmp_path / "_background_noise_").mkdir()

    _write_test_wav(tmp_path / "yes" / "spkA_nohash_0.wav")
    _write_test_wav(tmp_path / "yes" / "spkA_nohash_1.wav")
    _write_test_wav(tmp_path / "no" / "spkB_nohash_0.wav")
    _write_test_wav(tmp_path / "no" / "spkC_nohash_0.wav")
    _write_test_wav(tmp_path / "_background_noise_" / "white_noise.wav")

    adapter = SpeechCommandsAdapter(tmp_path)
    with pytest.raises(DatasetAdapterError, match="validation_list.txt"):
        adapter.load_samples()

    (tmp_path / "validation_list.txt").write_text("no/spkB_nohash_0.wav\n", encoding="utf-8")
    with pytest.raises(DatasetAdapterError, match="requires both"):
        adapter.load_samples()
    (tmp_path / "testing_list.txt").write_text("no/spkC_nohash_0.wav\n", encoding="utf-8")

    all_samples = adapter.load_samples()
    assert len(all_samples) == 4
    assert all(not s.metadata["is_background_noise"] for s in all_samples)

    val_samples = adapter.load_samples(split="val")
    assert len(val_samples) == 1
    assert val_samples[0].group_id == "spkB"
    waveform, sample_rate = load_audio(tmp_path / val_samples[0].data_ref)
    assert sample_rate == 16_000
    assert waveform.shape == (1, 320)

    (tmp_path / "testing_list.txt").write_text("../outside.wav\n", encoding="utf-8")
    with pytest.raises(DatasetAdapterError, match="Malformed Speech Commands path"):
        adapter.load_samples()
    (tmp_path / "testing_list.txt").write_text("no/spkC_nohash_0.wav\n", encoding="utf-8")

    splits = split_samples(
        all_samples,
        train_ratio=1 / 3,
        val_ratio=1 / 3,
        test_ratio=1 / 3,
        seed=42,
        group_aware=True,
    )
    train_spk = {s.group_id for s in splits.train}
    val_spk = {s.group_id for s in splits.val}
    test_spk = {s.group_id for s in splits.test}
    assert train_spk.isdisjoint(val_spk)
    assert train_spk.isdisjoint(test_spk)
    assert val_spk.isdisjoint(test_spk)

    _write_test_wav(tmp_path / "no" / "spkB_nohash_1.wav")
    (tmp_path / "testing_list.txt").write_text("no/spkB_nohash_1.wav\n", encoding="utf-8")
    with pytest.raises(DatasetAdapterError, match="group 'spkB'"):
        adapter.load_samples()


def test_ucf101_adapter_strict_validation_and_protocols(tmp_path: Path) -> None:
    cls_dir = tmp_path / "ApplyEyeMakeup"
    cls_dir.mkdir()
    (cls_dir / "v_ApplyEyeMakeup_g01_c01.avi").write_bytes(b"avi")
    (cls_dir / "v_ApplyEyeMakeup_g02_c01.avi").write_bytes(b"avi")

    (tmp_path / "trainlist01.txt").write_text(
        "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi 1\n", encoding="utf-8"
    )
    (tmp_path / "testlist01.txt").write_text(
        "ApplyEyeMakeup/v_ApplyEyeMakeup_g02_c01.avi\n", encoding="utf-8"
    )
    for protocol in (2, 3):
        (tmp_path / f"trainlist0{protocol}.txt").write_text(
            "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi 1\n", encoding="utf-8"
        )
        (tmp_path / f"testlist0{protocol}.txt").write_text(
            "ApplyEyeMakeup/v_ApplyEyeMakeup_g02_c01.avi\n", encoding="utf-8"
        )

    adapter = UCF101Adapter(tmp_path)
    train_samples = adapter.load_samples(split="train", split_protocol=1)
    test_samples = adapter.load_samples(split="test", split_protocol=1)
    assert train_samples[0].group_id == "ApplyEyeMakeup_g01"
    assert test_samples[0].group_id == "ApplyEyeMakeup_g02"
    for protocol in (2, 3):
        assert adapter.load_samples(split="train", split_protocol=protocol)
        assert adapter.load_samples(split="test", split_protocol=protocol)

    (tmp_path / "testlist02.txt").write_text(
        "ApplyEyeMakeup/v_ApplyEyeMakeup_g02_c01.mp4\n", encoding="utf-8"
    )
    with pytest.raises(DatasetAdapterError, match="malformed UCF101 path"):
        adapter.load_samples(split="test", split_protocol=2)

    with pytest.raises(DatasetAdapterError, match="split_protocol"):
        adapter.load_samples(split="train", split_protocol=4)
    with pytest.raises(DatasetAdapterError, match="split_protocol"):
        adapter.load_samples(split="train", split_protocol=True)

    # Path traversal
    (tmp_path / "trainlist02.txt").write_text("../evil.avi 1\n", encoding="utf-8")
    with pytest.raises(DatasetAdapterError, match="Path traversal"):
        adapter.load_samples(split="train", split_protocol=2)

    # Invalid class index
    (tmp_path / "trainlist02.txt").write_text(
        "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi 999\n", encoding="utf-8"
    )
    with pytest.raises(DatasetAdapterError, match="Invalid UCF101 class index"):
        adapter.load_samples(split="train", split_protocol=2)

    (tmp_path / "trainlist02.txt").write_text(
        "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi 2\n", encoding="utf-8"
    )
    with pytest.raises(DatasetAdapterError, match="does not match class"):
        adapter.load_samples(split="train", split_protocol=2)

    # Invalid group filename
    (cls_dir / "bad_name.avi").write_bytes(b"avi")
    (tmp_path / "trainlist02.txt").write_text("ApplyEyeMakeup/bad_name.avi 1\n", encoding="utf-8")
    with pytest.raises(DatasetAdapterError, match="does not match"):
        adapter.load_samples(split="train", split_protocol=2)

    # Directory class and filename action must agree.
    mismatch = cls_dir / "v_Biking_g03_c01.avi"
    mismatch.write_bytes(b"avi")
    (tmp_path / "trainlist02.txt").write_text(
        "ApplyEyeMakeup/v_Biking_g03_c01.avi 1\n", encoding="utf-8"
    )
    with pytest.raises(DatasetAdapterError, match="class/path mismatch"):
        adapter.load_samples(split="train", split_protocol=2)


def test_ucf101_accepts_official_filename_casing_difference(tmp_path: Path) -> None:
    class_dir = tmp_path / "HandstandPushups"
    class_dir.mkdir()
    filename = "v_HandStandPushups_g08_c01.avi"
    (class_dir / filename).write_bytes(b"avi")
    (tmp_path / "trainlist01.txt").write_text(
        f"HandstandPushups/{filename} 1\n", encoding="utf-8"
    )

    samples = UCF101Adapter(tmp_path).load_samples(split="train", split_protocol=1)

    assert samples[0].label == "HandstandPushups"
    assert samples[0].group_id == "HandstandPushups_g08"


def test_load_benchmark_samples_config_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CIFAR10Adapter, "BATCH_SIZE", 4)
    ds_dir = tmp_path / "cifar10"
    ds_dir.mkdir()
    _create_full_cifar10_fixture(ds_dir, n_per_batch=4)

    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(
        f"splits:\n  train_ratio: 0.7\n  val_ratio: 0.15\n  test_ratio: 0.15\n  seed: 42\n  group_aware: true\n"
        f"benchmarks:\n  cifar10:\n    root_dir: '{ds_dir.as_posix()}'\n    subset_limit: 3\n",
        encoding="utf-8",
    )
    res = load_benchmark_samples("cifar10", config_path=cfg_path)
    assert res.split_protocol == "official_train_test+seeded_validation_from_train"
    assert len(res.splits["train"]) + len(res.splits["val"]) == 3
    assert len(res.splits["test"]) == 3
    assert all(s.metadata["official_split"] == "train" for s in res.splits["train"] + res.splits["val"])
    assert all(s.metadata["official_split"] == "test" for s in res.splits["test"])
    decoded_test = res.load_inputs("test")
    assert len(decoded_test) == 3
    assert decoded_test[0][1].shape == (3, 32, 32)
    assert decoded_test[0][1].dtype == torch.uint8
    full_test = load_benchmark_samples(
        "cifar10",
        config_path=cfg_path,
        overrides={"subset_limit": 2, "test_subset_limit": None, "seed": 19},
    )
    assert len(full_test.splits["train"]) + len(full_test.splits["val"]) == 2
    assert len(full_test.splits["test"]) == 4
    assert full_test.test_subset_limit is None
    full_manifest = full_test.to_manifest()
    assert full_manifest.subset_selection["test_limit_per_official_split"] is None
    manifest_path = tmp_path / "manifests" / "cifar10.json"
    res.save_manifest(manifest_path, include_checksums=True)
    manifest = DatasetManifest.load_json(manifest_path)
    assert manifest.dataset_revision == "official-python-archive-md5-c58f30108f718f92721af3b95e74349a"
    assert manifest.source_url == "https://www.cs.toronto.edu/~kriz/cifar.html"
    assert manifest.license_status.startswith("unverified")
    assert {sample.split for sample in manifest.samples} == {"train", "val", "test"}
    assert all(sample.checksum for sample in manifest.samples)

    cfg_bad_limit = tmp_path / "bad_limit.yaml"
    cfg_bad_limit.write_text(
        f"splits:\n  train_ratio: 0.7\n  val_ratio: 0.15\n  test_ratio: 0.15\n  seed: 42\n"
        f"benchmarks:\n  cifar10:\n    root_dir: '{ds_dir.as_posix()}'\n    subset_limit: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetAdapterError, match="positive integer"):
        load_benchmark_samples("cifar10", config_path=cfg_bad_limit)

    cfg_bad_ratio = tmp_path / "bad_ratio.yaml"
    cfg_bad_ratio.write_text(
        f"splits:\n  train_ratio: 0.5\n  val_ratio: 0.2\n  test_ratio: 0.1\n  seed: 42\n"
        f"benchmarks:\n  cifar10:\n    root_dir: '{ds_dir.as_posix()}'\n",
        encoding="utf-8",
    )
    with pytest.raises(SplitError, match="sum to 1.0"):
        load_benchmark_samples("cifar10", config_path=cfg_bad_ratio)


def test_configured_audio_preprocessing_is_applied_and_validated(tmp_path: Path) -> None:
    root = tmp_path / "speech"
    (root / "yes").mkdir(parents=True)
    (root / "no").mkdir()
    _write_test_wav(root / "yes" / "trainSpeaker_nohash_0.wav")
    _write_test_wav(root / "yes" / "valSpeaker_nohash_0.wav")
    _write_test_wav(root / "no" / "testSpeaker_nohash_0.wav")
    (root / "validation_list.txt").write_text(
        "yes/valSpeaker_nohash_0.wav\n", encoding="utf-8"
    )
    (root / "testing_list.txt").write_text(
        "no/testSpeaker_nohash_0.wav\n", encoding="utf-8"
    )
    config = tmp_path / "speech.yaml"
    config.write_text(
        "splits:\n  train_ratio: 0.7\n  val_ratio: 0.15\n  test_ratio: 0.15\n"
        "  seed: 42\n  group_aware: true\n"
        f"benchmarks:\n  speech_commands:\n    root_dir: '{root.as_posix()}'\n"
        "loaders:\n  audio:\n    target_sample_rate: 8000\n",
        encoding="utf-8",
    )

    result = load_benchmark_samples("speech_commands", config_path=config)
    decoded = result.load_inputs("train")
    assert len(decoded) == 1
    assert decoded[0][1][0].shape == (1, 160)
    assert decoded[0][1][1] == 8000

    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "target_sample_rate: 8000", "target_sample_rate: 0"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="positive integer or null"):
        load_benchmark_samples("speech_commands", config_path=config)


def test_configured_ucf_splits_are_group_disjoint_and_use_split_files(tmp_path: Path) -> None:
    root = tmp_path / "ucf"
    class_dir = root / "ApplyEyeMakeup"
    class_dir.mkdir(parents=True)
    split_dir = root / "lists"
    split_dir.mkdir()
    train_lines = []
    for group in range(1, 6):
        for clip in range(1, 3):
            name = f"v_ApplyEyeMakeup_g{group:02d}_c{clip:02d}.avi"
            (class_dir / name).write_bytes(b"avi")
            if group <= 4:
                train_lines.append(f"ApplyEyeMakeup/{name} 1")
    test_names = [f"v_ApplyEyeMakeup_g05_c{clip:02d}.avi" for clip in range(1, 3)]
    (split_dir / "trainlist01.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (split_dir / "testlist01.txt").write_text(
        "\n".join(f"ApplyEyeMakeup/{name}" for name in test_names) + "\n",
        encoding="utf-8",
    )
    config = tmp_path / "ucf.yaml"
    config.write_text(
        "splits:\n  train_ratio: 0.7\n  val_ratio: 0.15\n  test_ratio: 0.15\n"
        "  seed: 42\n  group_aware: true\n"
        f"benchmarks:\n  ucf101:\n    root_dir: '{root.as_posix()}'\n"
        "    split_protocol: 1\n    split_files:\n"
        "      train: lists/trainlist01.txt\n      test: lists/testlist01.txt\n",
        encoding="utf-8",
    )
    result = load_benchmark_samples("ucf101", config_path=config)
    assert result.split_protocol == "official_split_1+seeded_validation_from_train"
    train_groups = {sample.group_id for sample in result.splits["train"]}
    val_groups = {sample.group_id for sample in result.splits["val"]}
    test_groups = {sample.group_id for sample in result.splits["test"]}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert test_groups == {"ApplyEyeMakeup_g05"}

    config.write_text(
        config.read_text(encoding="utf-8").replace("group_aware: true", "group_aware: false"),
        encoding="utf-8",
    )
    with pytest.raises(DatasetAdapterError, match="requires group_aware=true"):
        load_benchmark_samples("ucf101", config_path=config)
