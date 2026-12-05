"""Dataset adapters and default benchmark registry definitions for EVOX-AI.

Adapters convert local dataset directories or archives into validated
``MultimodalSample`` lists without automatically downloading datasets.
"""

import codecs
import pickle
import random
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import torch

from evox.data.manifest import DatasetManifest, SampleManifest, compute_file_sha256
from evox.data.registry import DatasetEntry, DatasetRegistry
from evox.data.schemas import MultimodalSample
from evox.data.splits import _validate_ratios, split_samples
from evox.utils.config import ConfigError


class DatasetAdapterError(RuntimeError):
    """Raised when a dataset adapter cannot locate, parse, or validate local files."""


@dataclass(frozen=True)
class BenchmarkLoadResult:
    """Structured result from configuration-driven benchmark loading."""

    dataset_name: str
    splits: dict[str, list[MultimodalSample]]
    split_protocol: str
    seed: int
    subset_limit: int | None
    group_aware: bool
    modality: str
    root_dir: Path
    dataset_source: str
    dataset_revision: str
    license_status: str
    label_mapping: dict[str, int | str]
    preprocessing: dict[str, Any]
    test_subset_limit: int | None = None
    split_ratios: dict[str, float] = field(default_factory=dict)

    def to_manifest(self, *, include_checksums: bool = False) -> DatasetManifest:
        """Build a serializable manifest for the loaded samples.

        Checksums are opt-in because hashing all files in a large audio/video
        benchmark can be I/O intensive. When enabled, repeated source files
        (for example CIFAR batch files) are hashed only once.
        """
        checksum_cache: dict[str, str] = {}
        records: list[SampleManifest] = []
        for split_name, samples in self.splits.items():
            for sample in samples:
                source_file = sample.metadata.get("source_file") or sample.data_ref
                checksum = None
                if include_checksums and source_file:
                    source_path = Path(source_file)
                    resolved = source_path if source_path.is_absolute() else self.root_dir / source_path
                    key = str(resolved.resolve())
                    if key not in checksum_cache:
                        checksum_cache[key] = compute_file_sha256(resolved)
                    checksum = checksum_cache[key]
                records.append(
                    SampleManifest(
                        sample_id=sample.sample_id,
                        modality=sample.modality,
                        split=split_name,
                        label=sample.label,
                        data_ref=sample.data_ref,
                        source_file=str(source_file) if source_file else None,
                        group_id=sample.group_id,
                        checksum=checksum,
                        metadata=dict(sample.metadata),
                    )
                )

        return DatasetManifest(
            dataset_name=self.dataset_name,
            modality=self.modality,
            dataset_revision=self.dataset_revision,
            source_url=self.dataset_source,
            split_protocol=self.split_protocol,
            seed=self.seed,
            license_status=self.license_status,
            label_mapping=dict(self.label_mapping),
            preprocessing=dict(self.preprocessing),
            subset_selection={
                "limit_per_official_split": self.subset_limit,
                "test_limit_per_official_split": self.test_subset_limit,
                "strategy": "seeded_class_balanced_round_robin_v1",
                "seed": self.seed,
            },
            dataset_metadata={
                "license_status": self.license_status,
                "group_aware_custom_split": self.group_aware,
                "split_ratios": dict(self.split_ratios),
                "checksum_policy": "sha256" if include_checksums else "not_computed",
            },
            samples=records,
        )

    def save_manifest(
        self, path: str | Path, *, include_checksums: bool = False
    ) -> Path:
        """Write this load result's manifest as JSON."""
        return self.to_manifest(include_checksums=include_checksums).save_json(path)

    def load_inputs(self, split: str) -> list[tuple[MultimodalSample, Any]]:
        """Decode one configured split into inputs accepted by modality loaders.

        Decoding is on demand so video support remains optional and callers can
        inspect or split lightweight sample records without loading media.
        """
        if split not in self.splits:
            raise DatasetAdapterError(
                f"Unknown split {split!r} for '{self.dataset_name}'. "
                f"Available splits: {sorted(self.splits)}."
            )

        from evox.data.loaders.audio import load_audio
        from evox.data.loaders.image import load_image_sample
        from evox.data.loaders.text import load_text
        from evox.data.loaders.video import load_video_frames

        samples = self.splits[split]
        inputs: list[tuple[MultimodalSample, Any]] = []
        image_cache: dict[str, np.ndarray] = {}
        for sample in samples:
            if sample.modality == "image":
                value = load_image_sample(
                    sample, root_dir=self.root_dir, batch_cache=image_cache
                )
            elif sample.modality == "audio":
                if not sample.data_ref:
                    raise DatasetAdapterError(
                        f"Audio sample '{sample.sample_id}' has no data_ref."
                    )
                value = load_audio(
                    self.root_dir / sample.data_ref,
                    target_sample_rate=self.preprocessing.get("target_sample_rate"),
                )
            elif sample.modality == "text":
                text_path = self.root_dir / sample.data_ref if sample.data_ref else None
                value = load_text(
                    path=text_path,
                    inline_text=sample.text if text_path is None else None,
                    encoding=self.preprocessing.get("encoding", "utf-8"),
                )
            elif sample.modality == "video":
                if not sample.data_ref:
                    raise DatasetAdapterError(
                        f"Video sample '{sample.sample_id}' has no data_ref."
                    )
                value = load_video_frames(
                    self.root_dir / sample.data_ref,
                    num_frames=self.preprocessing.get("num_frames", 16),
                )
            else:
                raise DatasetAdapterError(
                    f"Unsupported sample modality {sample.modality!r}."
                )
            inputs.append((sample, value))
        return inputs


class BaseDatasetAdapter(ABC):
    """Abstract adapter for converting a local dataset into ``MultimodalSample`` records."""

    dataset_name: str
    modality: str

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)

    def ensure_exists(self) -> None:
        """Verify that the configured local dataset root directory exists."""
        if not self.root_dir.is_dir():
            raise DatasetAdapterError(
                f"Dataset '{self.dataset_name}' root directory not found at '{self.root_dir}'. "
                "Please download and prepare the dataset manually (see docs/DATASET_GUIDE.md)."
            )

    @abstractmethod
    def load_samples(
        self,
        split: str | None = None,
        limit: int | None = None,
        seed: int = 42,
    ) -> list[MultimodalSample]:
        """Load and validate samples from ``self.root_dir``."""


def _validate_limit(limit: int | None) -> None:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise DatasetAdapterError(f"subset_limit must be a positive integer, got {limit!r}.")


def _deterministic_subset(
    samples: list[MultimodalSample],
    limit: int | None,
    seed: int = 42,
) -> list[MultimodalSample]:
    """Select a deterministic subset, preserving class representation where feasible."""
    _validate_limit(limit)
    if limit is None or limit >= len(samples):
        return samples

    rng = random.Random(seed)
    by_label: dict[Any, list[MultimodalSample]] = defaultdict(list)
    for sample in samples:
        by_label[sample.label].append(sample)

    for label in by_label:
        rng.shuffle(by_label[label])

    selected: list[MultimodalSample] = []
    labels = sorted(by_label.keys(), key=lambda x: str(x))
    rng.shuffle(labels)
    idx = 0
    while len(selected) < limit:
        added_in_round = False
        for label in labels:
            bucket = by_label[label]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_in_round = True
                if len(selected) >= limit:
                    break
        if not added_in_round:
            break
        idx += 1
    return selected


def _assert_group_disjoint(splits: dict[str, list[MultimodalSample]], dataset: str) -> None:
    """Fail if one source group is assigned to multiple official splits."""
    owners: dict[str, str] = {}
    for split_name, samples in splits.items():
        for sample in samples:
            if sample.group_id is None:
                continue
            previous = owners.setdefault(sample.group_id, split_name)
            if previous != split_name:
                raise DatasetAdapterError(
                    f"{dataset} group '{sample.group_id}' occurs in both '{previous}' and "
                    f"'{split_name}' splits. Refusing a leaking split assignment."
                )


def _split_development_samples(
    samples: list[MultimodalSample],
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    group_aware: bool,
) -> tuple[list[MultimodalSample], list[MultimodalSample]]:
    """Carve validation only from an official training/development partition."""
    development_total = train_ratio + val_ratio
    if development_total <= 0:
        raise DatasetAdapterError(
            "train_ratio + val_ratio must be positive when creating a validation split."
        )
    if val_ratio <= 0:
        return samples, []
    split = split_samples(
        samples,
        train_ratio=train_ratio / development_total,
        val_ratio=val_ratio / development_total,
        test_ratio=0.0,
        seed=seed,
        group_aware=group_aware,
    )
    return split.train, split.val


class CIFAR10Adapter(BaseDatasetAdapter):
    """Adapter for the official CIFAR-10 Python archive (``data_batch_1..5``, ``test_batch``)."""

    dataset_name = "cifar10"
    modality = "image"
    BATCH_SIZE = 10_000

    @staticmethod
    def decode_image(flat_row: np.ndarray) -> torch.Tensor:
        """Convert a flattened 3072-byte CIFAR-10 row into an RGB ``(3, 32, 32)`` tensor."""
        arr = np.asarray(flat_row)
        if arr.shape != (3072,) or arr.dtype != np.uint8:
            raise DatasetAdapterError(f"Expected flattened shape (3072,), got {arr.shape}.")
        return torch.from_numpy(arr.reshape(3, 32, 32).copy())

    def load_samples(
        self,
        split: str | None = None,
        limit: int | None = None,
        seed: int = 42,
    ) -> list[MultimodalSample]:
        self.ensure_exists()
        _validate_limit(limit)
        if split not in (None, "train", "test"):
            raise DatasetAdapterError(
                f"Invalid split {split!r} for CIFAR-10. Expected 'train', 'test', or None."
            )

        batch_files: list[tuple[Path, str]] = []
        if split in (None, "train"):
            for i in range(1, 6):
                p = self.root_dir / f"data_batch_{i}"
                if not p.is_file():
                    raise DatasetAdapterError(
                        f"Incomplete CIFAR-10 archive: missing training batch '{p}'."
                    )
                batch_files.append((p, "train"))
        if split in (None, "test"):
            p = self.root_dir / "test_batch"
            if not p.is_file():
                raise DatasetAdapterError(
                    f"Incomplete CIFAR-10 archive: missing test batch '{p}'."
                )
            batch_files.append((p, "test"))

        samples: list[MultimodalSample] = []
        for batch_path, official_split in batch_files:
            try:
                with batch_path.open("rb") as f:
                    payload = pickle.load(f, encoding="bytes")
            except Exception as exc:
                raise DatasetAdapterError(
                    f"Malformed CIFAR-10 archive '{batch_path}': {exc}"
                ) from exc

            if not isinstance(payload, dict):
                raise DatasetAdapterError(f"CIFAR-10 batch '{batch_path}' must be a dict.")

            data = payload.get(b"data", payload.get("data"))
            labels = payload.get(b"labels", payload.get("labels"))
            if data is None or labels is None:
                raise DatasetAdapterError(
                    f"CIFAR-10 batch '{batch_path}' missing 'data' or 'labels' keys."
                )

            arr = np.asarray(data)
            if (
                arr.ndim != 2
                or arr.shape[0] != self.BATCH_SIZE
                or arr.shape[1] != 3072
                or arr.dtype != np.uint8
                or not isinstance(labels, (list, tuple, np.ndarray))
                or (isinstance(labels, np.ndarray) and labels.ndim != 1)
                or len(arr) != len(labels)
            ):
                raise DatasetAdapterError(
                    f"Invalid CIFAR-10 data/label structure in '{batch_path}': "
                    f"data shape={arr.shape}, dtype={arr.dtype}, labels={type(labels).__name__}; "
                    f"each official batch must contain {self.BATCH_SIZE} uint8 rows of length 3072."
                )

            for idx, label in enumerate(labels):
                if isinstance(label, bool) or not isinstance(label, (int, np.integer)) or not (0 <= int(label) <= 9):
                    raise DatasetAdapterError(
                        f"Invalid CIFAR-10 label {label!r} at index {idx} in '{batch_path}'. Expected 0..9."
                    )
                samples.append(
                    MultimodalSample(
                        sample_id=f"cifar10:{batch_path.name}:{idx}",
                        modality="image",
                        data_ref=batch_path.relative_to(self.root_dir).as_posix(),
                        label=int(label),
                        source="cifar10",
                        metadata={
                            "official_split": official_split,
                            "batch_file": batch_path.name,
                            "batch_index": idx,
                            "shape": [3, 32, 32],
                            "dataset_format": "cifar10_python_pickle",
                        },
                    )
                )

        return _deterministic_subset(samples, limit=limit, seed=seed)

    def load_tensors(
        self,
        split: str | None = None,
        limit: int | None = None,
        seed: int = 42,
    ) -> list[tuple[MultimodalSample, torch.Tensor]]:
        """Load CIFAR-10 samples paired with decoded RGB ``(3, 32, 32)`` tensors."""
        from evox.data.loaders.image import load_image_sample

        samples = self.load_samples(split=split, limit=limit, seed=seed)
        cache: dict[str, np.ndarray] = {}
        results: list[tuple[MultimodalSample, torch.Tensor]] = []
        for sample in samples:
            results.append(
                (sample, load_image_sample(sample, root_dir=self.root_dir, batch_cache=cache))
            )
        return results


class AGNewsAdapter(BaseDatasetAdapter):
    """Adapter for AG News split-named Parquet shards from the Hugging Face export."""

    dataset_name = "ag_news"
    modality = "text"

    def load_samples(
        self,
        split: str | None = None,
        limit: int | None = None,
        seed: int = 42,
    ) -> list[MultimodalSample]:
        self.ensure_exists()
        _validate_limit(limit)
        if split not in (None, "train", "test"):
            raise DatasetAdapterError(
                f"Invalid split {split!r} for AG News. Expected 'train', 'test', or None."
            )

        try:
            import pandas as pd
        except ImportError as exc:
            raise DatasetAdapterError("pandas is required to load AG News Parquet files.") from exc

        parquet_files: list[tuple[Path, str]] = []
        for pq_path in sorted(self.root_dir.rglob("*.parquet")):
            file_prefix = pq_path.name.lower()
            parent_name = pq_path.parent.name.lower()
            if file_prefix.startswith("train") or parent_name == "train":
                official_split = "train"
            elif file_prefix.startswith("test") or parent_name == "test":
                official_split = "test"
            else:
                continue
            if split is None or split == official_split:
                parquet_files.append((pq_path, official_split))

        found_splits = {official_split for _, official_split in parquet_files}
        if split is None and found_splits != {"train", "test"}:
            missing_splits = sorted({"train", "test"} - found_splits)
            raise DatasetAdapterError(
                f"AG News is missing official Parquet split(s): {', '.join(missing_splits)}."
            )

        if not parquet_files:
            raise DatasetAdapterError(
                f"No AG News train/test Parquet files found in '{self.root_dir}'."
            )

        samples: list[MultimodalSample] = []
        for pq_path, official_split in parquet_files:
            try:
                df = pd.read_parquet(pq_path)
            except ImportError as exc:
                raise DatasetAdapterError(
                    "Parquet support requires 'pyarrow' or 'fastparquet'. "
                    f"Install one (e.g., `pip install pyarrow`) to load '{pq_path}'."
                ) from exc
            except Exception as exc:
                raise DatasetAdapterError(
                    f"Failed to read AG News Parquet '{pq_path}': {exc}"
                ) from exc

            if "text" not in df.columns or "label" not in df.columns:
                raise DatasetAdapterError(
                    f"AG News file '{pq_path}' must contain 'text' and 'label' columns."
                )
            if df.empty:
                raise DatasetAdapterError(f"AG News Parquet file '{pq_path}' is empty.")

            for idx, row in df.iterrows():
                text_val = row["text"]
                label_val = row["label"]
                if not isinstance(text_val, str) or not text_val.strip():
                    raise DatasetAdapterError(
                        f"Empty or non-string text at row {idx} in '{pq_path}'."
                    )
                if isinstance(label_val, bool) or not isinstance(label_val, (int, np.integer)) or int(label_val) not in (0, 1, 2, 3):
                    raise DatasetAdapterError(
                        f"Invalid AG News label {label_val!r} at row {idx} in '{pq_path}'."
                    )

                samples.append(
                    MultimodalSample(
                        sample_id=(
                            f"ag_news:{pq_path.relative_to(self.root_dir).as_posix()}:{idx}"
                        ),
                        modality="text",
                        text=text_val,
                        label=int(label_val),
                        source="ag_news",
                        metadata={
                            "official_split": official_split,
                            "source_file": pq_path.relative_to(self.root_dir).as_posix(),
                            "source_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
                        },
                    )
                )

        return _deterministic_subset(samples, limit=limit, seed=seed)


class SpeechCommandsAdapter(BaseDatasetAdapter):
    """Adapter for Google Speech Commands with strict official split lists and speaker grouping."""

    dataset_name = "speech_commands"
    modality = "audio"

    def load_samples(
        self,
        split: str | None = None,
        limit: int | None = None,
        seed: int = 42,
        include_background_noise: bool = False,
    ) -> list[MultimodalSample]:
        self.ensure_exists()
        _validate_limit(limit)
        if split not in (None, "train", "val", "test"):
            raise DatasetAdapterError(
                f"Invalid split {split!r} for Speech Commands. Expected 'train', 'val', 'test', or None."
            )

        val_list_path = self.root_dir / "validation_list.txt"
        test_list_path = self.root_dir / "testing_list.txt"
        if not val_list_path.is_file() or not test_list_path.is_file():
            raise DatasetAdapterError(
                "Speech Commands requires both 'validation_list.txt' and 'testing_list.txt' "
                f"in '{self.root_dir}'."
            )

        val_set = self._read_split_list(val_list_path, root_dir=self.root_dir)
        test_set = self._read_split_list(test_list_path, root_dir=self.root_dir)
        if not val_set or not test_set:
            raise DatasetAdapterError(
                "Speech Commands validation and testing split lists must both contain WAV paths."
            )
        overlap = val_set & test_set
        if overlap:
            raise DatasetAdapterError(
                f"Speech Commands validation/testing lists overlap at '{sorted(overlap)[0]}'."
            )

        samples: list[MultimodalSample] = []
        for class_dir in sorted(p for p in self.root_dir.iterdir() if p.is_dir()):
            is_noise = class_dir.name == "_background_noise_"
            if is_noise and not include_background_noise:
                continue

            for wav_path in sorted(class_dir.glob("*.wav")):
                rel_path = wav_path.relative_to(self.root_dir).as_posix()
                if rel_path in val_set:
                    official_split = "val"
                elif rel_path in test_set:
                    official_split = "test"
                else:
                    official_split = "train"

                if split is not None and official_split != split:
                    continue

                speaker_match = re.fullmatch(r"(.+)_nohash_(\d+)", wav_path.stem)
                if not is_noise and speaker_match is None:
                    raise DatasetAdapterError(
                        f"Malformed Speech Commands filename '{wav_path.name}'; expected "
                        "<speaker>_nohash_<utterance>.wav."
                    )
                speaker_id = speaker_match.group(1) if speaker_match else wav_path.stem
                samples.append(
                    MultimodalSample(
                        sample_id=f"speech_commands:{rel_path}",
                        modality="audio",
                        data_ref=rel_path,
                        label="background_noise" if is_noise else class_dir.name,
                        source="speech_commands",
                        group_id=speaker_id,
                        metadata={
                            "official_split": official_split,
                            "speaker_id": speaker_id,
                            "is_background_noise": is_noise,
                        },
                    )
                )

        if not samples:
            raise DatasetAdapterError(
                f"No matching Speech Commands WAV files found in '{self.root_dir}' for split={split!r}."
            )

        if split is None:
            by_split: dict[str, list[MultimodalSample]] = defaultdict(list)
            for sample in samples:
                by_split[str(sample.metadata["official_split"])].append(sample)
            _assert_group_disjoint(by_split, "Speech Commands")

        return _deterministic_subset(samples, limit=limit, seed=seed)

    @staticmethod
    def _read_split_list(path: Path, *, root_dir: Path) -> set[str]:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            raise DatasetAdapterError(f"Cannot read Speech Commands split list '{path}': {exc}") from exc

        entries: set[str] = set()
        root_resolved = root_dir.resolve()
        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue
            normalized = line.replace("\\", "/")
            relative = PurePosixPath(normalized)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or len(relative.parts) != 2
                or relative.suffix.lower() != ".wav"
            ):
                raise DatasetAdapterError(
                    f"Malformed Speech Commands path at {path}:{line_number}: {raw_line!r}."
                )
            rel_path = relative.as_posix()
            resolved = (root_dir / Path(*relative.parts)).resolve()
            if root_resolved not in resolved.parents or not resolved.is_file():
                raise DatasetAdapterError(
                    f"Speech Commands split list references missing/out-of-root WAV '{rel_path}'."
                )
            if rel_path in entries:
                raise DatasetAdapterError(
                    f"Duplicate Speech Commands path '{rel_path}' in '{path}'."
                )
            entries.add(rel_path)
        return entries


class UCF101Adapter(BaseDatasetAdapter):
    """Adapter for UCF101 class-folder videos and official split protocols (1, 2, 3)."""

    dataset_name = "ucf101"
    modality = "video"
    _GROUP_PATTERN = re.compile(r"^v_([A-Za-z0-9_]+)_g(\d+)_c(\d+)$")
    _VALID_EXTENSIONS = (".avi",)

    def load_samples(
        self,
        split: str | None = None,
        limit: int | None = None,
        seed: int = 42,
        split_protocol: int = 1,
        split_file: str | Path | None = None,
    ) -> list[MultimodalSample]:
        self.ensure_exists()
        _validate_limit(limit)
        if split not in (None, "train", "test"):
            raise DatasetAdapterError(
                f"Invalid split {split!r} for UCF101. Expected 'train', 'test', or None."
            )
        if (
            isinstance(split_protocol, bool)
            or not isinstance(split_protocol, int)
            or split_protocol not in (1, 2, 3)
        ):
            raise DatasetAdapterError(
                f"Invalid UCF101 split_protocol {split_protocol!r}. Expected 1, 2, or 3."
            )

        entries: list[tuple[str, str, str]] = []
        if split_file is not None:
            entries.extend(self._parse_split_file(Path(split_file), expected_protocol=split_protocol))
        else:
            if split in (None, "train"):
                entries.extend(
                    self._parse_split_file(
                        self.root_dir / f"trainlist0{split_protocol}.txt",
                        expected_protocol=split_protocol,
                    )
                )
            if split in (None, "test"):
                entries.extend(
                    self._parse_split_file(
                        self.root_dir / f"testlist0{split_protocol}.txt",
                        expected_protocol=split_protocol,
                    )
                )

        root_resolved = self.root_dir.resolve()
        samples: list[MultimodalSample] = []
        for rel_path, label, official_split in entries:
            if split is not None and official_split != split:
                continue

            if ".." in Path(rel_path).parts or Path(rel_path).is_absolute():
                raise DatasetAdapterError(f"Path traversal or absolute path rejected: '{rel_path}'.")

            video_path = (self.root_dir / rel_path).resolve()
            if root_resolved not in video_path.parents:
                raise DatasetAdapterError(f"Path escapes dataset root: '{rel_path}'.")
            if video_path.suffix.lower() not in self._VALID_EXTENSIONS:
                raise DatasetAdapterError(
                    f"Invalid UCF101 video extension '{video_path.suffix}' for '{rel_path}'."
                )
            if not video_path.is_file():
                raise DatasetAdapterError(f"Missing UCF101 video file: '{video_path}'.")

            match = self._GROUP_PATTERN.match(video_path.stem)
            if not match:
                raise DatasetAdapterError(
                    f"UCF101 filename '{video_path.name}' does not match 'v_<Action>_g<XX>_c<YY>' convention."
                )
            if match.group(1).casefold() != label.casefold():
                raise DatasetAdapterError(
                    f"UCF101 class/path mismatch: directory '{label}' does not match "
                    f"filename action '{match.group(1)}' in '{rel_path}'."
                )
            group_id = f"{label}_g{match.group(2)}"

            samples.append(
                MultimodalSample(
                    sample_id=f"ucf101:{rel_path}",
                    modality="video",
                    data_ref=rel_path,
                    label=label,
                    source="ucf101",
                    group_id=group_id,
                    metadata={
                        "official_split": official_split,
                        "split_protocol": split_protocol,
                    },
                )
            )

        if not samples:
            raise DatasetAdapterError(f"No UCF101 videos found in '{self.root_dir}'.")

        return _deterministic_subset(samples, limit=limit, seed=seed)

    def _class_index_mapping(self) -> dict[str, int]:
        class_index_file = self.root_dir / "classInd.txt"
        if class_index_file.is_file():
            mapping: dict[str, int] = {}
            for line_number, line in enumerate(
                class_index_file.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 2 or not parts[0].isdigit():
                    raise DatasetAdapterError(
                        f"Malformed UCF101 classInd.txt line {line_number}: {line!r}."
                    )
                index, name = int(parts[0]), parts[1]
                if index in mapping.values() or name in mapping:
                    raise DatasetAdapterError(f"Duplicate UCF101 class index/name at line {line_number}.")
                mapping[name] = index
            return mapping

        class_names = sorted(
            p.name for p in self.root_dir.iterdir() if p.is_dir() and any(p.glob("*.avi"))
        )
        return {name: index for index, name in enumerate(class_names, start=1)}

    def _parse_split_file(
        self, path: Path, *, expected_protocol: int
    ) -> list[tuple[str, str, str]]:
        if not path.is_file():
            raise DatasetAdapterError(f"UCF101 split file not found: '{path}'.")
        name_match = re.fullmatch(r"(train|test)list0([123])\.txt", path.name.lower())
        if name_match is None or int(name_match.group(2)) != expected_protocol:
            raise DatasetAdapterError(
                f"Invalid UCF101 split filename '{path.name}' for protocol {expected_protocol}."
            )
        is_train = name_match.group(1) == "train"
        official_split = "train" if is_train else "test"
        class_index = self._class_index_mapping()
        parsed: list[tuple[str, str, str]] = []
        seen_paths: set[str] = set()
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            rel_path = parts[0].replace("\\", "/")
            relative = PurePosixPath(rel_path)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or len(relative.parts) != 2
                or relative.suffix.lower() not in self._VALID_EXTENSIONS
            ):
                raise DatasetAdapterError(
                    f"Path traversal or malformed UCF101 path at line {idx} in '{path}': {line!r}."
                )
            rel_path = relative.as_posix()
            if rel_path in seen_paths:
                raise DatasetAdapterError(f"Duplicate UCF101 split path '{rel_path}' in '{path}'.")
            seen_paths.add(rel_path)
            label = relative.parts[0]
            if label not in class_index:
                raise DatasetAdapterError(
                    f"Unknown UCF101 class directory '{label}' at line {idx} in '{path}'."
                )
            if is_train:
                if len(parts) != 2 or not parts[1].isdigit() or not (1 <= int(parts[1]) <= 101):
                    raise DatasetAdapterError(
                        f"Invalid UCF101 class index at line {idx} in '{path}': {line!r}."
                    )
                if int(parts[1]) != class_index[label]:
                    raise DatasetAdapterError(
                        f"UCF101 class index {parts[1]} does not match class '{label}' "
                        f"(expected {class_index[label]}) at line {idx} in '{path}'."
                    )
            elif len(parts) != 1:
                raise DatasetAdapterError(
                    f"Malformed UCF101 test-list entry at line {idx} in '{path}': {line!r}."
                )
            parsed.append((rel_path, label, official_split))
        return parsed


def load_benchmark_samples(
    dataset_name: str,
    config_path: str | Path = "configs/data.yaml",
    *,
    overrides: Mapping[str, Any] | None = None,
) -> BenchmarkLoadResult:
    """Load configured benchmark samples without mixing official test partitions.

    Validation is carved only from the official training partition for datasets
    that do not provide an official validation split. Official test membership
    remains separate, though ``subset_limit`` may cap the returned test samples.
    """
    import yaml

    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Data configuration file not found: '{path}'.")
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read data configuration '{path}': {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError(f"Data configuration '{path}' must contain a YAML mapping.")
    benchmarks = cfg.get("benchmarks", {})
    if not isinstance(benchmarks, dict):
        raise ConfigError("'benchmarks' must be a YAML mapping.")
    if dataset_name not in benchmarks:
        raise DatasetAdapterError(f"Benchmark '{dataset_name}' not configured in '{path}'.")

    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise ConfigError("benchmark overrides must be a mapping.")
        allowed_overrides = {
            "root_dir", "subset_limit", "test_subset_limit", "seed", "split_protocol", "split_files"
        }
        unexpected = set(overrides) - allowed_overrides
        if unexpected:
            raise ConfigError(f"Unsupported benchmark override(s): {sorted(unexpected)}.")
        if "seed" in overrides:
            cfg = dict(cfg)
            cfg["splits"] = dict(cfg.get("splits", {}))
            cfg["splits"]["seed"] = overrides["seed"]
        if any(name != "seed" for name in overrides):
            cfg = dict(cfg)
            cfg["benchmarks"] = dict(benchmarks)
            cfg["benchmarks"][dataset_name] = dict(benchmarks[dataset_name])
            for name in (
                "root_dir", "subset_limit", "test_subset_limit", "split_protocol", "split_files"
            ):
                if name in overrides:
                    cfg["benchmarks"][dataset_name][name] = overrides[name]
            benchmarks = cfg["benchmarks"]

    splits_cfg = cfg.get("splits", {})
    if not isinstance(splits_cfg, dict):
        raise ConfigError("'splits' must be a YAML mapping.")
    ratio_values = [
        splits_cfg.get("train_ratio", 0.7),
        splits_cfg.get("val_ratio", 0.15),
        splits_cfg.get("test_ratio", 0.15),
    ]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in ratio_values):
        raise ConfigError("train_ratio, val_ratio, and test_ratio must be finite numbers.")
    train_ratio, val_ratio, test_ratio = map(float, ratio_values)
    if not all(isfinite(value) for value in (train_ratio, val_ratio, test_ratio)):
        raise ConfigError("train_ratio, val_ratio, and test_ratio must be finite numbers.")
    _validate_ratios(train_ratio, val_ratio, test_ratio)

    seed = splits_cfg.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigError("'splits.seed' must be a non-negative integer.")
    group_aware = splits_cfg.get("group_aware", True)
    if not isinstance(group_aware, bool):
        raise ConfigError("'splits.group_aware' must be a boolean.")

    bench_cfg = benchmarks[dataset_name]
    if not isinstance(bench_cfg, dict):
        raise ConfigError(f"'benchmarks.{dataset_name}' must be a YAML mapping.")
    root_dir = bench_cfg.get("root_dir")
    if not isinstance(root_dir, str) or not root_dir.strip():
        raise ConfigError(f"'benchmarks.{dataset_name}.root_dir' must be a non-empty path string.")
    subset_limit = bench_cfg.get("subset_limit")
    if subset_limit is not None and (
        isinstance(subset_limit, bool) or not isinstance(subset_limit, int)
    ):
        raise DatasetAdapterError("subset_limit must be a positive integer or null.")
    split_protocol = bench_cfg.get("split_protocol", 1)
    _validate_limit(subset_limit)
    test_subset_limit = bench_cfg.get("test_subset_limit", subset_limit)
    _validate_limit(test_subset_limit)
    if isinstance(split_protocol, bool) or not isinstance(split_protocol, int) or split_protocol not in (1, 2, 3):
        raise DatasetAdapterError("split_protocol must be integer 1, 2, or 3.")

    dataset_revisions = {
        "cifar10": "official-python-archive-md5-c58f30108f718f92721af3b95e74349a",
        "ag_news": "huggingface-parquet-convert-4efd5262b756aee7a12710ca78c74aa258660063",
        "speech_commands": "v0.02",
        "ucf101": "official-rar-sha256-ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55-splits-sha256-5c0d1a53b8ed364a2ac830a73f405e51bece7d98ce1254fd19ed4a36b224bd27",
    }
    dataset_sources = {
        "cifar10": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "ag_news": "https://huggingface.co/datasets/fancyzhx/ag_news",
        "speech_commands": "https://huggingface.co/datasets/google/speech_commands",
        "ucf101": "https://www.crcv.ucf.edu/research/data-sets/ucf101/",
    }
    dataset_modalities = {
        "cifar10": "image",
        "ag_news": "text",
        "speech_commands": "audio",
        "ucf101": "video",
    }
    if dataset_name not in dataset_sources:
        raise DatasetAdapterError(f"No adapter registered for benchmark '{dataset_name}'.")

    dataset_revision = bench_cfg.get("dataset_revision", dataset_revisions[dataset_name])
    license_status = bench_cfg.get("license_status", "unverified; consult authoritative dataset terms")
    if not isinstance(dataset_revision, str) or not dataset_revision.strip():
        raise ConfigError(f"'benchmarks.{dataset_name}.dataset_revision' must be a non-empty string.")
    if not isinstance(license_status, str) or not license_status.strip():
        raise ConfigError(f"'benchmarks.{dataset_name}.license_status' must be a non-empty string.")

    loaders_cfg = cfg.get("loaders", {})
    if not isinstance(loaders_cfg, dict):
        raise ConfigError("'loaders' must be a YAML mapping.")
    modality = dataset_modalities[dataset_name]
    preprocessing = loaders_cfg.get(modality, {})
    if not isinstance(preprocessing, dict):
        raise ConfigError(f"'loaders.{modality}' must be a YAML mapping.")
    preprocessing = dict(preprocessing)
    if modality == "image":
        color_mode = preprocessing.get("color_mode", "RGB")
        if color_mode != "RGB":
            raise ConfigError("'loaders.image.color_mode' currently supports only 'RGB'.")
        preprocessing["color_mode"] = color_mode
    elif modality == "audio":
        target_sample_rate = preprocessing.get("target_sample_rate")
        if target_sample_rate is not None and (
            isinstance(target_sample_rate, bool)
            or not isinstance(target_sample_rate, int)
            or target_sample_rate <= 0
        ):
            raise ConfigError(
                "'loaders.audio.target_sample_rate' must be a positive integer or null."
            )
    elif modality == "text":
        encoding = preprocessing.get("encoding", "utf-8")
        if not isinstance(encoding, str) or not encoding.strip():
            raise ConfigError("'loaders.text.encoding' must be a non-empty string.")
        try:
            codecs.lookup(encoding)
        except LookupError as exc:
            raise ConfigError(
                f"'loaders.text.encoding' is not a supported codec: {encoding!r}."
            ) from exc
        preprocessing["encoding"] = encoding
    elif modality == "video":
        num_frames = preprocessing.get("num_frames", 16)
        if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames <= 0:
            raise ConfigError("'loaders.video.num_frames' must be a positive integer.")
        preprocessing["num_frames"] = num_frames

    splits: dict[str, list[MultimodalSample]]
    if dataset_name in ("cifar10", "ag_news"):
        adapter = CIFAR10Adapter(root_dir) if dataset_name == "cifar10" else AGNewsAdapter(root_dir)
        official_train = adapter.load_samples(split="train", limit=subset_limit, seed=seed)
        official_test = adapter.load_samples(split="test", limit=test_subset_limit, seed=seed)
        train, val = _split_development_samples(
            official_train,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            group_aware=group_aware,
        )
        splits = {"train": train, "val": val, "test": official_test}
        protocol_name = "official_train_test+seeded_validation_from_train"
    elif dataset_name == "speech_commands":
        adapter = SpeechCommandsAdapter(root_dir)
        splits = {
            "train": adapter.load_samples(split="train", limit=subset_limit, seed=seed),
            "val": adapter.load_samples(split="val", limit=subset_limit, seed=seed),
            "test": adapter.load_samples(split="test", limit=test_subset_limit, seed=seed),
        }
        _assert_group_disjoint(splits, "Speech Commands")
        protocol_name = "official_train_val_test"
    else:
        split_files = bench_cfg.get("split_files", {})
        if not isinstance(split_files, dict):
            raise ConfigError("'benchmarks.ucf101.split_files' must be a mapping.")
        root_path = Path(root_dir)
        split_paths: dict[str, Path] = {}
        for split_name in ("train", "test"):
            configured_path = split_files.get(
                split_name, f"{split_name}list0{split_protocol}.txt"
            )
            if not isinstance(configured_path, str) or not configured_path.strip():
                raise ConfigError(f"UCF101 split_files.{split_name} must be a path string.")
            candidate = Path(configured_path)
            candidate = candidate if candidate.is_absolute() else root_path / candidate
            try:
                candidate.resolve().relative_to(root_path.resolve())
            except ValueError as exc:
                raise ConfigError(f"UCF101 split file escapes dataset root: '{configured_path}'.") from exc
            split_paths[split_name] = candidate

        adapter = UCF101Adapter(root_dir)
        official_splits = {
            split_name: adapter.load_samples(
                split=split_name,
                limit=subset_limit if split_name == "train" else test_subset_limit,
                seed=seed,
                split_protocol=split_protocol,
                split_file=split_paths[split_name],
            )
            for split_name in ("train", "test")
        }
        _assert_group_disjoint(official_splits, "UCF101")
        if val_ratio > 0 and not group_aware:
            raise DatasetAdapterError(
                "UCF101 requires group_aware=true when carving validation from official training data."
            )
        train, val = _split_development_samples(
            official_splits["train"],
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            group_aware=True,
        )
        splits = {"train": train, "val": val, "test": official_splits["test"]}
        _assert_group_disjoint(splits, "UCF101")
        protocol_name = f"official_split_{split_protocol}+seeded_validation_from_train"

    all_samples = [sample for samples in splits.values() for sample in samples]
    if dataset_name == "cifar10":
        names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
        label_mapping: dict[str, int | str] = {str(i): name for i, name in enumerate(names)}
    elif dataset_name == "ag_news":
        label_mapping = {"0": "World", "1": "Sports", "2": "Business", "3": "Sci/Tech"}
    else:
        labels = sorted({sample.label for sample in all_samples if sample.label is not None}, key=str)
        label_mapping = {str(label): label for label in labels}

    return BenchmarkLoadResult(
        dataset_name=dataset_name,
        splits=splits,
        split_protocol=protocol_name,
        seed=seed,
        subset_limit=subset_limit,
        group_aware=group_aware,
        modality=modality,
        root_dir=Path(root_dir),
        dataset_source=dataset_sources[dataset_name],
        dataset_revision=dataset_revision,
        license_status=license_status,
        label_mapping=label_mapping,
        preprocessing=dict(preprocessing),
        test_subset_limit=test_subset_limit,
        split_ratios={
            "train_ratio": train_ratio,
            "validation_ratio": val_ratio,
            "test_ratio": test_ratio,
        },
    )


def register_default_datasets(
    registry: DatasetRegistry,
    data_root: str | Path = "data/raw",
    *,
    replace: bool = False,
    skip_existing: bool = True,
) -> DatasetRegistry:
    """Register the four Sprint 05 benchmark dataset definitions safely."""
    root = Path(data_root)
    entries = [
        DatasetEntry(
            name="cifar10",
            modality="image",
            source="https://www.cs.toronto.edu/~kriz/cifar.html",
            local_path=(root / "images" / "cifar10").as_posix(),
            splits={"train": "data_batch_1..5", "test": "test_batch"},
            metadata={
                "format": "python_pickle_archive",
                "num_classes": 10,
                "dataset_revision": "unversioned-local-python-archive",
                "license_status": "unverified; consult authoritative terms",
            },
        ),
        DatasetEntry(
            name="speech_commands",
            modality="audio",
            source="https://huggingface.co/datasets/google/speech_commands",
            local_path=(root / "audio" / "speech_commands").as_posix(),
            splits={"train": "train", "val": "validation_list.txt", "test": "testing_list.txt"},
            metadata={
                "format": "wav_with_split_lists",
                "sample_rate": 16000,
                "dataset_revision": "v0.02",
                "license_status": "CC BY 4.0 declared by the dataset card",
            },
        ),
        DatasetEntry(
            name="ag_news",
            modality="text",
            source="https://huggingface.co/datasets/fancyzhx/ag_news",
            local_path=(root / "text" / "ag_news").as_posix(),
            splits={
                "train": "train*.parquet or train/ shards",
                "test": "test*.parquet or test/ shards",
            },
            metadata={
                "format": "huggingface_parquet",
                "num_classes": 4,
                "dataset_revision": "unversioned-local-Hugging-Face-export",
                "license_status": "unknown on dataset card; redistribution terms unverified",
            },
        ),
        DatasetEntry(
            name="ucf101",
            modality="video",
            source="https://www.crcv.ucf.edu/research/data-sets/ucf101/",
            local_path=(root / "videos" / "ucf101").as_posix(),
            splits={"train": "trainlist01..03.txt", "test": "testlist01..03.txt"},
            metadata={
                "format": "avi_class_folders_with_split_lists",
                "num_classes": 101,
                "dataset_revision": "unversioned-local-copy",
                "license_status": "unverified; consult authoritative terms",
            },
        ),
    ]
    for entry in entries:
        if entry.name in registry and skip_existing and not replace:
            continue
        registry.register(entry, replace=replace)
    return registry
