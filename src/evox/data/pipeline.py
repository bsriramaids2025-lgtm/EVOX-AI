"""Unified, deterministic multimodal preprocessing and batching."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from torch.utils.data import DataLoader, Dataset
import yaml

from evox.data.adapters import BenchmarkLoadResult
from evox.data.loaders import load_audio, load_image_sample, load_text, load_video_frames
from evox.data.loaders.video import VideoClip
from evox.data.schemas import VALID_MODALITIES, MultimodalSample
from evox.utils.config import ConfigError


class PipelineError(ValueError):
    """Raised when pipeline configuration or sample content is invalid."""


class Tokenizer(Protocol):
    """Small tokenizer contract used by the text preprocessing stage."""

    def encode(self, text: str, *, max_length: int) -> list[int]: ...


@dataclass(frozen=True)
class DeterministicTokenizer:
    """Dependency-free stable token IDs; not a pretrained vocabulary."""

    vocab_size: int = 30_000
    lowercase: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int) or self.vocab_size < 8:
            raise PipelineError("tokenizer.vocab_size must be an integer >= 8.")
        if not isinstance(self.lowercase, bool):
            raise PipelineError("tokenizer.lowercase must be a boolean.")

    def encode(self, text: str, *, max_length: int) -> list[int]:
        if not isinstance(text, str) or not text.strip():
            raise PipelineError("Text input must be a non-empty string.")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            raise PipelineError("max_length must be a positive integer.")
        normalized = text.strip().lower() if self.lowercase else text.strip()
        tokens = re.findall(r"\w+|[^\w\s]", normalized, flags=re.UNICODE)
        ids = []
        for token in tokens[:max_length]:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            ids.append(2 + int.from_bytes(digest, "big") % (self.vocab_size - 2))
        return ids or [1]


@dataclass(frozen=True)
class PipelineConfig:
    """Validated preprocessing and batching settings."""

    image_size: tuple[int, int] = (224, 224)
    image_mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    image_std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    audio_sample_rate: int | None = None
    audio_channels: str = "preserve"
    audio_max_duration_seconds: float | None = None
    max_text_length: int = 128
    text_lowercase: bool = True
    tokenizer_vocab_size: int = 30_000
    video_frames: int = 16
    video_size: tuple[int, int] = (224, 224)
    video_mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    video_std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    batch_size: int = 32
    shuffle: bool = True
    seed: int = 42
    num_workers: int = 0
    pin_memory: bool = False
    drop_last: bool = False
    missing_modality_policy: str = "allow"
    pad_token_id: int = 0
    dataset_name: str | None = None
    root_dir: str | None = None
    modalities: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        for name, size in (("image_size", self.image_size), ("video_size", self.video_size)):
            if (
                not isinstance(size, (tuple, list))
                or len(size) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in size)
            ):
                raise PipelineError(f"{name} must contain two positive integers.")
        for name, values in (("image_mean", self.image_mean), ("image_std", self.image_std),
                             ("video_mean", self.video_mean), ("video_std", self.video_std)):
            if not isinstance(values, (tuple, list)) or len(values) != 3 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in values
            ):
                raise PipelineError(f"{name} must contain three finite numbers.")
        if any(v <= 0 for v in tuple(self.image_std) + tuple(self.video_std)):
            raise PipelineError("Normalization standard deviations must be positive.")
        ints = (("max_text_length", self.max_text_length, 1), ("tokenizer_vocab_size", self.tokenizer_vocab_size, 8),
                ("video_frames", self.video_frames, 1), ("batch_size", self.batch_size, 1),
                ("seed", self.seed, 0), ("num_workers", self.num_workers, 0), ("pad_token_id", self.pad_token_id, 0))
        for name, value, minimum in ints:
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise PipelineError(f"{name} must be an integer >= {minimum}.")
        if self.audio_sample_rate is not None and (isinstance(self.audio_sample_rate, bool) or not isinstance(self.audio_sample_rate, int) or self.audio_sample_rate <= 0):
            raise PipelineError("audio_sample_rate must be a positive integer or null.")
        if self.audio_max_duration_seconds is not None and (
            isinstance(self.audio_max_duration_seconds, bool)
            or not isinstance(self.audio_max_duration_seconds, (int, float))
            or not math.isfinite(self.audio_max_duration_seconds)
            or self.audio_max_duration_seconds <= 0
        ):
            raise PipelineError("audio_max_duration_seconds must be positive and finite or null.")
        if self.audio_channels not in ("preserve", "mono", "first"):
            raise PipelineError("audio_channels must be 'preserve', 'mono', or 'first'.")
        if not all(isinstance(v, bool) for v in (self.text_lowercase, self.shuffle, self.pin_memory, self.drop_last)):
            raise PipelineError("text_lowercase, shuffle, pin_memory, and drop_last must be booleans.")
        if self.missing_modality_policy not in ("allow", "reject"):
            raise PipelineError("missing_modality_policy must be 'allow' or 'reject'.")
        if self.modalities is not None and (
            not isinstance(self.modalities, (tuple, list))
            or not self.modalities
            or any(not isinstance(m, str) or m not in VALID_MODALITIES for m in self.modalities)
            or len(set(self.modalities)) != len(self.modalities)
        ):
            raise PipelineError(f"modalities must be unique values from {VALID_MODALITIES}.")
        for name, value in (("dataset_name", self.dataset_name), ("root_dir", self.root_dir)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise PipelineError(f"{name} must be a non-empty string or null.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PipelineConfig:
        if not isinstance(raw, dict):
            raise ConfigError("Pipeline configuration must be a YAML mapping.")
        image = raw.get("image", {})
        audio = raw.get("audio", {})
        text = raw.get("text", {})
        video = raw.get("video", {})
        batching = raw.get("batching", {})
        for name, section in (("image", image), ("audio", audio), ("text", text), ("video", video), ("batching", batching)):
            if not isinstance(section, dict):
                raise ConfigError(f"pipeline.{name} must be a YAML mapping.")

        def pair(value: Any, name: str) -> tuple[int, int]:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ConfigError(f"pipeline.{name} must contain two positive integers.")
            if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in value):
                raise ConfigError(f"pipeline.{name} must contain two positive integers.")
            return (value[0], value[1])

        def triple(value: Any, name: str, *, positive: bool) -> tuple[float, float, float]:
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                raise ConfigError(f"pipeline.{name} must contain three finite numbers.")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
                raise ConfigError(f"pipeline.{name} must contain three finite numbers.")
            values = tuple(float(v) for v in value)
            if any(not math.isfinite(v) for v in values):
                raise ConfigError(f"pipeline.{name} must contain finite numbers.")
            if positive and any(v <= 0 for v in values):
                raise ConfigError(f"pipeline.{name} values must be positive.")
            return values  # type: ignore[return-value]

        bool_values = {
            "shuffle": batching.get("shuffle", True),
            "pin_memory": batching.get("pin_memory", False),
            "drop_last": batching.get("drop_last", False),
            "text_lowercase": text.get("lowercase", True),
        }
        if any(not isinstance(v, bool) for v in bool_values.values()):
            raise ConfigError("shuffle, pin_memory, drop_last, and text.lowercase must be booleans.")
        batch_size = batching.get("batch_size", 32)
        workers = batching.get("num_workers", 0)
        seed = batching.get("seed", 42)
        max_length = text.get("max_length", 128)
        vocab_size = text.get("vocab_size", 30_000)
        frames = video.get("num_frames", 16)
        sample_rate = audio.get("sample_rate")
        max_duration = audio.get("max_duration_seconds")
        pad_id = text.get("pad_token_id", 0)
        for name, value, minimum in (
            ("batch_size", batch_size, 1),
            ("num_workers", workers, 0),
            ("seed", seed, 0),
            ("max_length", max_length, 1),
            ("vocab_size", vocab_size, 8),
            ("video.num_frames", frames, 1),
            ("text.pad_token_id", pad_id, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ConfigError(f"pipeline.{name} must be an integer >= {minimum}.")
        if sample_rate is not None and (
            isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0
        ):
            raise ConfigError("pipeline.audio.sample_rate must be a positive integer or null.")
        if max_duration is not None and (
            isinstance(max_duration, bool)
            or not isinstance(max_duration, (int, float))
            or not math.isfinite(max_duration)
            or max_duration <= 0
        ):
            raise ConfigError("pipeline.audio.max_duration_seconds must be positive and finite or null.")
        channels = audio.get("channels", "preserve")
        if channels not in ("preserve", "mono", "first"):
            raise ConfigError("pipeline.audio.channels must be 'preserve', 'mono', or 'first'.")
        missing = raw.get("missing_modality_policy", "allow")
        if missing not in ("allow", "reject"):
            raise ConfigError("pipeline.missing_modality_policy must be 'allow' or 'reject'.")
        dataset_name = raw.get("dataset_name")
        if dataset_name is not None and (not isinstance(dataset_name, str) or not dataset_name.strip()):
            raise ConfigError("pipeline.dataset_name must be a non-empty string or null.")
        root_dir = raw.get("root_dir")
        if root_dir is not None and (not isinstance(root_dir, str) or not root_dir.strip()):
            raise ConfigError("pipeline.root_dir must be a non-empty path or null.")
        modalities_raw = raw.get("modalities")
        modalities = None
        if modalities_raw is not None:
            if not isinstance(modalities_raw, list) or not modalities_raw:
                raise ConfigError("pipeline.modalities must be a non-empty list or null.")
            if (
                any(not isinstance(m, str) or m not in VALID_MODALITIES for m in modalities_raw)
                or len(set(modalities_raw)) != len(modalities_raw)
            ):
                raise ConfigError(f"pipeline.modalities must be unique values from {VALID_MODALITIES}.")
            modalities = tuple(modalities_raw)

        return cls(
            image_size=pair(image.get("size", [224, 224]), "image.size"),
            image_mean=triple(image.get("mean", [0, 0, 0]), "image.mean", positive=False),
            image_std=triple(image.get("std", [1, 1, 1]), "image.std", positive=True),
            audio_sample_rate=sample_rate,
            audio_channels=channels,
            audio_max_duration_seconds=max_duration,
            max_text_length=max_length,
            text_lowercase=bool_values["text_lowercase"],
            tokenizer_vocab_size=vocab_size,
            video_frames=frames,
            video_size=pair(video.get("size", [224, 224]), "video.size"),
            video_mean=triple(video.get("mean", [0, 0, 0]), "video.mean", positive=False),
            video_std=triple(video.get("std", [1, 1, 1]), "video.std", positive=True),
            batch_size=batch_size,
            shuffle=bool_values["shuffle"],
            seed=seed,
            num_workers=workers,
            pin_memory=bool_values["pin_memory"],
            drop_last=bool_values["drop_last"],
            missing_modality_policy=missing,
            pad_token_id=pad_id,
            dataset_name=dataset_name,
            root_dir=root_dir,
            modalities=modalities,
        )


@dataclass
class PipelineSample:
    """One dataset example, optionally containing multiple aligned modalities.

    ``modalities`` values are raw tensors or text. Alignment is a
    property of the sample supplied by its producer; this class does not infer it.
    """

    sample_id: str
    dataset_name: str
    task_name: str
    modalities: dict[str, Any]
    label: int | str | None = None
    group_id: str | None = None
    split: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    preprocessing: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise PipelineError("sample_id must be a non-empty string.")
        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise PipelineError("dataset_name must be a non-empty string.")
        if not isinstance(self.task_name, str) or not self.task_name.strip():
            raise PipelineError("task_name must be a non-empty string.")
        if not isinstance(self.modalities, dict) or not self.modalities:
            raise PipelineError("modalities must be a non-empty mapping.")
        if any(name not in VALID_MODALITIES for name in self.modalities):
            raise PipelineError(f"Unsupported modality key in {sorted(self.modalities)}.")
        if any(value is None for value in self.modalities.values()):
            raise PipelineError("Omit unavailable modality keys instead of assigning null values.")
        if not isinstance(self.metadata, dict) or not isinstance(self.preprocessing, dict):
            raise PipelineError("metadata and preprocessing must be mappings.")
        if self.label is not None and (
            isinstance(self.label, bool) or not isinstance(self.label, (int, str))
        ):
            raise PipelineError("label must be an integer, string, or null.")


def _resize_normalize(image: torch.Tensor, size: tuple[int, int], mean, std) -> torch.Tensor:
    if image.ndim != 3 or image.shape[0] != 3 or any(dim <= 0 for dim in image.shape):
        raise PipelineError("Image input must have shape (3,H,W).")
    tensor = image.to(torch.float32)
    if image.dtype == torch.uint8:
        tensor = tensor / 255.0
    elif not bool(torch.isfinite(tensor).all()) or bool((tensor < 0).any()) or bool((tensor > 1).any()):
        raise PipelineError("Float image inputs must be finite and in [0, 1].")
    tensor = F.interpolate(tensor.unsqueeze(0), size=size, mode="bilinear", align_corners=False)[0]
    mean_t = tensor.new_tensor(mean).view(3, 1, 1)
    std_t = tensor.new_tensor(std).view(3, 1, 1)
    return (tensor - mean_t) / std_t


def _prepare_audio(value: torch.Tensor, config: PipelineConfig, source_sample_rate: int | None = None) -> torch.Tensor:
    if value.ndim == 1:
        value = value.unsqueeze(0)
    if value.ndim != 2 or value.shape[0] < 1 or value.shape[1] < 1:
        raise PipelineError("Audio input must have shape (channels,samples) with non-zero sizes.")
    value = value.to(torch.float32)
    if not bool(torch.isfinite(value).all()):
        raise PipelineError("Audio input must contain only finite waveform values.")
    if config.audio_sample_rate is not None:
        if source_sample_rate is None:
            raise PipelineError("Audio sample rate is required when audio_sample_rate is configured.")
        if isinstance(source_sample_rate, bool) or not isinstance(source_sample_rate, int) or source_sample_rate <= 0:
            raise PipelineError("Audio sample rate metadata must be a positive integer.")
        if source_sample_rate != config.audio_sample_rate:
            value = AF.resample(value, orig_freq=source_sample_rate, new_freq=config.audio_sample_rate)
    if config.audio_max_duration_seconds is not None:
        effective_rate = config.audio_sample_rate or source_sample_rate
        if effective_rate is None:
            raise PipelineError(
                "A source audio sample rate is required when audio_max_duration_seconds is configured."
            )
        max_samples = max(1, round(config.audio_max_duration_seconds * effective_rate))
        value = value[:, :max_samples]
    if config.audio_channels == "mono" and value.shape[0] > 1:
        value = value.mean(dim=0, keepdim=True)
    elif config.audio_channels == "first":
        value = value[:1]
    return value


def _prepare_video(
    value: torch.Tensor, config: PipelineConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if value.ndim != 4 or value.shape[1] != 3 or any(dim <= 0 for dim in value.shape):
        raise PipelineError("Video input must have shape (frames,3,H,W).")
    if value.shape[0] < 1:
        raise PipelineError("Video input must contain at least one frame.")
    count = min(config.video_frames, value.shape[0])
    indices = torch.linspace(0, value.shape[0] - 1, steps=count).round().long()
    frames = value[indices].to(torch.float32)
    if value.dtype == torch.uint8:
        frames = frames / 255.0
    elif (
        not bool(torch.isfinite(frames).all())
        or bool((frames < 0).any())
        or bool((frames > 1).any())
    ):
        raise PipelineError("Float video inputs must be finite and in [0, 1].")
    frames = F.interpolate(frames, size=config.video_size, mode="bilinear", align_corners=False)
    mean = frames.new_tensor(config.video_mean).view(1, 3, 1, 1)
    std = frames.new_tensor(config.video_std).view(1, 3, 1, 1)
    frames = (frames - mean) / std
    return frames, torch.ones(count, dtype=torch.bool), indices


class MultimodalDataset(Dataset[PipelineSample]):
    """Map Phase 05 samples into preprocessed unified samples."""

    def __init__(
        self,
        samples: list[MultimodalSample | PipelineSample],
        *,
        root_dir: str | Path,
        config: PipelineConfig,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.config = config
        self.tokenizer = tokenizer if tokenizer is not None else DeterministicTokenizer(
            config.tokenizer_vocab_size, config.text_lowercase
        )
        # Keep paths and manifests lazy so large media datasets are not decoded
        # into RAM before a DataLoader starts. Cache CIFAR batches per worker.
        self.samples = list(samples)
        self._batch_cache: dict[str, Any] = {}

    def _prepare(self, sample: MultimodalSample | PipelineSample) -> PipelineSample:
        if isinstance(sample, PipelineSample):
            raw = sample
        elif isinstance(sample, MultimodalSample):
            modality = sample.modality
            dataset_name = sample.source or sample.metadata.get("dataset_name")
            if not isinstance(dataset_name, str) or not dataset_name.strip():
                raise PipelineError(
                    f"Sample {sample.sample_id!r} requires source or metadata.dataset_name "
                    "to prevent mixing unidentified datasets."
                )
            if modality == "image":
                value = load_image_sample(sample, root_dir=self.root_dir, batch_cache=self._batch_cache)
            elif modality == "audio":
                value, loaded_sample_rate = load_audio(
                    self.root_dir / sample.data_ref,
                    target_sample_rate=self.config.audio_sample_rate,
                )
            elif modality == "text":
                path = self.root_dir / sample.data_ref if sample.data_ref else None
                value = load_text(path=path, inline_text=sample.text if path is None else None)
            else:
                clip: VideoClip = load_video_frames(
                    self.root_dir / sample.data_ref, num_frames=self.config.video_frames
                )
                value = clip
            configured_task = sample.metadata.get("task_name", f"{dataset_name}_classification")
            if not isinstance(configured_task, str) or not configured_task.strip():
                raise PipelineError(f"Sample {sample.sample_id!r} has an invalid metadata.task_name.")
            raw = PipelineSample(
                sample_id=sample.sample_id,
                dataset_name=dataset_name,
                task_name=configured_task,
                modalities={modality: value},
                label=sample.label,
                group_id=sample.group_id,
                split=sample.metadata.get("official_split"),
                source=sample.source,
                metadata=dict(sample.metadata),
            )
            if modality == "audio":
                raw.metadata["audio_sample_rate"] = loaded_sample_rate
            elif modality == "video":
                raw.metadata["video_fps"] = clip.fps
                raw.metadata["video_timestamps_sec"] = list(clip.timestamps_sec)
        else:
            raise PipelineError(f"Unsupported sample type {type(sample).__name__}.")

        if self.config.dataset_name is not None and raw.dataset_name != self.config.dataset_name:
            raise PipelineError(
                f"Sample dataset {raw.dataset_name!r} does not match configured "
                f"dataset {self.config.dataset_name!r}."
            )
        selected = set(self.config.modalities or VALID_MODALITIES)
        raw_modalities = {key: value for key, value in raw.modalities.items() if key in selected}
        if not raw_modalities:
            raise PipelineError(
                f"Sample {raw.sample_id!r} has no modality selected by pipeline.modalities."
            )

        prepared: dict[str, Any] = {}
        for modality, value in raw_modalities.items():
            if modality == "image":
                if not isinstance(value, torch.Tensor):
                    raise PipelineError("Image modality must be a torch.Tensor.")
                if value.device.type != "cpu":
                    raise PipelineError("Dataset image tensors must be on CPU before DataLoader batching.")
                prepared[modality] = _resize_normalize(
                    value, self.config.image_size, self.config.image_mean, self.config.image_std
                )
            elif modality == "audio":
                if not isinstance(value, torch.Tensor):
                    raise PipelineError("Audio modality must be a torch.Tensor.")
                if value.device.type != "cpu":
                    raise PipelineError("Dataset audio tensors must be on CPU before DataLoader batching.")
                source_rate = raw.metadata.get("audio_sample_rate", raw.metadata.get("sample_rate"))
                prepared[modality] = _prepare_audio(value, self.config, source_rate)
            elif modality == "text":
                text_value = value if isinstance(value, str) else value.get("text") if isinstance(value, dict) else None
                if not isinstance(text_value, str) or not text_value.strip():
                    raise PipelineError("Text modality must contain non-empty text.")
                ids = self.tokenizer.encode(text_value, max_length=self.config.max_text_length)
                if not isinstance(ids, (list, tuple)) or not ids or any(
                    isinstance(token_id, bool)
                    or not isinstance(token_id, int)
                    or token_id < 0
                    for token_id in ids
                ):
                    raise PipelineError("Tokenizer must return a non-empty sequence of non-negative integer IDs.")
                if len(ids) > self.config.max_text_length:
                    raise PipelineError("Tokenizer returned more IDs than max_text_length.")
                prepared[modality] = torch.tensor(ids, dtype=torch.long)
            elif modality == "video":
                frames = value.frames if isinstance(value, VideoClip) else value
                if not isinstance(frames, torch.Tensor):
                    raise PipelineError("Video modality must be a VideoClip or torch.Tensor.")
                if frames.device.type != "cpu":
                    raise PipelineError("Dataset video tensors must be on CPU before DataLoader batching.")
                if isinstance(value, VideoClip):
                    raw.metadata.setdefault("video_fps", value.fps)
                    raw.metadata.setdefault("video_timestamps_sec", list(value.timestamps_sec))
                frames, _, indices = _prepare_video(frames, self.config)
                prepared[modality] = frames
                timestamps = raw.metadata.get("video_timestamps_sec")
                if isinstance(timestamps, list) and len(timestamps) == len(indices):
                    raw.metadata["video_timestamps_sec"] = [timestamps[i] for i in indices.tolist()]
        return PipelineSample(
            sample_id=raw.sample_id,
            dataset_name=raw.dataset_name,
            task_name=raw.task_name,
            modalities=prepared,
            label=raw.label,
            group_id=raw.group_id,
            split=raw.split,
            source=raw.source,
            metadata=dict(raw.metadata),
            preprocessing={
                **raw.preprocessing,
                "image_size": self.config.image_size,
                "audio_sample_rate": self.config.audio_sample_rate,
                "audio_max_duration_seconds": self.config.audio_max_duration_seconds,
                "audio_channels": self.config.audio_channels,
                "text_max_length": self.config.max_text_length,
                "video_frames": self.config.video_frames,
                "video_size": self.config.video_size,
            },
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> PipelineSample:
        return self._prepare(self.samples[index])


def multimodal_collate(
    samples: list[PipelineSample], *, pad_token_id: int = 0, missing_policy: str = "allow"
) -> dict[str, Any]:
    """Pad variable sequences and preserve metadata alongside batched tensors."""
    if not samples:
        raise PipelineError("Cannot collate an empty batch.")
    if missing_policy not in ("allow", "reject"):
        raise PipelineError("missing_policy must be 'allow' or 'reject'.")
    if len({(s.dataset_name, s.task_name) for s in samples}) != 1:
        raise PipelineError("A batch cannot mix datasets or task label spaces.")
    label_types = {type(sample.label) for sample in samples if sample.label is not None}
    if len(label_types) > 1:
        raise PipelineError("A batch cannot mix integer and string labels.")
    modalities = sorted({m for sample in samples for m in sample.modalities})
    presence: dict[str, torch.Tensor] = {}
    batch_modalities: dict[str, torch.Tensor] = {}
    masks: dict[str, torch.Tensor] = {}
    for modality in modalities:
        present = [sample.modalities.get(modality) for sample in samples]
        present_flags = torch.tensor([value is not None for value in present], dtype=torch.bool)
        if missing_policy == "reject" and not bool(present_flags.all()):
            raise PipelineError(f"Batch has missing '{modality}' modalities.")
        template = next(value for value in present if value is not None)
        expected_dtype = torch.long if modality == "text" else torch.float32
        expected_rank = {"image": 3, "audio": 2, "text": 1, "video": 4}[modality]
        for value in present:
            if value is None:
                continue
            if not isinstance(value, torch.Tensor):
                raise PipelineError(f"Prepared {modality} values must be torch tensors.")
            if value.device.type != "cpu" or value.dtype != expected_dtype:
                raise PipelineError(
                    f"Prepared {modality} tensors must use CPU {expected_dtype} tensors."
                )
            if value.ndim != expected_rank or any(size <= 0 for size in value.shape):
                raise PipelineError(f"Prepared {modality} tensors must have rank {expected_rank} and non-empty dimensions.")
            if modality == "image" and value.shape[0] != 3:
                raise PipelineError("Prepared images must have shape (3,H,W).")
            if modality == "video" and value.shape[1] != 3:
                raise PipelineError("Prepared videos must have shape (F,3,H,W).")
        presence[modality] = present_flags
        if modality == "text":
            max_len = max(int(value.shape[0]) for value in present if value is not None)
            ids = torch.full((len(samples), max_len), pad_token_id, dtype=torch.long)
            attn = torch.zeros((len(samples), max_len), dtype=torch.bool)
            for i, value in enumerate(present):
                if value is not None:
                    length = value.shape[0]
                    ids[i, :length] = value
                    attn[i, :length] = True
            batch_modalities[modality] = ids
            masks[modality] = attn
        elif modality == "audio":
            audio_samples = [sample for sample in samples if "audio" in sample.modalities]
            rates = []
            for sample in audio_samples:
                effective_rate = sample.preprocessing.get("audio_sample_rate")
                if effective_rate is None:
                    effective_rate = sample.metadata.get(
                        "audio_sample_rate", sample.metadata.get("sample_rate")
                    )
                rates.append(effective_rate)
            known_rates = {rate for rate in rates if rate is not None}
            if len(known_rates) > 1 or (known_rates and any(rate is None for rate in rates)):
                raise PipelineError(
                    "Audio sample rates must match within a batch; configure resampling if needed."
                )
            if any(value is not None and value.shape[0] != template.shape[0] for value in present):
                raise PipelineError("Audio channel counts must match within a batch.")
            max_len = max(value.shape[1] for value in present if value is not None)
            batch = template.new_zeros((len(samples), template.shape[0], max_len))
            mask = torch.zeros((len(samples), max_len), dtype=torch.bool)
            for i, value in enumerate(present):
                if value is not None:
                    n = value.shape[1]
                    batch[i, :, :n] = value
                    mask[i, :n] = True
            batch_modalities[modality], masks[modality] = batch, mask
        elif modality == "video":
            max_frames = max(value.shape[0] for value in present if value is not None)
            shape = (len(samples), max_frames, *template.shape[1:])
            batch = template.new_zeros(shape)
            mask = torch.zeros((len(samples), max_frames), dtype=torch.bool)
            for i, value in enumerate(present):
                if value is not None:
                    if value.shape[1:] != template.shape[1:]:
                        raise PipelineError("Video frame shapes must match within a batch.")
                    n = value.shape[0]
                    batch[i, :n] = value
                    mask[i, :n] = True
            batch_modalities[modality], masks[modality] = batch, mask
        else:
            if any(value is not None and value.shape != template.shape for value in present):
                raise PipelineError(f"{modality} tensor shapes must match within a batch.")
            batch = template.new_zeros((len(samples), *template.shape))
            for i, value in enumerate(present):
                if value is not None:
                    batch[i] = value
            batch_modalities[modality] = batch

    labels = [sample.label for sample in samples]
    if all(isinstance(label, int) and not isinstance(label, bool) for label in labels):
        label_batch: Any = torch.tensor(labels, dtype=torch.long)
    else:
        label_batch = labels
    return {
        "modalities": batch_modalities,
        "masks": masks,
        "modality_presence": presence,
        "sample_ids": [sample.sample_id for sample in samples],
        "labels": label_batch,
        "dataset_name": samples[0].dataset_name,
        "task_name": samples[0].task_name,
        "group_ids": [sample.group_id for sample in samples],
        "splits": [sample.split for sample in samples],
        "sources": [sample.source for sample in samples],
        "metadata": [sample.metadata for sample in samples],
        "preprocessing": [sample.preprocessing for sample in samples],
    }


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy in each worker from PyTorch's deterministic seed."""
    import random

    import numpy as np

    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


@dataclass(frozen=True)
class MultimodalCollator:
    """Pickle-safe collator callable for Windows DataLoader workers."""

    pad_token_id: int = 0
    missing_policy: str = "allow"

    def __call__(self, batch: list[PipelineSample]) -> dict[str, Any]:
        return multimodal_collate(
            batch,
            pad_token_id=self.pad_token_id,
            missing_policy=self.missing_policy,
        )


class UnifiedDataPipeline:
    """Configuration-driven bridge from Phase 05 samples to PyTorch batches."""

    def __init__(
        self,
        config: PipelineConfig | dict[str, Any],
        *,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.config = config if isinstance(config, PipelineConfig) else PipelineConfig.from_dict(config)
        self.tokenizer = tokenizer if tokenizer is not None else DeterministicTokenizer(
            self.config.tokenizer_vocab_size, self.config.text_lowercase
        )

    @classmethod
    def from_yaml(cls, path: str | Path, *, tokenizer: Tokenizer | None = None):
        config_path = Path(path)
        try:
            data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ConfigError(f"Cannot read pipeline config '{config_path}': {exc}") from exc
        if isinstance(data, dict) and "pipeline" in data:
            data = data["pipeline"]
        return cls(data, tokenizer=tokenizer)

    def build_dataset(
        self,
        samples: list[MultimodalSample | PipelineSample],
        *,
        root_dir: str | Path | None = None,
    ) -> MultimodalDataset:
        if not samples:
            raise PipelineError("Cannot build a dataset from an empty sample list.")
        root_dir = root_dir or self.config.root_dir
        if root_dir is None:
            if not all(isinstance(sample, PipelineSample) for sample in samples):
                raise PipelineError("root_dir must be supplied or set in the pipeline config.")
            root_dir = "."
        return MultimodalDataset(
            samples, root_dir=root_dir, config=self.config, tokenizer=self.tokenizer
        )

    def build_dataloader(
        self,
        samples: list[MultimodalSample | PipelineSample] | BenchmarkLoadResult,
        *,
        root_dir: str | Path | None = None,
        split: str = "train",
        batch_size: int | None = None,
        shuffle: bool | None = None,
    ) -> DataLoader:
        if isinstance(samples, BenchmarkLoadResult):
            result = samples
            if self.config.dataset_name is not None and result.dataset_name != self.config.dataset_name:
                raise PipelineError(
                    f"Benchmark {result.dataset_name!r} does not match configured "
                    f"dataset {self.config.dataset_name!r}."
                )
            root_dir = result.root_dir
            selected = result.splits.get(split)
            if selected is None:
                raise PipelineError(f"Benchmark result has no split {split!r}.")
            samples = selected
        if root_dir is None:
            root_dir = self.config.root_dir
        if root_dir is None:
            if not all(isinstance(sample, PipelineSample) for sample in samples):
                raise PipelineError("root_dir is required or must be set in the pipeline config.")
            root_dir = "."
        dataset = self.build_dataset(samples, root_dir=root_dir)
        actual_batch_size = self.config.batch_size if batch_size is None else batch_size
        actual_shuffle = self.config.shuffle if shuffle is None else shuffle
        if isinstance(actual_batch_size, bool) or not isinstance(actual_batch_size, int) or actual_batch_size <= 0:
            raise PipelineError("batch_size must be a positive integer.")
        if not isinstance(actual_shuffle, bool):
            raise PipelineError("shuffle must be a boolean.")
        generator = torch.Generator().manual_seed(self.config.seed)
        return DataLoader(
            dataset,
            batch_size=actual_batch_size,
            shuffle=actual_shuffle,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            drop_last=self.config.drop_last,
            collate_fn=MultimodalCollator(
                pad_token_id=self.config.pad_token_id,
                missing_policy=self.config.missing_modality_policy,
            ),
            generator=generator,
            worker_init_fn=_seed_worker,
        )
