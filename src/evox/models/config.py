"""Validated model architecture configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

MODEL_MODALITIES = ("image", "audio", "text", "video")


class ModelConfigError(ValueError):
    """Raised for invalid model configuration values."""


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelConfigError(f"{name} must be a positive integer.")
    return value


def _channels(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ModelConfigError(f"{name} must be a non-empty list of positive integers.")
    return tuple(_positive_int(channel, name) for channel in value)


def _size(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ModelConfigError(f"{name} must contain two positive integers.")
    return (_positive_int(value[0], name), _positive_int(value[1], name))


@dataclass(frozen=True)
class ModelConfig:
    """Settings controlling encoders, projections, and fusion."""

    embedding_dim: int = 128
    dropout: float = 0.1
    normalization: str = "layernorm"
    fusion: str = "concat"
    modalities: tuple[str, ...] = MODEL_MODALITIES
    image_input_channels: int = 3
    image_input_size: tuple[int, int] = (224, 224)
    image_channels: tuple[int, ...] = (32, 64, 128)
    image_feature_dim: int = 128
    audio_input_channels: int = 1
    audio_channels: tuple[int, ...] = (16, 32, 64)
    audio_feature_dim: int = 128
    text_vocab_size: int = 30_000
    text_embedding_dim: int = 128
    text_feature_dim: int = 128
    text_max_length: int = 128
    text_num_heads: int = 4
    text_num_layers: int = 2
    text_feedforward_dim: int = 256
    text_pad_token_id: int = 0
    video_input_channels: int = 3
    video_input_size: tuple[int, int] = (224, 224)
    video_channels: tuple[int, ...] = (16, 32, 64)
    video_feature_dim: int = 128

    def __post_init__(self) -> None:
        for name in (
            "embedding_dim", "image_input_channels", "image_feature_dim",
            "audio_input_channels", "audio_feature_dim", "text_vocab_size",
            "text_embedding_dim", "text_feature_dim", "text_max_length",
            "text_num_heads", "text_num_layers", "text_feedforward_dim",
            "video_input_channels", "video_feature_dim",
        ):
            _positive_int(getattr(self, name), name)
        for name, channels in (
            ("image_channels", self.image_channels),
            ("audio_channels", self.audio_channels),
            ("video_channels", self.video_channels),
        ):
            if not isinstance(channels, (tuple, list)) or not channels or any(
                isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in channels
            ):
                raise ModelConfigError(f"{name} must contain positive integers.")
        for name, size in (("image_input_size", self.image_input_size), ("video_input_size", self.video_input_size)):
            if not isinstance(size, (tuple, list)) or len(size) != 2 or any(
                isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in size
            ):
                raise ModelConfigError(f"{name} must contain two positive integers.")
        if self.text_embedding_dim % self.text_num_heads:
            raise ModelConfigError("text_embedding_dim must be divisible by text_num_heads.")
        if (
            isinstance(self.text_pad_token_id, bool)
            or not isinstance(self.text_pad_token_id, int)
            or not 0 <= self.text_pad_token_id < self.text_vocab_size
        ):
            raise ModelConfigError("text_pad_token_id must be within [0,text_vocab_size).")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)) or not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ModelConfigError("dropout must be a finite number in [0,1).")
        if self.normalization not in ("layernorm", "none"):
            raise ModelConfigError("normalization must be 'layernorm' or 'none'.")
        if self.normalization == "layernorm" and self.embedding_dim < 2:
            raise ModelConfigError("embedding_dim must be at least 2 when LayerNorm is enabled.")
        if self.text_embedding_dim < 2:
            raise ModelConfigError("text.embedding_dim must be at least 2 for Transformer normalization.")
        if self.fusion not in ("concat", "masked_mean"):
            raise ModelConfigError("fusion must be 'concat' or 'masked_mean'.")
        if (
            not isinstance(self.modalities, (tuple, list))
            or not self.modalities
            or any(not isinstance(m, str) or m not in MODEL_MODALITIES for m in self.modalities)
            or len(set(self.modalities)) != len(self.modalities)
        ):
            raise ModelConfigError(f"modalities must be a non-empty unique subset of {MODEL_MODALITIES}.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        if not isinstance(raw, dict):
            raise ModelConfigError("Model configuration must be a mapping.")
        if "model" in raw:
            raw = raw["model"]
            if not isinstance(raw, dict):
                raise ModelConfigError("model must be a mapping.")
        sections = {name: raw.get(name, {}) for name in ("image", "audio", "text", "video", "fusion")}
        for name, section in sections.items():
            if not isinstance(section, dict):
                raise ModelConfigError(f"{name} configuration must be a mapping.")
        image, audio, text, video, fusion = (sections[name] for name in ("image", "audio", "text", "video", "fusion"))
        modalities = raw.get("modalities", list(MODEL_MODALITIES))
        if not isinstance(modalities, (list, tuple)) or not modalities or any(
            not isinstance(m, str) for m in modalities
        ):
            raise ModelConfigError("modalities must be a non-empty list of modality names.")

        dropout = raw.get("dropout", 0.1)
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(dropout):
            raise ModelConfigError("dropout must be a finite number in [0,1).")
        return cls(
            embedding_dim=_positive_int(raw.get("embedding_dim", 128), "embedding_dim"),
            dropout=float(dropout),
            normalization=raw.get("normalization", "layernorm"),
            fusion=fusion.get("strategy", raw.get("fusion_strategy", "concat")),
            modalities=tuple(modalities),
            image_input_channels=_positive_int(image.get("input_channels", 3), "image.input_channels"),
            image_input_size=_size(image.get("input_size", [224, 224]), "image.input_size"),
            image_channels=_channels(image.get("channels", [32, 64, 128]), "image.channels"),
            image_feature_dim=_positive_int(image.get("feature_dim", 128), "image.feature_dim"),
            audio_input_channels=_positive_int(audio.get("input_channels", 1), "audio.input_channels"),
            audio_channels=_channels(audio.get("channels", [16, 32, 64]), "audio.channels"),
            audio_feature_dim=_positive_int(audio.get("feature_dim", 128), "audio.feature_dim"),
            text_vocab_size=_positive_int(text.get("vocab_size", 30_000), "text.vocab_size"),
            text_embedding_dim=_positive_int(text.get("embedding_dim", 128), "text.embedding_dim"),
            text_feature_dim=_positive_int(text.get("feature_dim", 128), "text.feature_dim"),
            text_max_length=_positive_int(text.get("max_length", 128), "text.max_length"),
            text_num_heads=_positive_int(text.get("num_heads", 4), "text.num_heads"),
            text_num_layers=_positive_int(text.get("num_layers", 2), "text.num_layers"),
            text_feedforward_dim=_positive_int(text.get("feedforward_dim", 256), "text.feedforward_dim"),
            text_pad_token_id=text.get("pad_token_id", 0),
            video_input_channels=_positive_int(video.get("input_channels", 3), "video.input_channels"),
            video_input_size=_size(video.get("input_size", [224, 224]), "video.input_size"),
            video_channels=_channels(video.get("channels", [16, 32, 64]), "video.channels"),
            video_feature_dim=_positive_int(video.get("feature_dim", 128), "video.feature_dim"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        config_path = Path(path)
        try:
            data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ModelConfigError(f"Cannot read model config '{config_path}': {exc}") from exc
        return cls.from_dict(data)
