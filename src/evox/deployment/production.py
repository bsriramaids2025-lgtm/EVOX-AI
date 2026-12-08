"""Environment-backed settings and process-wide inference cache."""

from __future__ import annotations

import os
import hashlib
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip().rstrip("/") for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class ProductionSettings:
    environment: str = "development"
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = ()
    api_token: str | None = None
    max_upload_bytes: int = 10 * 1024 * 1024
    image_checkpoint: str = "src/evox/assets/cifar10_classifier.pt"
    image_calibration: str = "src/evox/assets/cifar10_calibration_phase37.json"
    config_path: str = "configs/evox.yaml"
    text_checkpoint: str = "experiments/phase25_1/ag_news_text.pt"
    text_vocabulary: str = "experiments/phase25_1/ag_news_vocab.json"
    audio_checkpoint: str = "experiments/phase28/speech_commands_audio.pt"
    video_checkpoint: str = "experiments/phase29/ucf101_video.pt"

    @classmethod
    def from_env(cls) -> "ProductionSettings":
        environment = os.getenv("EVOX_ENV", "development").strip().lower()
        log_level = os.getenv("EVOX_LOG_LEVEL", "INFO").strip().upper()
        max_upload = int(os.getenv("EVOX_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
        token = os.getenv("EVOX_API_TOKEN", "").strip() or None
        settings = cls(
            environment=environment,
            log_level=log_level,
            cors_origins=_csv(os.getenv("EVOX_CORS_ORIGINS", "")),
            api_token=token,
            max_upload_bytes=max_upload,
            image_checkpoint=os.getenv("EVOX_IMAGE_CHECKPOINT", "src/evox/assets/cifar10_classifier.pt"),
            image_calibration=os.getenv("EVOX_IMAGE_CALIBRATION", "src/evox/assets/cifar10_calibration_phase37.json"),
            config_path=os.getenv("EVOX_CONFIG_PATH", "configs/evox.yaml"),
            text_checkpoint=os.getenv("EVOX_TEXT_CHECKPOINT", "experiments/phase25_1/ag_news_text.pt"),
            text_vocabulary=os.getenv("EVOX_TEXT_VOCABULARY", "experiments/phase25_1/ag_news_vocab.json"),
            audio_checkpoint=os.getenv("EVOX_AUDIO_CHECKPOINT", "experiments/phase28/speech_commands_audio.pt"),
            video_checkpoint=os.getenv("EVOX_VIDEO_CHECKPOINT", "experiments/phase29/ucf101_video.pt"),
        )
        if environment not in {"development", "test", "production"}:
            raise ValueError("EVOX_ENV must be development, test, or production.")
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("EVOX_LOG_LEVEL is invalid.")
        if not 1 <= max_upload <= 100 * 1024 * 1024:
            raise ValueError("EVOX_MAX_UPLOAD_BYTES must be between 1 and 104857600.")
        if environment == "production" and not token:
            raise ValueError("EVOX_API_TOKEN is required when EVOX_ENV=production.")
        if environment == "production" and "*" in settings.cors_origins:
            raise ValueError("Wildcard CORS origins are not allowed in production.")
        return settings


_IMAGE_MODEL_LOAD_LOCK = threading.Lock()


def image_calibration_status(checkpoint: str, calibration: str) -> str:
    """Return unavailable, incompatible, or available for a checkpoint-bound artifact."""
    checkpoint_path = Path(checkpoint)
    calibration_path = Path(calibration)
    if not checkpoint_path.is_file() or not calibration_path.is_file():
        return "unavailable"
    from evox.vision import CalibrationArtifactError, load_image_calibration

    try:
        load_image_calibration(calibration_path, checkpoint_path=checkpoint_path)
    except (CalibrationArtifactError, OSError):
        return "incompatible"
    return "available"


@lru_cache(maxsize=2)
def _load_image_model(checkpoint: str, calibration: str, config_path: str, checkpoint_sha: str, calibration_sha: str):
    """Load a validated EVOX core once per resolved checkpoint pair."""
    from evox import EVOX
    import yaml

    image_checkpoint = Path(checkpoint)
    if not image_checkpoint.is_file():
        raise FileNotFoundError("Trained CIFAR-10 checkpoint is unavailable.")
    # Keep the existing EVOX core and attach the same validated trained head.
    from evox.vision import load_cifar10_checkpoint, load_image_calibration

    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"EVOX configuration is unavailable: '{config_file}'.")
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    raw = raw or {}
    model = EVOX(
        modalities=tuple(raw.get("modalities", ["image", "text"])),
        embedding_dim=int(raw.get("embedding_dim", 64)),
        num_classes=int(raw.get("num_classes", 4)),
        fusion_type=str(raw.get("fusion_type", "transformer")),
        image_size=tuple(raw.get("image_size", [64, 64])),
        vocab_size=int(raw.get("vocab_size", 5000)),
        max_length=int(raw.get("max_length", 32)),
        device="cpu",
    )
    classifier, _ = load_cifar10_checkpoint(image_checkpoint, device="cpu")
    object.__setattr__(model, "image_classifier", classifier)
    calibration_path = Path(calibration)
    if calibration_path.is_file():
        object.__setattr__(
            model, "image_calibration",
            load_image_calibration(calibration_path, checkpoint_path=image_checkpoint),
        )
    return model.eval()


def load_image_model(checkpoint: str, calibration: str, config_path: str = "configs/evox.yaml"):
    """Cache by artifact contents so replacements at a stable path reload safely."""
    def digest(path: str) -> str:
        target = Path(path)
        if not target.is_file():
            return "missing"
        hasher = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    with _IMAGE_MODEL_LOAD_LOCK:
        return _load_image_model(checkpoint, calibration, config_path, digest(checkpoint), digest(calibration))
