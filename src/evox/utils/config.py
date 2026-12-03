"""Centralized YAML configuration loading and validation for EVOX-AI."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REQUIRED_TOP_LEVEL_KEYS = ("project", "device", "logging", "paths", "experiment", "modalities")
VALID_DEVICE_PREFERENCES = ("auto", "cpu", "cuda")
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
EXPECTED_MODALITIES = ("image", "audio", "text", "video")


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed, or invalid."""


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override values into a copy of base."""
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate required sections and field values in an EVOX-AI configuration.

    Args:
        config: Parsed configuration dictionary.

    Returns:
        The validated configuration dictionary.

    Raises:
        ConfigError: If required keys are missing or values are invalid.
    """
    if not isinstance(config, dict):
        raise ConfigError("Configuration root must be a YAML mapping.")

    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in config or not isinstance(config[key], dict):
            raise ConfigError(f"Missing or invalid required section: '{key}'.")

    project = config["project"]
    if not isinstance(project.get("name"), str) or not project["name"].strip():
        raise ConfigError("'project.name' must be a non-empty string.")
    seed = project.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError("'project.seed' must be a non-negative integer.")
    if not isinstance(project.get("deterministic", False), bool):
        raise ConfigError("'project.deterministic' must be a boolean.")

    device_pref = config["device"].get("preference")
    if device_pref not in VALID_DEVICE_PREFERENCES:
        raise ConfigError(
            f"'device.preference' must be one of {VALID_DEVICE_PREFERENCES}, got {device_pref!r}."
        )

    log_level = config["logging"].get("level")
    if not isinstance(log_level, str) or log_level.upper() not in VALID_LOG_LEVELS:
        raise ConfigError(
            f"'logging.level' must be one of {VALID_LOG_LEVELS}, got {log_level!r}."
        )

    for modality in EXPECTED_MODALITIES:
        mod_cfg = config["modalities"].get(modality)
        if not isinstance(mod_cfg, dict):
            raise ConfigError(f"Missing modality configuration: 'modalities.{modality}'.")
        emb_dim = mod_cfg.get("embedding_dim")
        if not isinstance(emb_dim, int) or isinstance(emb_dim, bool) or emb_dim <= 0:
            raise ConfigError(
                f"'modalities.{modality}.embedding_dim' must be a positive integer."
            )

    return config


def load_config(
    config_path: str | Path = Path("configs/default.yaml"),
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load, optionally override, and validate an EVOX-AI YAML configuration.

    Args:
        config_path: Path to the YAML configuration file.
        overrides: Optional nested dictionary of values to override.

    Returns:
        Validated configuration dictionary.

    Raises:
        ConfigError: If the file is missing, unreadable, malformed YAML, or invalid.
    """
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in configuration file '{path}': {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Failed to read configuration file '{path}': {exc}") from exc

    if parsed is None:
        raise ConfigError(f"Configuration file '{path}' is empty.")

    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ConfigError("Configuration overrides must be a dictionary.")
        parsed = _deep_merge(parsed, overrides)

    return validate_config(parsed)
