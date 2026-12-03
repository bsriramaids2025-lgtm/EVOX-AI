from pathlib import Path

import pytest

from evox.utils.config import ConfigError, load_config


def test_load_default_config() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg["project"]["name"] == "EVOX-AI"
    assert cfg["project"]["seed"] == 42
    assert cfg["device"]["preference"] == "auto"
    assert cfg["logging"]["level"] == "INFO"
    assert set(cfg["modalities"].keys()) == {"image", "audio", "text", "video"}


def test_config_overrides() -> None:
    cfg = load_config(
        "configs/default.yaml",
        overrides={
            "project": {"seed": 123, "deterministic": True},
            "device": {"preference": "cpu"},
        },
    )
    assert cfg["project"]["seed"] == 123
    assert cfg["project"]["deterministic"] is True
    assert cfg["device"]["preference"] == "cpu"
    assert cfg["project"]["name"] == "EVOX-AI"


def test_missing_config_raises_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_malformed_yaml_raises_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("project:\n  name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Malformed YAML"):
        load_config(bad_file)


def test_invalid_device_preference_raises_error() -> None:
    with pytest.raises(ConfigError, match="device.preference"):
        load_config("configs/default.yaml", overrides={"device": {"preference": "tpu"}})


def test_invalid_seed_raises_error() -> None:
    with pytest.raises(ConfigError, match="project.seed"):
        load_config("configs/default.yaml", overrides={"project": {"seed": -1}})
