"""Atomic checkpoint persistence with immutable epoch snapshots."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn


CHECKPOINT_VERSION = 1


class CheckpointError(RuntimeError):
    """Raised for missing, corrupt, or incompatible checkpoint data."""


class CheckpointManager:
    """Store immutable epoch files and atomic ``latest``/``best`` pointers.

    Epoch files are never replaced. Pointer manifests may advance, but always
    refer to a complete immutable checkpoint, so interrupted writes do not
    destroy the last useful model state.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save_training_state(self, state: dict[str, Any], *, is_best: bool = False) -> Path:
        if not isinstance(state, dict) or state.get("kind") != "training":
            raise CheckpointError("Training checkpoint state must have kind='training'.")
        epoch = state.get("epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise CheckpointError("Checkpoint epoch must be a positive integer.")
        required = ("model_state_dict", "optimizer_state_dict", "training_config", "history", "rng_state")
        if any(key not in state for key in required):
            raise CheckpointError(f"Training checkpoint is missing required fields: {required}.")
        payload = {**state, "checkpoint_version": CHECKPOINT_VERSION}
        destination = self.directory / f"epoch_{epoch:06d}.pt"
        if destination.exists():
            raise FileExistsError(f"Checkpoint already exists and will not be overwritten: {destination}")
        temp_path = self._temporary_path(".pt")
        try:
            torch.save(payload, temp_path)
            if destination.exists():
                raise FileExistsError(f"Checkpoint already exists and will not be overwritten: {destination}")
            os.rename(temp_path, destination)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        self._write_pointer("latest", destination, epoch, state.get("best_validation_metric"))
        if is_best:
            self._write_pointer("best", destination, epoch, state.get("best_validation_metric"))
        return destination

    def _temporary_path(self, suffix: str) -> Path:
        handle, name = tempfile.mkstemp(prefix=".checkpoint_", suffix=suffix, dir=self.directory)
        os.close(handle)
        return Path(name)

    def _write_pointer(self, name: str, checkpoint: Path, epoch: int, best_metric: float | None) -> None:
        pointer = self.directory / f"{name}.json"
        temp_path = self._temporary_path(".json")
        try:
            with temp_path.open("w", encoding="utf-8") as stream:
                json.dump(
                    {
                        "checkpoint_file": checkpoint.name,
                        "epoch": epoch,
                        "best_validation_metric": best_metric,
                        "checkpoint_version": CHECKPOINT_VERSION,
                    },
                    stream,
                    indent=2,
                    sort_keys=True,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, pointer)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    def resolve(self, reference: str | Path = "latest") -> Path:
        value = str(reference)
        if value in ("latest", "best"):
            pointer = self.directory / f"{value}.json"
            if not pointer.is_file():
                raise FileNotFoundError(f"No {value} checkpoint pointer in '{self.directory}'.")
            try:
                data = json.loads(pointer.read_text(encoding="utf-8"))
                filename = data["checkpoint_file"]
            except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
                raise CheckpointError(f"Invalid checkpoint pointer '{pointer}': {exc}") from exc
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise CheckpointError(f"Unsafe checkpoint path in pointer '{pointer}'.")
            path = self.directory / filename
        else:
            path = Path(reference)
            if not path.is_absolute():
                path = self.directory / path
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: '{path}'.")
        return path

    def load(self, reference: str | Path = "latest") -> dict[str, Any]:
        path = self.resolve(reference)
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CheckpointError(f"Cannot load checkpoint '{path}': {exc}") from exc
        if not isinstance(state, dict):
            raise CheckpointError(f"Checkpoint '{path}' must contain a mapping.")
        if state.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise CheckpointError(f"Unsupported checkpoint version in '{path}'.")
        if state.get("kind") == "training":
            required = ("model_state_dict", "optimizer_state_dict", "training_config", "history", "rng_state")
            if any(key not in state for key in required):
                raise CheckpointError(f"Training checkpoint '{path}' is incomplete.")
        elif state.get("kind") == "model_only":
            if not isinstance(state.get("model_state_dict"), Mapping):
                raise CheckpointError(f"Model-only checkpoint '{path}' has no model_state_dict.")
        else:
            raise CheckpointError(f"Unknown checkpoint kind in '{path}'.")
        return state

    def save_model_only(
        self,
        model: nn.Module,
        destination: str | Path,
        *,
        overwrite: bool = False,
    ) -> Path:
        path = Path(destination)
        if not path.is_absolute():
            path = self.directory / path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not overwrite:
            raise FileExistsError(f"Model checkpoint exists; pass overwrite=True to replace it: {path}")
        handle, temp_name = tempfile.mkstemp(prefix=".model_", suffix=".pt", dir=path.parent)
        os.close(handle)
        temp_path = Path(temp_name)
        try:
            torch.save(
                {
                    "checkpoint_version": CHECKPOINT_VERSION,
                    "kind": "model_only",
                    "model_state_dict": model.state_dict(),
                },
                temp_path,
            )
            if path.exists() and not overwrite:
                raise FileExistsError(f"Model checkpoint exists; refusing to replace it: {path}")
            os.replace(temp_path, path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        return path

    def load_model(self, model: nn.Module, reference: str | Path = "best", *, strict: bool = True) -> None:
        state = self.load(reference)
        try:
            model.load_state_dict(state["model_state_dict"], strict=strict)
        except (RuntimeError, KeyError, TypeError) as exc:
            raise CheckpointError(f"Checkpoint weights are incompatible with the model: {exc}") from exc
