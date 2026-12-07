"""Modular backend helpers for the EVOX-AI Streamlit application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from evox import EVOX, EVOXPrediction
from evox.utils.device import get_device_info


def load_json_safe(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def preprocess_image_file(file_obj: Any, size: tuple[int, int] = (64, 64)) -> torch.Tensor:
    with Image.open(file_obj) as img:
        rgb = img.convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def preprocess_text_input(text: str, max_length: int = 32, vocab_size: int = 5000) -> tuple[torch.Tensor, torch.Tensor]:
    if not text or not text.strip():
        raise ValueError("Text input must be non-empty.")
    ids = [abs(hash(w)) % (vocab_size - 1) + 1 for w in text.lower().split()[:max_length]]
    pad_len = max_length - len(ids)
    toks = torch.tensor([ids + [0] * pad_len], dtype=torch.long)
    mask = torch.tensor([[True] * len(ids) + [False] * pad_len], dtype=torch.bool)
    return toks, mask


def run_evox_inference(
    model: EVOX,
    *,
    image: torch.Tensor | None = None,
    text_str: str | None = None,
    audio: torch.Tensor | None = None,
    video: torch.Tensor | None = None,
) -> EVOXPrediction:
    toks, mask = (None, None)
    if text_str is not None and text_str.strip():
        toks, mask = preprocess_text_input(text_str)
    return model.predict(image=image, text=toks, text_mask=mask, audio=audio, video=video)


def get_system_status() -> dict[str, Any]:
    info = get_device_info()
    try:
        import cv2  # noqa: F401
        cv2_ok = True
    except ImportError:
        cv2_ok = False
    return {
        "device": info["device"],
        "device_name": info["device_name"],
        "cuda_available": info["cuda_available"],
        "cv2_available": cv2_ok,
    }
