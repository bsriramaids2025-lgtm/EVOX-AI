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
from evox.vision import ImageClassificationPrediction, preprocess_image, predict_cifar10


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
        "text_checkpoint_available": Path("experiments/phase25_1/ag_news_text.pt").is_file(),
        "audio_checkpoint_available": Path("experiments/phase28/speech_commands_audio.pt").is_file(),
        "image_checkpoint_available": Path("src/evox/assets/cifar10_classifier_phase27.pt").is_file()
        or Path("src/evox/assets/cifar10_classifier.pt").is_file(),
        "image_calibration_available": Path("src/evox/assets/cifar10_calibration_phase27.json").is_file(),
    }


def predict_evox_image(model: EVOX, file_obj: Any) -> ImageClassificationPrediction:
    """Run the trained CIFAR-10 classifier attached to the EVOX core instance."""
    return model.predict_image(preprocess_image(file_obj))


def predict_ag_news_text(
    text: str,
    ckpt_path: str | Path = "experiments/phase25_1/ag_news_text.pt",
    vocab_path: str | Path = "experiments/phase25_1/ag_news_vocab.json",
) -> dict[str, Any]:
    """Run real AG News text classification using the trained Phase 25.1 checkpoint."""
    import time
    from torch import nn
    from evox.encoders.text import AdvancedTextEncoder, AdvancedVocabTokenizer

    if not text or not text.strip():
        raise ValueError("Text input must be non-empty.")

    ckpt_file = Path(ckpt_path)
    vocab_file = Path(vocab_path)
    if not ckpt_file.is_file() or not vocab_file.is_file():
        raise FileNotFoundError("Trained AG News checkpoint or vocabulary not found.")

    t0 = time.perf_counter()
    tok = AdvancedVocabTokenizer.load_vocab(str(vocab_file))
    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    enc = AdvancedTextEncoder(
        vocab_size=int(state["vocab_size"]),
        embedding_dim=64,
        feature_dim=64,
        max_length=64,
        num_heads=4,
        num_layers=2,
        feedforward_dim=128,
        pooling="mean",
    )
    head = nn.Linear(64, 4)
    enc.load_state_dict(state["encoder"])
    head.load_state_dict(state["head"])
    enc.eval()
    head.eval()

    ids, mask = tok.encode_batch([text], max_length=64)
    with torch.no_grad():
        probs = torch.softmax(head(enc(ids, mask)), dim=-1)[0]
        conf, pred_idx = probs.max(dim=-1)

    labels = state.get("labels", ["World", "Sports", "Business", "Sci/Tech"])
    return {
        "label": str(labels[int(pred_idx.item())]),
        "class_id": int(pred_idx.item()),
        "confidence": float(conf.item()),
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "checkpoint_loaded": True,
    }


def predict_ucf101_video(
    video_path: str | Path,
    *,
    ckpt_path: str | Path = "experiments/phase29/ucf101_video.pt",
    num_frames: int = 8,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run UCF101 video action recognition when OpenCV and a trained checkpoint exist."""
    import time
    from torch import nn
    from evox.data.loaders.video import load_video_frames
    from evox.encoders.image import ImageEncoder
    from evox.encoders.video import TemporalTransformerVideoEncoder

    ckpt_file = Path(ckpt_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError("Trained UCF101 video checkpoint not found.")

    t0 = time.perf_counter()
    clip = load_video_frames(video_path, num_frames=num_frames)
    frames = clip.frames.float() / 255.0
    frames = nn.functional.interpolate(frames, size=(64, 64), mode="bilinear", align_corners=False)
    mask = torch.ones((1, frames.shape[0]), dtype=torch.bool)

    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    labels = list(state["labels"])
    frame_enc = ImageEncoder(input_size=(64, 64), channels=(16, 32), feature_dim=64, use_batchnorm=True)
    vid_enc = TemporalTransformerVideoEncoder(frame_enc, feature_dim=64, max_frames=num_frames)
    head = nn.Linear(64, len(labels))
    vid_enc.load_state_dict(state["encoder"])
    head.load_state_dict(state["head"])
    vid_enc.eval()
    head.eval()

    with torch.no_grad():
        probs = torch.softmax(head(vid_enc(frames.unsqueeze(0), mask)), dim=-1)[0]
        k = min(top_k, len(labels))
        confs, idxs = torch.topk(probs, k=k)

    top_preds = [{"label": labels[int(i)], "confidence": float(c)} for c, i in zip(confs.tolist(), idxs.tolist())]
    return {
        "label": top_preds[0]["label"],
        "confidence": top_preds[0]["confidence"],
        "top_k": top_preds,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "checkpoint_loaded": True,
    }


def predict_speech_commands_audio(
    audio_path: str | Path,
    *,
    ckpt_path: str | Path = "experiments/phase28/speech_commands_audio.pt",
    top_k: int = 3,
) -> dict[str, Any]:
    """Run real Speech Commands audio classification using the Phase 28 checkpoint."""
    import time
    from torch import nn
    from evox.data.loaders.audio import load_audio
    from evox.encoders.audio import MultiScaleResNetAudioEncoder

    ckpt_file = Path(ckpt_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError("Trained Speech Commands checkpoint not found.")

    t0 = time.perf_counter()
    wav, _ = load_audio(audio_path, target_sample_rate=16000)
    if wav.abs().max().item() < 1e-6:
        raise ValueError("Audio input is silent (zero energy).")
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if wav.shape[1] < 16000:
        wav = nn.functional.pad(wav, (0, 16000 - wav.shape[1]))
    else:
        wav = wav[:, :16000]

    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    labels = list(state["labels"])
    enc = MultiScaleResNetAudioEncoder(sample_rate=16000, n_mels=64, channels=(16, 32, 64), feature_dim=64)
    head = nn.Linear(64, len(labels))
    enc.load_state_dict(state["encoder"])
    head.load_state_dict(state["head"])
    enc.eval()
    head.eval()

    with torch.no_grad():
        probs = torch.softmax(head(enc(wav.unsqueeze(0))), dim=-1)[0]
        k = min(top_k, len(labels))
        confs, idxs = torch.topk(probs, k=k)

    top_preds = [{"label": labels[int(i)], "confidence": float(c)} for c, i in zip(confs.tolist(), idxs.tolist())]
    return {
        "label": top_preds[0]["label"],
        "confidence": top_preds[0]["confidence"],
        "top_k": top_preds,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "checkpoint_loaded": True,
    }


def predict_ucf101_video(
    video_path: str | Path,
    *,
    ckpt_path: str | Path = "experiments/phase29/ucf101_video.pt",
    num_frames: int = 8,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run UCF101 video action recognition when OpenCV and a trained checkpoint exist."""
    import time
    from torch import nn
    from evox.data.loaders.video import load_video_frames
    from evox.encoders.image import ImageEncoder
    from evox.encoders.video import TemporalTransformerVideoEncoder

    ckpt_file = Path(ckpt_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError("Trained UCF101 video checkpoint not found.")

    t0 = time.perf_counter()
    clip = load_video_frames(video_path, num_frames=num_frames)
    frames = clip.frames.float() / 255.0
    frames = nn.functional.interpolate(frames, size=(64, 64), mode="bilinear", align_corners=False)
    mask = torch.ones((1, frames.shape[0]), dtype=torch.bool)

    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    labels = list(state["labels"])
    frame_enc = ImageEncoder(input_size=(64, 64), channels=(16, 32), feature_dim=64, use_batchnorm=True)
    vid_enc = TemporalTransformerVideoEncoder(frame_enc, feature_dim=64, max_frames=num_frames)
    head = nn.Linear(64, len(labels))
    vid_enc.load_state_dict(state["encoder"])
    head.load_state_dict(state["head"])
    vid_enc.eval()
    head.eval()

    with torch.no_grad():
        probs = torch.softmax(head(vid_enc(frames.unsqueeze(0), mask)), dim=-1)[0]
        k = min(top_k, len(labels))
        confs, idxs = torch.topk(probs, k=k)

    top_preds = [{"label": labels[int(i)], "confidence": float(c)} for c, i in zip(confs.tolist(), idxs.tolist())]
    return {
        "label": top_preds[0]["label"],
        "confidence": top_preds[0]["confidence"],
        "top_k": top_preds,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "checkpoint_loaded": True,
    }
