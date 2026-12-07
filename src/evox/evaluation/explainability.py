"""Explainable AI and model interpretability utilities for EVOX-AI."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _resolve_target(logits: torch.Tensor, target_class: int | None) -> tuple[int, float]:
    probs = torch.softmax(logits, dim=-1)
    pred = int(probs.argmax(dim=-1).item()) if target_class is None else int(target_class)
    conf = float(probs[0, pred].item())
    return pred, conf


def grad_cam(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute Grad-CAM heatmap in [0, 1] for a 4D image tensor (1, C, H, W)."""
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError("input_tensor must have shape (1, C, H, W).")
    if not torch.isfinite(input_tensor).all():
        raise ValueError("input_tensor contains non-finite values.")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_m: nn.Module, _gin: Any, gout: tuple[torch.Tensor, ...]) -> None:
        gradients.append(gout[0].detach())

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = model(x)
        pred, conf = _resolve_target(logits, target_class)
        model.zero_grad(set_to_none=True)
        logits[0, pred].backward()
    finally:
        h_f.remove()
        h_b.remove()

    act = activations[0]
    grad = gradients[0]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().cpu().numpy()
    cam_max = float(cam_np.max())
    if cam_max > 0:
        cam_np = cam_np / cam_max
    return cam_np.astype(np.float32), pred, conf


def grad_cam_plus_plus(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute Grad-CAM++ heatmap in [0, 1] for a 4D image tensor (1, C, H, W)."""
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError("input_tensor must have shape (1, C, H, W).")
    if not torch.isfinite(input_tensor).all():
        raise ValueError("input_tensor contains non-finite values.")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_m: nn.Module, _gin: Any, gout: tuple[torch.Tensor, ...]) -> None:
        gradients.append(gout[0].detach())

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = model(x)
        pred, conf = _resolve_target(logits, target_class)
        model.zero_grad(set_to_none=True)
        logits[0, pred].backward()
    finally:
        h_f.remove()
        h_b.remove()

    act = activations[0]
    grad = gradients[0]
    grad2 = grad.pow(2)
    grad3 = grad.pow(3)
    denom = 2.0 * grad2 + (act * grad3).sum(dim=(2, 3), keepdim=True) + 1e-8
    alpha = grad2 / denom
    weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().cpu().numpy()
    cam_max = float(cam_np.max())
    if cam_max > 0:
        cam_np = cam_np / cam_max
    return cam_np.astype(np.float32), pred, conf


def integrated_gradients(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    steps: int = 16,
    baseline: torch.Tensor | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute Integrated Gradients attribution map for any tensor (1, ...)."""
    if input_tensor.shape[0] != 1:
        raise ValueError("input_tensor batch size must be 1.")
    if not torch.isfinite(input_tensor).all():
        raise ValueError("input_tensor contains non-finite values.")

    model.eval()
    base = torch.zeros_like(input_tensor) if baseline is None else baseline.to(input_tensor.device)
    with torch.no_grad():
        logits0 = model(input_tensor)
        pred, conf = _resolve_target(logits0, target_class)

    total_grad = torch.zeros_like(input_tensor)
    for step in range(1, steps + 1):
        alpha = step / float(steps)
        interp = (base + alpha * (input_tensor - base)).detach().requires_grad_(True)
        logits = model(interp)
        model.zero_grad(set_to_none=True)
        logits[0, pred].backward()
        total_grad += interp.grad.detach()

    avg_grad = total_grad / float(steps)
    ig = ((input_tensor - base) * avg_grad).squeeze(0).cpu().numpy()
    return ig.astype(np.float32), pred, conf


def overlay_heatmap(
    image_rgb_uint8: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] 2D heatmap onto an (H, W, 3) uint8 RGB image."""
    h_clipped = np.clip(heatmap_01, 0.0, 1.0)
    heat_rgb = np.zeros_like(image_rgb_uint8, dtype=np.float32)
    heat_rgb[..., 0] = h_clipped * 255.0
    heat_rgb[..., 1] = (1.0 - np.abs(h_clipped - 0.5) * 2.0).clip(0.0, 1.0) * 255.0
    heat_rgb[..., 2] = (1.0 - h_clipped) * 255.0
    blended = (1.0 - alpha) * image_rgb_uint8.astype(np.float32) + alpha * heat_rgb
    return np.clip(blended, 0, 255).astype(np.uint8)


def token_leave_one_out_attribution(
    predict_fn: Callable[[str], tuple[int, float, np.ndarray]],
    text: str,
    target_class: int | None = None,
) -> dict[str, Any]:
    """Perturbation-based token attribution returning positive/negative contributions."""
    tokens = [t for t in text.strip().split() if t]
    if not tokens:
        raise ValueError("Input text must contain at least one token.")
    pred_cls, base_conf, base_probs = predict_fn(text)
    tgt = pred_cls if target_class is None else int(target_class)
    base_score = float(base_probs[tgt])

    scores: list[float] = []
    for idx in range(len(tokens)):
        masked_text = " ".join(t for j, t in enumerate(tokens) if j != idx) or "[EMPTY]"
        _, _, pert_probs = predict_fn(masked_text)
        scores.append(float(base_score - float(pert_probs[tgt])))

    return {
        "tokens": tokens,
        "scores": scores,
        "predicted_class": pred_cls,
        "base_confidence": base_conf,
    }


def audio_spectrogram_attribution(
    model: nn.Module,
    spec_tensor: torch.Tensor,
    target_class: int | None = None,
    steps: int = 16,
) -> dict[str, Any]:
    """Compute Integrated Gradients over a log-Mel spectrogram and aggregate time importance."""
    ig, pred, conf = integrated_gradients(model, spec_tensor, target_class=target_class, steps=steps)
    # ig shape: (1, n_mels, T) or (n_mels, T)
    abs_ig = np.abs(ig).squeeze()
    time_imp = abs_ig.mean(axis=0)
    t_max = float(time_imp.max())
    if t_max > 0:
        time_imp = time_imp / t_max
    return {
        "attribution_map": ig,
        "time_importance": time_imp.astype(np.float32).tolist(),
        "predicted_class": pred,
        "confidence": conf,
    }


def video_frame_attribution(
    model: nn.Module,
    video_tensor: torch.Tensor,
    target_class: int | None = None,
) -> dict[str, Any]:
    """Compute gradient-based frame-level importance for (1, T, C, H, W) video tensor."""
    if video_tensor.ndim != 5 or video_tensor.shape[0] != 1:
        raise ValueError("video_tensor must have shape (1, T, C, H, W).")
    if not torch.isfinite(video_tensor).all():
        raise ValueError("video_tensor contains non-finite values.")

    model.eval()
    x = video_tensor.clone().detach().requires_grad_(True)
    logits = model(x)
    pred, conf = _resolve_target(logits, target_class)
    model.zero_grad(set_to_none=True)
    logits[0, pred].backward()

    grad = x.grad.detach().abs().squeeze(0)  # (T, C, H, W)
    frame_scores = grad.sum(dim=(1, 2, 3)).cpu().numpy()
    total = float(frame_scores.sum())
    if total > 0:
        frame_scores = frame_scores / total
    top_frames = np.argsort(-frame_scores).tolist()
    return {
        "frame_scores": frame_scores.astype(np.float32).tolist(),
        "top_frames": top_frames,
        "predicted_class": pred,
        "confidence": conf,
    }


def multimodal_modality_attribution(
    engine: nn.Module,
    features_by_modality: Mapping[str, torch.Tensor],
    target_class: int | None = None,
) -> dict[str, Any]:
    """Gradient * input sensitivity per modality for MultimodalReasoningEngine."""
    if not features_by_modality:
        raise ValueError("features_by_modality must not be empty.")
    engine.eval()
    grad_inputs = {
        m: feat.clone().detach().requires_grad_(True)
        for m, feat in features_by_modality.items()
    }
    out = engine.reason(grad_inputs)
    if "logits" not in out:
        raise ValueError("Engine must have a classification head for modality attribution.")
    logits = out["logits"]
    pred, conf = _resolve_target(logits, target_class)
    engine.zero_grad(set_to_none=True)
    logits[0, pred].backward()

    raw_scores: dict[str, float] = {}
    for m, inp in grad_inputs.items():
        raw_scores[m] = float((inp.grad.detach() * inp.detach()).abs().sum().item())
    total = sum(raw_scores.values())
    norm_scores = {
        m: (v / total if total > 0 else 1.0 / len(raw_scores))
        for m, v in raw_scores.items()
    }
    return {
        "modality_importance": norm_scores,
        "available_modalities": out["available_modalities"],
        "missing_modalities": out["missing_modalities"],
        "cross_modal_consistency": out["cross_modal_consistency"],
        "predicted_class": pred,
        "confidence": conf,
        "note": "Gradient*input sensitivity measures local feature influence, not causal proof.",
    }


def deletion_insertion_auc(
    model: nn.Module,
    input_tensor: torch.Tensor,
    heatmap_01: np.ndarray,
    target_class: int,
    steps: int = 5,
) -> dict[str, float]:
    """Compute deletion and insertion confidence drops/gains over top-attributed pixels."""
    model.eval()
    flat_attr = heatmap_01.reshape(-1)
    order = np.argsort(-flat_attr)
    n_pix = len(order)
    del_confs: list[float] = []
    ins_confs: list[float] = []

    with torch.no_grad():
        for s in range(steps + 1):
            frac = s / float(steps)
            k = int(frac * n_pix)
            mask = np.ones(n_pix, dtype=np.float32)
            if k > 0:
                mask[order[:k]] = 0.0
            mask_t = torch.from_numpy(mask.reshape(heatmap_01.shape)).to(input_tensor.device)
            del_x = input_tensor * mask_t
            ins_x = input_tensor * (1.0 - mask_t)
            del_p = float(torch.softmax(model(del_x), dim=-1)[0, target_class].item())
            ins_p = float(torch.softmax(model(ins_x), dim=-1)[0, target_class].item())
            del_confs.append(del_p)
            ins_confs.append(ins_p)

    return {
        "deletion_auc": float(np.mean(del_confs)),
        "insertion_auc": float(np.mean(ins_confs)),
    }


def explanation_stability(attr_a: np.ndarray, attr_b: np.ndarray) -> float:
    """Cosine similarity between two attribution maps."""
    a = attr_a.reshape(-1).astype(np.float32)
    b = attr_b.reshape(-1).astype(np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0
