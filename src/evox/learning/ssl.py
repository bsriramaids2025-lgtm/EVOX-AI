"""Self-supervised representation learning (SSL) for EVOX-AI modalities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch.nn import functional as F

from evox.evaluation.metrics import compute_classification_metrics
from evox.utils.reproducibility import set_seed


class SSLProjectionHead(nn.Module):
    """Two-layer MLP projection head for contrastive SSL."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """Normalized temperature-scaled cross-entropy (SimCLR) contrastive loss."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if z1.shape != z2.shape or z1.ndim != 2 or z1.shape[0] < 2:
        raise ValueError("z1 and z2 must have identical shape (B, D) with B >= 2")

    z1 = F.normalize(z1, p=2, dim=-1)
    z2 = F.normalize(z2, p=2, dim=-1)
    b = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = torch.matmul(z, z.T) / temperature
    mask = torch.eye(2 * b, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))

    pos_idx = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(z.device)
    return F.cross_entropy(sim, pos_idx)


def augment_image_views(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate two semantic-preserving augmented views for image batch (B, C, H, W)."""
    def _aug(t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        if torch.rand(1).item() < 0.5:
            out = torch.flip(out, dims=[-1])
        noise = 0.05 * torch.randn_like(out)
        return (out + noise).clamp(0.0, 1.0)

    return _aug(x), _aug(x)


def augment_audio_views(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate two augmented views for audio batch (B, C, T)."""
    def _aug(t: torch.Tensor) -> torch.Tensor:
        scale = 0.8 + 0.4 * torch.rand(t.shape[0], 1, 1, device=t.device)
        noise = 0.01 * torch.randn_like(t)
        return t * scale + noise

    return _aug(x), _aug(x)


def augment_video_views(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate two augmented clip views for video batch (B, F, C, H, W)."""
    def _aug(t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        if torch.rand(1).item() < 0.5:
            out = torch.flip(out, dims=[-1])
        return (out + 0.03 * torch.randn_like(out)).clamp(0.0, 1.0)

    return _aug(x), _aug(x)


def mask_text_tokens(
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    mask_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create masked token inputs and MLM target labels (-100 for unmasked)."""
    masked = token_ids.clone()
    labels = torch.full_like(token_ids, -100)
    rand = torch.rand(token_ids.shape, device=token_ids.device)
    to_mask = (rand < mask_prob) & attention_mask
    if not to_mask.any():
        to_mask[:, 0] = attention_mask[:, 0]
    labels[to_mask] = token_ids[to_mask]
    masked[to_mask] = mask_token_id
    return masked, labels


@dataclass(frozen=True)
class SSLConfig:
    """YAML configuration for EVOX-AI self-supervised learning."""

    seed: int = 2026
    modality: str = "image"
    method: str = "simclr"
    temperature: float = 0.5
    epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 1e-3
    projection_dim: int = 64
    checkpoint_dir: str = "experiments/phase16/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/ssl.yaml") -> "SSLConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"SSL config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(
            seed=int(raw.get("seed", 2026)),
            modality=str(raw.get("modality", "image")),
            method=str(raw.get("method", "simclr")),
            temperature=float(raw.get("temperature", 0.5)),
            epochs=int(raw.get("epochs", 5)),
            batch_size=int(raw.get("batch_size", 64)),
            learning_rate=float(raw.get("learning_rate", 1e-3)),
            projection_dim=int(raw.get("projection_dim", 64)),
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase16/checkpoints")),
        )


def linear_probe_eval(
    encoder: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    num_classes: int,
    feature_dim: int,
    epochs: int = 10,
    lr: float = 1e-2,
    seed: int = 2026,
    mask_tr: torch.Tensor | None = None,
    mask_te: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate frozen encoder representations using a linear probe."""
    set_seed(seed)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    with torch.no_grad():
        f_tr = encoder(x_tr) if mask_tr is None else encoder(x_tr, mask_tr)
        f_te = encoder(x_te) if mask_te is None else encoder(x_te, mask_te)

    probe = nn.Linear(feature_dim, num_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    for _ in range(epochs):
        opt.zero_grad()
        loss = crit(probe(f_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = probe(f_te).argmax(dim=-1).tolist()
    return compute_classification_metrics(y_te.tolist(), preds, average="macro")


def byol_loss(online_pred: torch.Tensor, target_proj: torch.Tensor) -> torch.Tensor:
    """BYOL cosine-similarity self-distillation loss (target is stop-gradient)."""
    p = F.normalize(online_pred, p=2, dim=-1)
    z = F.normalize(target_proj.detach(), p=2, dim=-1)
    return 2.0 - 2.0 * (p * z).sum(dim=-1).mean()


@dataclass(frozen=True)
class ImageRepresentationConfig:
    """YAML configuration for Phase 17 image representation learning."""

    seed: int = 2026
    encoder: str = "multiscale_resnet"
    input_size: tuple[int, int] = (32, 32)
    channels: tuple[int, ...] = (32, 64, 128)
    feature_dim: int = 128
    ssl_method: str = "simclr"
    temperature: float = 0.5
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 1e-3
    checkpoint_dir: str = "experiments/phase17/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/image_representation.yaml") -> "ImageRepresentationConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Image representation config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(
            seed=int(raw.get("seed", 2026)),
            encoder=str(raw.get("encoder", "multiscale_resnet")),
            input_size=tuple(raw.get("input_size", [32, 32])),
            channels=tuple(raw.get("channels", [32, 64, 128])),
            feature_dim=int(raw.get("feature_dim", 128)),
            ssl_method=str(raw.get("ssl_method", "simclr")),
            temperature=float(raw.get("temperature", 0.5)),
            batch_size=int(raw.get("batch_size", 64)),
            epochs=int(raw.get("epochs", 5)),
            learning_rate=float(raw.get("learning_rate", 1e-3)),
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase17/checkpoints")),
        )


@dataclass(frozen=True)
class AudioRepresentationConfig:
    """YAML configuration for Phase 18 audio representation learning."""

    seed: int = 2026
    encoder: str = "multiscale_resnet_audio"
    sample_rate: int = 16000
    n_mels: int = 64
    channels: tuple[int, ...] = (32, 64, 128)
    feature_dim: int = 128
    ssl_method: str = "simclr"
    temperature: float = 0.5
    batch_size: int = 32
    epochs: int = 5
    learning_rate: float = 1e-3
    checkpoint_dir: str = "experiments/phase18/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/audio_representation.yaml") -> "AudioRepresentationConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Audio representation config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(
            seed=int(raw.get("seed", 2026)),
            encoder=str(raw.get("encoder", "multiscale_resnet_audio")),
            sample_rate=int(raw.get("sample_rate", 16000)),
            n_mels=int(raw.get("n_mels", 64)),
            channels=tuple(raw.get("channels", [32, 64, 128])),
            feature_dim=int(raw.get("feature_dim", 128)),
            ssl_method=str(raw.get("ssl_method", "simclr")),
            temperature=float(raw.get("temperature", 0.5)),
            batch_size=int(raw.get("batch_size", 32)),
            epochs=int(raw.get("epochs", 5)),
            learning_rate=float(raw.get("learning_rate", 1e-3)),
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase18/checkpoints")),
        )


@dataclass(frozen=True)
class TextRepresentationConfig:
    """YAML configuration for Phase 19 text representation learning."""

    seed: int = 2026
    encoder: str = "advanced_transformer"
    vocab_size: int = 5000
    max_length: int = 64
    embedding_dim: int = 64
    feature_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    feedforward_dim: int = 128
    pooling: str = "cls"
    mask_prob: float = 0.15
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 2e-3
    checkpoint_dir: str = "experiments/phase19/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/text_representation.yaml") -> "TextRepresentationConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Text representation config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(
            seed=int(raw.get("seed", 2026)),
            encoder=str(raw.get("encoder", "advanced_transformer")),
            vocab_size=int(raw.get("vocab_size", 5000)),
            max_length=int(raw.get("max_length", 64)),
            embedding_dim=int(raw.get("embedding_dim", 64)),
            feature_dim=int(raw.get("feature_dim", 64)),
            num_heads=int(raw.get("num_heads", 4)),
            num_layers=int(raw.get("num_layers", 2)),
            feedforward_dim=int(raw.get("feedforward_dim", 128)),
            pooling=str(raw.get("pooling", "cls")),
            mask_prob=float(raw.get("mask_prob", 0.15)),
            batch_size=int(raw.get("batch_size", 64)),
            epochs=int(raw.get("epochs", 5)),
            learning_rate=float(raw.get("learning_rate", 2e-3)),
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase19/checkpoints")),
        )


@dataclass(frozen=True)
class VideoRepresentationConfig:
    """YAML configuration for Phase 20 video representation learning."""

    seed: int = 2026
    encoder: str = "temporal_transformer_video"
    num_frames: int = 8
    image_size: tuple[int, int] = (32, 32)
    channels: tuple[int, ...] = (16, 32)
    feature_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    ssl_method: str = "simclr"
    temperature: float = 0.5
    batch_size: int = 8
    epochs: int = 4
    learning_rate: float = 1e-3
    checkpoint_dir: str = "experiments/phase20/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/video_representation.yaml") -> "VideoRepresentationConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Video representation config not found: '{p}'.")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(
            seed=int(raw.get("seed", 2026)),
            encoder=str(raw.get("encoder", "temporal_transformer_video")),
            num_frames=int(raw.get("num_frames", 8)),
            image_size=tuple(raw.get("image_size", [32, 32])),
            channels=tuple(raw.get("channels", [16, 32])),
            feature_dim=int(raw.get("feature_dim", 64)),
            num_heads=int(raw.get("num_heads", 4)),
            num_layers=int(raw.get("num_layers", 2)),
            ssl_method=str(raw.get("ssl_method", "simclr")),
            temperature=float(raw.get("temperature", 0.5)),
            batch_size=int(raw.get("batch_size", 8)),
            epochs=int(raw.get("epochs", 4)),
            learning_rate=float(raw.get("learning_rate", 1e-3)),
            checkpoint_dir=str(raw.get("checkpoint_dir", "experiments/phase20/checkpoints")),
        )
