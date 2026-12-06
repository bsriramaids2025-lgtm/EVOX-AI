"""Phase 16 self-supervised representation learning & linear probe experiments."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import AGNewsAdapter, CIFAR10Adapter, SpeechCommandsAdapter
from evox.data.loaders.audio import load_audio
from evox.encoders.audio import LogMelAudioEncoder
from evox.encoders.image import ImageEncoder
from evox.encoders.text import TextEncoder, VocabTokenizer
from evox.encoders.video import VideoEncoder
from evox.learning.ssl import (
    SSLProjectionHead,
    augment_audio_views,
    augment_image_views,
    augment_video_views,
    linear_probe_eval,
    mask_text_tokens,
    nt_xent_loss,
)
from evox.utils.reproducibility import set_seed


def run_image_ssl() -> dict:
    set_seed(2026)
    adapter = CIFAR10Adapter("data/raw/images/cifar10")
    tr_pairs = adapter.load_tensors(split="train", limit=1000, seed=2026)
    te_pairs = adapter.load_tensors(split="test", limit=500, seed=2026)

    x_tr = torch.stack([t.float() / 255.0 for _, t in tr_pairs])
    y_tr = torch.tensor([s.label for s, _ in tr_pairs], dtype=torch.long)
    x_te = torch.stack([t.float() / 255.0 for _, t in te_pairs])
    y_te = torch.tensor([s.label for s, _ in te_pairs], dtype=torch.long)

    rand_enc = ImageEncoder(input_size=(32, 32), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True)
    rand_probe = linear_probe_eval(rand_enc, x_tr, y_tr, x_te, y_te, num_classes=10, feature_dim=64, epochs=25)

    set_seed(2026)
    ssl_enc = ImageEncoder(input_size=(32, 32), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True)
    proj = SSLProjectionHead(64, 128, 64)
    opt = torch.optim.AdamW(list(ssl_enc.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_tr), batch_size=64, shuffle=True, drop_last=True)

    t0 = time.perf_counter()
    losses = []
    for _ in range(5):
        ssl_enc.train()
        proj.train()
        ep_loss = 0.0
        for (bx,) in loader:
            v1, v2 = augment_image_views(bx)
            opt.zero_grad()
            loss = nt_xent_loss(proj(ssl_enc(v1)), proj(ssl_enc(v2)), temperature=0.5)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        losses.append(ep_loss / max(1, len(loader)))
    ssl_time = time.perf_counter() - t0

    ssl_probe = linear_probe_eval(ssl_enc, x_tr, y_tr, x_te, y_te, num_classes=10, feature_dim=64, epochs=25)
    return {
        "dataset": "cifar10",
        "ssl_losses": losses,
        "ssl_seconds": ssl_time,
        "random_init_probe": rand_probe,
        "ssl_pretrained_probe": ssl_probe,
    }


def run_audio_ssl() -> dict:
    set_seed(2026)
    root = Path("data/raw/audio/speech_commands")
    adapter = SpeechCommandsAdapter(root)
    tr_s = adapter.load_samples(split="train", limit=350, seed=2026)
    te_s = adapter.load_samples(split="test", limit=175, seed=2026)

    labels = sorted({s.label for s in tr_s})
    l2i = {l: i for i, l in enumerate(labels)}

    def _load(samples):
        xs, ys = [], []
        for s in samples:
            if s.label not in l2i:
                continue
            wav, _ = load_audio(root / s.data_ref, target_sample_rate=16000)
            wav = nn.functional.pad(wav, (0, 16000 - wav.shape[1])) if wav.shape[1] < 16000 else wav[:, :16000]
            xs.append(wav)
            ys.append(l2i[s.label])
        return torch.stack(xs), torch.tensor(ys, dtype=torch.long)

    x_tr, y_tr = _load(tr_s)
    x_te, y_te = _load(te_s)

    rand_enc = LogMelAudioEncoder(channels=(16, 32, 64), feature_dim=64)
    rand_probe = linear_probe_eval(rand_enc, x_tr, y_tr, x_te, y_te, num_classes=len(labels), feature_dim=64, epochs=25)

    set_seed(2026)
    ssl_enc = LogMelAudioEncoder(channels=(16, 32, 64), feature_dim=64)
    proj = SSLProjectionHead(64, 128, 64)
    opt = torch.optim.AdamW(list(ssl_enc.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_tr), batch_size=32, shuffle=True, drop_last=True)

    t0 = time.perf_counter()
    losses = []
    for _ in range(5):
        ssl_enc.train()
        proj.train()
        ep_loss = 0.0
        for (bx,) in loader:
            v1, v2 = augment_audio_views(bx)
            opt.zero_grad()
            loss = nt_xent_loss(proj(ssl_enc(v1)), proj(ssl_enc(v2)), temperature=0.5)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        losses.append(ep_loss / max(1, len(loader)))
    ssl_time = time.perf_counter() - t0

    ssl_probe = linear_probe_eval(ssl_enc, x_tr, y_tr, x_te, y_te, num_classes=len(labels), feature_dim=64, epochs=25)
    return {
        "dataset": "speech_commands",
        "ssl_losses": losses,
        "ssl_seconds": ssl_time,
        "random_init_probe": rand_probe,
        "ssl_pretrained_probe": ssl_probe,
    }


def run_text_ssl() -> dict:
    set_seed(2026)
    adapter = AGNewsAdapter("data/raw/text/ag_news")
    tr_s = adapter.load_samples(split="train", limit=1000, seed=2026)
    te_s = adapter.load_samples(split="test", limit=500, seed=2026)

    tok = VocabTokenizer(max_vocab_size=3000, min_freq=1).fit([s.text for s in tr_s])
    mask_id = tok.vocab_size
    x_tr, m_tr = tok.encode_batch([s.text for s in tr_s], max_length=32)
    y_tr = torch.tensor([s.label for s in tr_s], dtype=torch.long)
    x_te, m_te = tok.encode_batch([s.text for s in te_s], max_length=32)
    y_te = torch.tensor([s.label for s in te_s], dtype=torch.long)

    rand_enc = TextEncoder(vocab_size=tok.vocab_size + 1, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128)
    rand_probe = linear_probe_eval(rand_enc, x_tr, y_tr, x_te, y_te, num_classes=4, feature_dim=64, epochs=25, mask_tr=m_tr, mask_te=m_te)

    set_seed(2026)
    ssl_enc = TextEncoder(vocab_size=tok.vocab_size + 1, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128)
    mlm_head = nn.Linear(64, tok.vocab_size + 1)
    opt = torch.optim.AdamW(list(ssl_enc.parameters()) + list(mlm_head.parameters()), lr=2e-3)
    loader = DataLoader(TensorDataset(x_tr, m_tr), batch_size=64, shuffle=True)

    t0 = time.perf_counter()
    losses = []
    for _ in range(4):
        ssl_enc.train()
        mlm_head.train()
        ep_loss = 0.0
        for bx, bm in loader:
            masked_x, mlm_y = mask_text_tokens(bx, bm, mask_token_id=mask_id, mask_prob=0.15)
            opt.zero_grad()
            feats = ssl_enc(masked_x, bm)
            logits = mlm_head(feats)
            # Predict masked token distribution pooled over sequence
            loss = nn.functional.cross_entropy(logits, mlm_y.max(dim=1).values.clamp(min=0))
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        losses.append(ep_loss / max(1, len(loader)))
    ssl_time = time.perf_counter() - t0

    ssl_probe = linear_probe_eval(ssl_enc, x_tr, y_tr, x_te, y_te, num_classes=4, feature_dim=64, epochs=25, mask_tr=m_tr, mask_te=m_te)
    return {
        "dataset": "ag_news",
        "ssl_losses": losses,
        "ssl_seconds": ssl_time,
        "random_init_probe": rand_probe,
        "ssl_pretrained_probe": ssl_probe,
    }


def run_video_ssl_synthetic() -> dict:
    set_seed(2026)
    frame_enc = ImageEncoder(input_size=(32, 32), channels=(8, 16), feature_dim=32, use_batchnorm=True)
    vid_enc = VideoEncoder(frame_enc, temporal_modeling=True)
    proj = SSLProjectionHead(32, 64, 32)
    opt = torch.optim.AdamW(list(vid_enc.parameters()) + list(proj.parameters()), lr=1e-3)
    clips = torch.rand(8, 4, 3, 32, 32)
    mask = torch.ones(8, 4, dtype=torch.bool)
    v1, v2 = augment_video_views(clips, mask)
    opt.zero_grad()
    loss = nt_xent_loss(proj(vid_enc(v1, mask)), proj(vid_enc(v2, mask)), temperature=0.5)
    loss.backward()
    opt.step()
    return {"dataset": "synthetic_video", "ssl_loss": float(loss.item()), "note": "opencv-python not installed for real UCF101"}


if __name__ == "__main__":
    results = {
        "image": run_image_ssl(),
        "audio": run_audio_ssl(),
        "text": run_text_ssl(),
        "video": run_video_ssl_synthetic(),
    }
    out_dir = Path("experiments/phase16")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
