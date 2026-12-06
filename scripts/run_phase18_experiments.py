"""Phase 18 advanced audio representation learning experiments on Speech Commands."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import SpeechCommandsAdapter
from evox.data.loaders.audio import load_audio
from evox.encoders.audio import AdvancedAudioAugmenter, MultiScaleResNetAudioEncoder
from evox.evaluation.metrics import compute_classification_metrics
from evox.learning.ssl import (
    AudioRepresentationConfig,
    SSLProjectionHead,
    linear_probe_eval,
    nt_xent_loss,
)
from evox.utils.reproducibility import set_seed


def main() -> None:
    cfg = AudioRepresentationConfig.from_yaml("configs/audio_representation.yaml")
    set_seed(cfg.seed)

    root = Path("data/raw/audio/speech_commands")
    adapter = SpeechCommandsAdapter(root)
    tr_s = adapter.load_samples(split="train", limit=350, seed=cfg.seed)
    te_s = adapter.load_samples(split="test", limit=175, seed=cfg.seed)

    labels = sorted({s.label for s in tr_s})
    l2i = {l: i for i, l in enumerate(labels)}

    def _load(samples):
        xs, ys = [], []
        for s in samples:
            if s.label not in l2i:
                continue
            wav, _ = load_audio(root / s.data_ref, target_sample_rate=cfg.sample_rate)
            wav = nn.functional.pad(wav, (0, cfg.sample_rate - wav.shape[1])) if wav.shape[1] < cfg.sample_rate else wav[:, : cfg.sample_rate]
            xs.append(wav)
            ys.append(l2i[s.label])
        return torch.stack(xs), torch.tensor(ys, dtype=torch.long)

    x_tr, y_tr = _load(tr_s)
    x_te, y_te = _load(te_s)

    rand_enc = MultiScaleResNetAudioEncoder(
        sample_rate=cfg.sample_rate, n_mels=cfg.n_mels, channels=cfg.channels, feature_dim=cfg.feature_dim
    )
    rand_probe = linear_probe_eval(
        rand_enc, x_tr, y_tr, x_te, y_te, num_classes=len(labels), feature_dim=cfg.feature_dim, epochs=25
    )

    set_seed(cfg.seed)
    ssl_enc = MultiScaleResNetAudioEncoder(
        sample_rate=cfg.sample_rate, n_mels=cfg.n_mels, channels=cfg.channels, feature_dim=cfg.feature_dim
    )
    aug = AdvancedAudioAugmenter()
    proj = SSLProjectionHead(cfg.feature_dim, 128, 64)
    opt = torch.optim.AdamW(
        list(ssl_enc.parameters()) + list(proj.parameters()),
        lr=cfg.learning_rate,
        weight_decay=1e-4,
    )
    loader = DataLoader(TensorDataset(x_tr), batch_size=cfg.batch_size, shuffle=True, drop_last=True)

    t0 = time.perf_counter()
    losses = []
    for _ in range(cfg.epochs):
        ssl_enc.train()
        proj.train()
        aug.train()
        ep_loss = 0.0
        for (bx,) in loader:
            v1, v2 = aug(bx), aug(bx)
            opt.zero_grad()
            loss = nt_xent_loss(proj(ssl_enc(v1)), proj(ssl_enc(v2)), temperature=cfg.temperature)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        losses.append(ep_loss / max(1, len(loader)))
    ssl_sec = time.perf_counter() - t0

    ssl_probe = linear_probe_eval(
        ssl_enc, x_tr, y_tr, x_te, y_te, num_classes=len(labels), feature_dim=cfg.feature_dim, epochs=25
    )

    for p in ssl_enc.parameters():
        p.requires_grad = True
    head = nn.Linear(cfg.feature_dim, len(labels))
    ft_opt = torch.optim.AdamW(
        list(ssl_enc.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4
    )
    ft_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=cfg.batch_size, shuffle=True)
    crit = nn.CrossEntropyLoss()
    t1 = time.perf_counter()
    for _ in range(5):
        ssl_enc.train()
        head.train()
        for bx, by in ft_loader:
            ft_opt.zero_grad()
            crit(head(ssl_enc(bx)), by).backward()
            ft_opt.step()
    ft_sec = time.perf_counter() - t1

    ssl_enc.eval()
    head.eval()
    with torch.no_grad():
        ft_preds = head(ssl_enc(x_te)).argmax(dim=-1).tolist()
    ft_metrics = compute_classification_metrics(y_te.tolist(), ft_preds, average="macro")

    results = {
        "dataset": "speech_commands",
        "feature_dim": cfg.feature_dim,
        "ssl_losses": losses,
        "ssl_seconds": ssl_sec,
        "finetune_seconds": ft_sec,
        "random_init_probe": rand_probe,
        "phase18_ssl_probe": ssl_probe,
        "phase18_finetuned": ft_metrics,
    }
    out_dir = Path("experiments/phase18")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
