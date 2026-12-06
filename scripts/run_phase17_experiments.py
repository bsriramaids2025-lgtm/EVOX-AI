"""Phase 17 advanced image representation learning experiments on CIFAR-10."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import CIFAR10Adapter
from evox.encoders.image import AdvancedImageAugmenter, MultiScaleResNetImageEncoder
from evox.evaluation.metrics import compute_classification_metrics
from evox.learning.ssl import (
    ImageRepresentationConfig,
    SSLProjectionHead,
    linear_probe_eval,
    nt_xent_loss,
)
from evox.utils.reproducibility import set_seed


def main() -> None:
    cfg = ImageRepresentationConfig.from_yaml("configs/image_representation.yaml")
    set_seed(cfg.seed)

    adapter = CIFAR10Adapter("data/raw/images/cifar10")
    tr_pairs = adapter.load_tensors(split="train", limit=1000, seed=cfg.seed)
    te_pairs = adapter.load_tensors(split="test", limit=500, seed=cfg.seed)

    x_tr = torch.stack([t.float() / 255.0 for _, t in tr_pairs])
    y_tr = torch.tensor([s.label for s, _ in tr_pairs], dtype=torch.long)
    x_te = torch.stack([t.float() / 255.0 for _, t in te_pairs])
    y_te = torch.tensor([s.label for s, _ in te_pairs], dtype=torch.long)

    # 1. Random-init linear probe
    rand_enc = MultiScaleResNetImageEncoder(
        input_size=cfg.input_size, channels=cfg.channels, feature_dim=cfg.feature_dim
    )
    rand_probe = linear_probe_eval(
        rand_enc, x_tr, y_tr, x_te, y_te, num_classes=10, feature_dim=cfg.feature_dim, epochs=25
    )

    # 2. Phase 17 SimCLR SSL pretraining
    set_seed(cfg.seed)
    ssl_enc = MultiScaleResNetImageEncoder(
        input_size=cfg.input_size, channels=cfg.channels, feature_dim=cfg.feature_dim
    )
    aug = AdvancedImageAugmenter(size=cfg.input_size)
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
        ssl_enc, x_tr, y_tr, x_te, y_te, num_classes=10, feature_dim=cfg.feature_dim, epochs=25
    )

    # 3. Fine-tuning from SSL pretrained encoder
    for p in ssl_enc.parameters():
        p.requires_grad = True
    head = nn.Linear(cfg.feature_dim, 10)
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
        "dataset": "cifar10",
        "feature_dim": cfg.feature_dim,
        "ssl_losses": losses,
        "ssl_seconds": ssl_sec,
        "finetune_seconds": ft_sec,
        "random_init_probe": rand_probe,
        "phase17_ssl_probe": ssl_probe,
        "phase17_finetuned": ft_metrics,
    }
    out_dir = Path("experiments/phase17")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
