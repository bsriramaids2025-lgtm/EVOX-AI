"""Phase 19 advanced text representation learning experiments on AG News."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import AGNewsAdapter
from evox.encoders.text import AdvancedTextEncoder, AdvancedVocabTokenizer
from evox.evaluation.metrics import compute_classification_metrics
from evox.learning.ssl import TextRepresentationConfig, linear_probe_eval, mask_text_tokens
from evox.utils.reproducibility import set_seed


def main() -> None:
    cfg = TextRepresentationConfig.from_yaml("configs/text_representation.yaml")
    set_seed(cfg.seed)

    adapter = AGNewsAdapter("data/raw/text/ag_news")
    tr_s = adapter.load_samples(split="train", limit=1000, seed=cfg.seed)
    te_s = adapter.load_samples(split="test", limit=500, seed=cfg.seed)

    tok = AdvancedVocabTokenizer(max_vocab_size=cfg.vocab_size, min_freq=1).fit([s.text for s in tr_s])
    x_tr, m_tr = tok.encode_batch([s.text for s in tr_s], max_length=cfg.max_length)
    y_tr = torch.tensor([s.label for s in tr_s], dtype=torch.long)
    x_te, m_te = tok.encode_batch([s.text for s in te_s], max_length=cfg.max_length)
    y_te = torch.tensor([s.label for s in te_s], dtype=torch.long)

    # 1. Random-init linear probe
    rand_enc = AdvancedTextEncoder(
        vocab_size=tok.vocab_size,
        embedding_dim=cfg.embedding_dim,
        feature_dim=cfg.feature_dim,
        max_length=cfg.max_length,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        feedforward_dim=cfg.feedforward_dim,
        pooling=cfg.pooling,
    )
    rand_probe = linear_probe_eval(
        rand_enc, x_tr, y_tr, x_te, y_te, num_classes=4, feature_dim=cfg.feature_dim, epochs=25, mask_tr=m_tr, mask_te=m_te
    )

    # 2. Token-level MLM pretraining
    set_seed(cfg.seed)
    ssl_enc = AdvancedTextEncoder(
        vocab_size=tok.vocab_size,
        embedding_dim=cfg.embedding_dim,
        feature_dim=cfg.feature_dim,
        max_length=cfg.max_length,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        feedforward_dim=cfg.feedforward_dim,
        pooling=cfg.pooling,
    )
    mlm_head = nn.Linear(cfg.embedding_dim, tok.vocab_size)
    opt = torch.optim.AdamW(
        list(ssl_enc.parameters()) + list(mlm_head.parameters()), lr=cfg.learning_rate, weight_decay=1e-4
    )
    loader = DataLoader(TensorDataset(x_tr, m_tr), batch_size=cfg.batch_size, shuffle=True)

    t0 = time.perf_counter()
    mlm_losses = []
    for _ in range(cfg.epochs):
        ssl_enc.train()
        mlm_head.train()
        ep_loss = 0.0
        for bx, bm in loader:
            masked_x, mlm_y = mask_text_tokens(bx, bm, mask_token_id=tok.MASK_ID, mask_prob=cfg.mask_prob)
            opt.zero_grad()
            seq_out = ssl_enc.encode_sequence(masked_x, bm)
            logits = mlm_head(seq_out)
            loss = nn.functional.cross_entropy(logits.view(-1, tok.vocab_size), mlm_y.view(-1), ignore_index=-100)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        mlm_losses.append(ep_loss / max(1, len(loader)))
    mlm_sec = time.perf_counter() - t0

    ssl_probe = linear_probe_eval(
        ssl_enc, x_tr, y_tr, x_te, y_te, num_classes=4, feature_dim=cfg.feature_dim, epochs=25, mask_tr=m_tr, mask_te=m_te
    )

    # 3. Fine-tuning
    for p in ssl_enc.parameters():
        p.requires_grad = True
    head = nn.Linear(cfg.feature_dim, 4)
    ft_opt = torch.optim.AdamW(list(ssl_enc.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4)
    ft_loader = DataLoader(TensorDataset(x_tr, m_tr, y_tr), batch_size=cfg.batch_size, shuffle=True)
    crit = nn.CrossEntropyLoss()
    t1 = time.perf_counter()
    for _ in range(5):
        ssl_enc.train()
        head.train()
        for bx, bm, by in ft_loader:
            ft_opt.zero_grad()
            crit(head(ssl_enc(bx, bm)), by).backward()
            ft_opt.step()
    ft_sec = time.perf_counter() - t1

    ssl_enc.eval()
    head.eval()
    with torch.no_grad():
        ft_preds = head(ssl_enc(x_te, m_te)).argmax(dim=-1).tolist()
    ft_metrics = compute_classification_metrics(y_te.tolist(), ft_preds, average="macro")

    results = {
        "dataset": "ag_news",
        "vocab_size": tok.vocab_size,
        "feature_dim": cfg.feature_dim,
        "mlm_losses": mlm_losses,
        "mlm_seconds": mlm_sec,
        "finetune_seconds": ft_sec,
        "random_init_probe": rand_probe,
        "phase19_mlm_probe": ssl_probe,
        "phase19_finetuned": ft_metrics,
    }
    out_dir = Path("experiments/phase19")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
