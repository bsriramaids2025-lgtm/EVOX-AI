"""Train and evaluate a real AG News text classifier for EVOX-AI."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import AGNewsAdapter
from evox.encoders.text import AdvancedTextEncoder, AdvancedVocabTokenizer
from evox.evaluation.metrics import compute_classification_metrics
from evox.utils.reproducibility import set_seed

AG_NEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def main() -> None:
    set_seed(2026)
    adapter = AGNewsAdapter("data/raw/text/ag_news")
    tr_s = adapter.load_samples(split="train", limit=2000, seed=2026)
    te_s = adapter.load_samples(split="test", limit=500, seed=2026)

    tok = AdvancedVocabTokenizer(max_vocab_size=5000, min_freq=1).fit([s.text for s in tr_s])
    x_tr, m_tr = tok.encode_batch([s.text for s in tr_s], max_length=64)
    y_tr = torch.tensor([s.label for s in tr_s], dtype=torch.long)
    x_te, m_te = tok.encode_batch([s.text for s in te_s], max_length=64)
    y_te = torch.tensor([s.label for s in te_s], dtype=torch.long)

    enc = AdvancedTextEncoder(
        vocab_size=tok.vocab_size,
        embedding_dim=64,
        feature_dim=64,
        max_length=64,
        num_heads=4,
        num_layers=2,
        feedforward_dim=128,
        pooling="mean",
    )
    head = nn.Linear(64, 4)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_tr, m_tr, y_tr), batch_size=64, shuffle=True)

    for _ in range(8):
        enc.train()
        head.train()
        for bx, bm, by in loader:
            opt.zero_grad()
            crit(head(enc(bx, bm)), by).backward()
            opt.step()

    enc.eval()
    head.eval()
    with torch.no_grad():
        preds = head(enc(x_te, m_te)).argmax(dim=-1).tolist()
    metrics = compute_classification_metrics(y_te.tolist(), preds, average="macro")

    out_dir = Path("experiments/phase25_1")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_vocab(str(out_dir / "ag_news_vocab.json"))
    torch.save(
        {"encoder": enc.state_dict(), "head": head.state_dict(), "vocab_size": tok.vocab_size, "labels": AG_NEWS_LABELS},
        out_dir / "ag_news_text.pt",
    )
    (out_dir / "text_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("AG News Test Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
