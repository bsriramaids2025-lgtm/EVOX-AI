"""Controlled Phase 12 unimodal vs. multimodal fusion experiments on aligned real data."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.multimodal_aligned import FashionProductAdapter, split_aligned_samples
from evox.encoders.image import ImageEncoder
from evox.encoders.text import TextEncoder, VocabTokenizer
from evox.evaluation.metrics import compute_classification_metrics
from evox.fusion.modules import ConcatenationFusion
from evox.utils.reproducibility import set_seed


class AlignedFusionClassifier(nn.Module):
    """Mask-aware Image + Text fusion classifier."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 64,
        max_length: int = 32,
    ) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder(
            input_size=(64, 64),
            channels=(16, 32, 64),
            feature_dim=embed_dim,
            use_batchnorm=True,
        )
        self.text_encoder = TextEncoder(
            vocab_size=vocab_size,
            embedding_dim=embed_dim,
            feature_dim=embed_dim,
            max_length=max_length,
            num_heads=4,
            num_layers=2,
            feedforward_dim=128,
        )
        self.fusion = ConcatenationFusion(
            modalities=("image", "text"),
            embedding_dim=embed_dim,
            dropout=0.1,
        )
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        images: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        presence: torch.Tensor,
    ) -> torch.Tensor:
        img_emb = self.image_encoder(images)
        txt_emb = self.text_encoder(tokens, token_mask)
        fused = self.fusion({"image": img_emb, "text": txt_emb}, presence, ("image", "text"))
        return self.head(fused)


def _run_experiment() -> dict:
    set_seed(2026)
    adapter = FashionProductAdapter("data/raw/multimodal/fashion_product_images")
    samples = adapter.load_samples(limit=1000, seed=2026)
    train_s, val_s, test_s = split_aligned_samples(samples, seed=2026)

    labels = sorted({s.label for s in train_s})
    l2i = {l: i for i, l in enumerate(labels)}

    tok = VocabTokenizer(max_vocab_size=3000, min_freq=1).fit([s.text for s in train_s])

    def _to_tensors(split_samples_list):
        imgs = torch.stack([s.decode_image((64, 64)) for s in split_samples_list])
        toks, masks = tok.encode_batch([s.text for s in split_samples_list], max_length=32)
        ys = torch.tensor([l2i[s.label] for s in split_samples_list], dtype=torch.long)
        return imgs, toks, masks, ys

    tr_img, tr_tok, tr_msk, tr_y = _to_tensors(train_s)
    va_img, va_tok, va_msk, va_y = _to_tensors(val_s)
    te_img, te_tok, te_msk, te_y = _to_tensors(test_s)

    tr_loader = DataLoader(TensorDataset(tr_img, tr_tok, tr_msk, tr_y), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_img, va_tok, va_msk, va_y), batch_size=64)
    te_loader = DataLoader(TensorDataset(te_img, te_tok, te_msk, te_y), batch_size=64)

    def _eval_model(model: nn.Module, mode: str, drop_text: bool = False) -> tuple[dict, float]:
        model.eval()
        preds, targets = [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for img, tk, mk, y in te_loader:
                if mode == "image":
                    logits = model(img)
                elif mode == "text":
                    logits = model(tk, mk)
                else:
                    pres = torch.ones((img.shape[0], 2), dtype=torch.bool)
                    if drop_text:
                        pres[:, 1] = False
                    logits = model(img, tk, mk, pres)
                preds.extend(logits.argmax(dim=-1).tolist())
                targets.extend(y.tolist())
        return compute_classification_metrics(targets, preds, average="macro"), time.perf_counter() - t0

    def _train_unimodal(mode: str, epochs: int = 6) -> dict:
        set_seed(2026)
        if mode == "image":
            enc = ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True)
            head = nn.Linear(64, len(labels))
            model = nn.Sequential(enc, head)
        else:
            enc = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128)
            head = nn.Linear(64, len(labels))

            class _TxtWrap(nn.Module):
                def __init__(self, e, h):
                    super().__init__()
                    self.e, self.h = e, h
                def forward(self, tk, mk):
                    return self.h(self.e(tk, mk))

            model = _TxtWrap(enc, head)

        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        t0 = time.perf_counter()
        for _ in range(epochs):
            model.train()
            for img, tk, mk, y in tr_loader:
                opt.zero_grad()
                logits = model(img) if mode == "image" else model(tk, mk)
                crit(logits, y).backward()
                opt.step()
        train_sec = time.perf_counter() - t0
        metrics, infer_sec = _eval_model(model, mode)
        return {
            "metrics": metrics,
            "training_seconds": train_sec,
            "test_inference_seconds": infer_sec,
            "parameter_count": sum(p.numel() for p in model.parameters()),
        }

    def _train_fusion(epochs: int = 6) -> dict:
        set_seed(2026)
        model = AlignedFusionClassifier(vocab_size=tok.vocab_size, num_classes=len(labels))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        t0 = time.perf_counter()
        for _ in range(epochs):
            model.train()
            for img, tk, mk, y in tr_loader:
                opt.zero_grad()
                pres = torch.ones((img.shape[0], 2), dtype=torch.bool)
                logits = model(img, tk, mk, pres)
                crit(logits, y).backward()
                opt.step()
        train_sec = time.perf_counter() - t0
        metrics, infer_sec = _eval_model(model, "fusion", drop_text=False)
        metrics_img_only, _ = _eval_model(model, "fusion", drop_text=True)
        return {
            "metrics": metrics,
            "metrics_missing_text": metrics_img_only,
            "training_seconds": train_sec,
            "test_inference_seconds": infer_sec,
            "parameter_count": sum(p.numel() for p in model.parameters()),
        }

    results = {
        "dataset": "ashraq/fashion-product-images-small",
        "split_counts": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "image_only": _train_unimodal("image"),
        "text_only": _train_unimodal("text"),
        "image_text_fusion": _train_fusion(),
    }
    out_dir = Path("experiments/phase12")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    _run_experiment()
