"""Phase 22 advanced multimodal reasoning and fusion experiments."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.multimodal_aligned import FashionProductAdapter, stratified_split_aligned_samples
from evox.encoders.image import ImageEncoder
from evox.encoders.text import TextEncoder, VocabTokenizer
from evox.evaluation.metrics import compute_classification_metrics
from evox.fusion import (
    AdvancedFusionConfig,
    CrossAttentionFusion,
    GatedMultimodalFusion,
    NormalizedConcatFusion,
    TransformerMultimodalFusion,
)
from evox.utils.reproducibility import set_seed


class ReasoningFusionNet(nn.Module):
    def __init__(self, img_enc, txt_enc, fusion, num_classes: int, dim: int = 64) -> None:
        super().__init__()
        self.img_enc = img_enc
        self.txt_enc = txt_enc
        self.fusion = fusion
        self.head = nn.Linear(dim, num_classes)

    def forward(self, imgs, toks, tmask, presence):
        ie = self.img_enc(imgs)
        te = self.txt_enc(toks, tmask)
        return self.head(self.fusion({"image": ie, "text": te}, presence, ("image", "text")))


def main() -> None:
    cfg = AdvancedFusionConfig.from_yaml("configs/advanced_multimodal_fusion.yaml")
    set_seed(cfg.seed)

    adapter = FashionProductAdapter("data/raw/multimodal/fashion_product_images")
    samples = adapter.load_samples(limit=1000, seed=cfg.seed)
    tr_s, va_s, te_s = stratified_split_aligned_samples(samples, seed=cfg.seed)

    labels = sorted({s.label for s in tr_s})
    l2i = {l: i for i, l in enumerate(labels)}
    tok = VocabTokenizer(max_vocab_size=3000, min_freq=1).fit([s.text for s in tr_s])

    def _to_tensors(items):
        imgs = torch.stack([s.decode_image((64, 64)) for s in items])
        toks, masks = tok.encode_batch([s.text for s in items], max_length=32)
        ys = torch.tensor([l2i[s.label] for s in items], dtype=torch.long)
        return imgs, toks, masks, ys

    tr_img, tr_tok, tr_msk, tr_y = _to_tensors(tr_s)
    va_img, va_tok, va_msk, va_y = _to_tensors(va_s)
    te_img, te_tok, te_msk, te_y = _to_tensors(te_s)

    tr_loader = DataLoader(TensorDataset(tr_img, tr_tok, tr_msk, tr_y), batch_size=cfg.batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_img, va_tok, va_msk, va_y), batch_size=cfg.batch_size)
    te_loader = DataLoader(TensorDataset(te_img, te_tok, te_msk, te_y), batch_size=cfg.batch_size)
    y_all = te_y.tolist()
    crit = nn.CrossEntropyLoss()

    # Warm-up unimodal encoders
    set_seed(cfg.seed)
    base_img = ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=cfg.embedding_dim, use_batchnorm=True)
    ih = nn.Linear(cfg.embedding_dim, len(labels))
    oi = torch.optim.AdamW(list(base_img.parameters()) + list(ih.parameters()), lr=2e-3)
    for _ in range(6):
        base_img.train()
        ih.train()
        for img, _, _, y in tr_loader:
            oi.zero_grad()
            crit(ih(base_img(img)), y).backward()
            oi.step()

    set_seed(cfg.seed)
    base_txt = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=cfg.embedding_dim, feature_dim=cfg.embedding_dim, max_length=32, num_heads=cfg.num_heads, num_layers=2, feedforward_dim=128)
    th = nn.Linear(cfg.embedding_dim, len(labels))
    ot = torch.optim.AdamW(list(base_txt.parameters()) + list(th.parameters()), lr=2e-3)
    for _ in range(6):
        base_txt.train()
        th.train()
        for _, tk, mk, y in tr_loader:
            ot.zero_grad()
            crit(th(base_txt(tk, mk)), y).backward()
            ot.step()

    def _eval(model, loader, drop_img=False, drop_txt=False):
        model.eval()
        preds, tgts = [], []
        with torch.no_grad():
            for img, tk, mk, y in loader:
                pres = torch.ones((img.shape[0], 2), dtype=torch.bool)
                if drop_img:
                    pres[:, 0] = False
                if drop_txt:
                    pres[:, 1] = False
                preds.extend(model(img, tk, mk, pres).argmax(-1).tolist())
                tgts.extend(y.tolist())
        return compute_classification_metrics(tgts, preds, average="macro")

    def _run_fusion(name: str, fusion_mod: nn.Module) -> dict:
        set_seed(cfg.seed)
        ie = ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=cfg.embedding_dim, use_batchnorm=True)
        ie.load_state_dict(base_img.state_dict())
        te = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=cfg.embedding_dim, feature_dim=cfg.embedding_dim, max_length=32, num_heads=cfg.num_heads, num_layers=2, feedforward_dim=128)
        te.load_state_dict(base_txt.state_dict())
        model = ReasoningFusionNet(ie, te, fusion_mod, len(labels), dim=cfg.embedding_dim)

        best_val = -1.0
        best_state = None
        t0 = time.perf_counter()
        for ep in range(cfg.epochs):
            freeze = ep < (cfg.epochs // 2)
            for p in model.img_enc.parameters():
                p.requires_grad = not freeze
            for p in model.txt_enc.parameters():
                p.requires_grad = not freeze
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate if freeze else cfg.learning_rate * 0.5)
            model.train()
            for img, tk, mk, y in tr_loader:
                opt.zero_grad()
                crit(model(img, tk, mk, torch.ones((img.shape[0], 2), dtype=torch.bool)), y).backward()
                opt.step()
            va_m = _eval(model, va_loader)
            if va_m["accuracy"] > best_val:
                best_val = va_m["accuracy"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        train_sec = time.perf_counter() - t0
        if best_state is not None:
            model.load_state_dict(best_state)

        return {
            "architecture": name,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "training_seconds": train_sec,
            "both_present": _eval(model, te_loader),
            "missing_text": _eval(model, te_loader, drop_txt=True),
            "missing_image": _eval(model, te_loader, drop_img=True),
        }

    results = {
        "dataset": "ashraq/fashion-product-images-small",
        "split_counts": {"train": len(tr_s), "val": len(va_s), "test": len(te_s)},
        "early_fusion": _run_fusion("early_fusion", NormalizedConcatFusion(("image", "text"), cfg.embedding_dim)),
        "cross_attention_fusion": _run_fusion("cross_attention_fusion", CrossAttentionFusion(("image", "text"), cfg.embedding_dim, num_heads=cfg.num_heads, dropout=cfg.dropout)),
        "gated_fusion": _run_fusion("gated_fusion", GatedMultimodalFusion(("image", "text"), cfg.embedding_dim)),
        "transformer_fusion": _run_fusion("transformer_fusion", TransformerMultimodalFusion(("image", "text"), cfg.embedding_dim, num_heads=cfg.num_heads, num_layers=cfg.transformer_depth, dropout=cfg.dropout)),
    }
    out_dir = Path("experiments/phase22")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
