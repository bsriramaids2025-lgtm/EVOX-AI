"""Controlled Phase 13 multimodal fusion optimization experiments."""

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
from evox.fusion.modules import (
    ConcatenationFusion,
    LateFusionHead,
    NormalizedConcatFusion,
    WeightedFusion,
)
from evox.utils.reproducibility import set_seed


class FusionNet(nn.Module):
    """Configurable Image + Text fusion network."""

    def __init__(
        self,
        img_enc: ImageEncoder,
        txt_enc: TextEncoder,
        fusion: nn.Module,
        num_classes: int,
        embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.img_enc = img_enc
        self.txt_enc = txt_enc
        self.fusion = fusion
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        imgs: torch.Tensor,
        toks: torch.Tensor,
        tmask: torch.Tensor,
        presence: torch.Tensor,
    ) -> torch.Tensor:
        ie = self.img_enc(imgs)
        te = self.txt_enc(toks, tmask)
        fused = self.fusion({"image": ie, "text": te}, presence, ("image", "text"))
        return self.head(fused)


def _eval_fusion(
    model: nn.Module,
    loader: DataLoader,
    *,
    drop_image: bool = False,
    drop_text: bool = False,
) -> tuple[dict, float]:
    model.eval()
    preds, targets = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for img, tk, mk, y in loader:
            pres = torch.ones((img.shape[0], 2), dtype=torch.bool)
            if drop_image:
                pres[:, 0] = False
            if drop_text:
                pres[:, 1] = False
            logits = model(img, tk, mk, pres)
            preds.extend(logits.argmax(dim=-1).tolist())
            targets.extend(y.tolist())
    return compute_classification_metrics(targets, preds, average="macro"), time.perf_counter() - t0


def _train_fusion_model(
    model: FusionNet,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    *,
    epochs: int = 10,
    lr: float = 2e-3,
    freeze_encoders_epochs: int = 0,
) -> tuple[FusionNet, float]:
    crit = nn.CrossEntropyLoss()
    best_val = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        freeze = ep < freeze_encoders_epochs
        for p in model.img_enc.parameters():
            p.requires_grad = not freeze
        for p in model.txt_enc.parameters():
            p.requires_grad = not freeze

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr if freeze else lr * 0.5,
            weight_decay=1e-4,
        )
        model.train()
        for img, tk, mk, y in tr_loader:
            opt.zero_grad()
            pres = torch.ones((img.shape[0], 2), dtype=torch.bool)
            loss = crit(model(img, tk, mk, pres), y)
            loss.backward()
            opt.step()

        va_metrics, _ = _eval_fusion(model, va_loader)
        if va_metrics["accuracy"] > best_val:
            best_val = va_metrics["accuracy"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    train_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, train_sec


def main() -> None:
    set_seed(2026)
    adapter = FashionProductAdapter("data/raw/multimodal/fashion_product_images")
    samples = adapter.load_samples(limit=1000, seed=2026)
    train_s, val_s, test_s = split_aligned_samples(samples, seed=2026)

    labels = sorted({s.label for s in train_s})
    l2i = {l: i for i, l in enumerate(labels)}
    tok = VocabTokenizer(max_vocab_size=3000, min_freq=1).fit([s.text for s in train_s])

    def _to_tensors(items):
        imgs = torch.stack([s.decode_image((64, 64)) for s in items])
        toks, masks = tok.encode_batch([s.text for s in items], max_length=32)
        ys = torch.tensor([l2i[s.label] for s in items], dtype=torch.long)
        return imgs, toks, masks, ys

    tr_img, tr_tok, tr_msk, tr_y = _to_tensors(train_s)
    va_img, va_tok, va_msk, va_y = _to_tensors(val_s)
    te_img, te_tok, te_msk, te_y = _to_tensors(test_s)

    tr_loader = DataLoader(TensorDataset(tr_img, tr_tok, tr_msk, tr_y), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_img, va_tok, va_msk, va_y), batch_size=64)
    te_loader = DataLoader(TensorDataset(te_img, te_tok, te_msk, te_y), batch_size=64)

    # 1. Train unimodal baselines
    set_seed(2026)
    img_enc = ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True)
    img_head = nn.Linear(64, len(labels))
    opt_i = torch.optim.AdamW(list(img_enc.parameters()) + list(img_head.parameters()), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    for _ in range(8):
        img_enc.train()
        img_head.train()
        for img, _, _, y in tr_loader:
            opt_i.zero_grad()
            crit(img_head(img_enc(img)), y).backward()
            opt_i.step()

    set_seed(2026)
    txt_enc = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128)
    txt_head = nn.Linear(64, len(labels))
    opt_t = torch.optim.AdamW(list(txt_enc.parameters()) + list(txt_head.parameters()), lr=2e-3, weight_decay=1e-4)
    for _ in range(8):
        txt_enc.train()
        txt_head.train()
        for _, tk, mk, y in tr_loader:
            opt_t.zero_grad()
            crit(txt_head(txt_enc(tk, mk)), y).backward()
            opt_t.step()

    img_enc.eval()
    img_head.eval()
    txt_enc.eval()
    txt_head.eval()

    with torch.no_grad():
        i_preds = [img_head(img_enc(img)).argmax(-1) for img, _, _, _ in te_loader]
        t_preds = [txt_head(txt_enc(tk, mk)).argmax(-1) for _, tk, mk, _ in te_loader]
        y_all = torch.cat([y for _, _, _, y in te_loader]).tolist()
    img_metrics = compute_classification_metrics(y_all, torch.cat(i_preds).tolist(), average="macro")
    txt_metrics = compute_classification_metrics(y_all, torch.cat(t_preds).tolist(), average="macro")

    # 2. Late fusion
    late = LateFusionHead(("image", "text"), len(labels))
    opt_l = torch.optim.AdamW(late.parameters(), lr=5e-2)
    for _ in range(20):
        for img, tk, mk, y in va_loader:
            opt_l.zero_grad()
            with torch.no_grad():
                li = img_head(img_enc(img))
                lt = txt_head(txt_enc(tk, mk))
            pres = torch.ones((img.shape[0], 2), dtype=torch.bool)
            crit(late({"image": li, "text": lt}, pres), y).backward()
            opt_l.step()

    with torch.no_grad():
        l_preds, l_no_txt, l_no_img = [], [], []
        for img, tk, mk, _ in te_loader:
            li = img_head(img_enc(img))
            lt = txt_head(txt_enc(tk, mk))
            b = img.shape[0]
            l_preds.append(late({"image": li, "text": lt}, torch.ones((b, 2), dtype=torch.bool)).argmax(-1))
            p_nt = torch.ones((b, 2), dtype=torch.bool)
            p_nt[:, 1] = False
            l_no_txt.append(late({"image": li, "text": lt}, p_nt).argmax(-1))
            p_ni = torch.ones((b, 2), dtype=torch.bool)
            p_ni[:, 0] = False
            l_no_img.append(late({"image": li, "text": lt}, p_ni).argmax(-1))
    late_metrics = compute_classification_metrics(y_all, torch.cat(l_preds).tolist(), average="macro")
    late_no_txt = compute_classification_metrics(y_all, torch.cat(l_no_txt).tolist(), average="macro")
    late_no_img = compute_classification_metrics(y_all, torch.cat(l_no_img).tolist(), average="macro")

    # 3. Frozen-then-finetune NormalizedConcatFusion & WeightedFusion
    def _clone_encoders():
        ie = ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True)
        ie.load_state_dict(img_enc.state_dict())
        te = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128)
        te.load_state_dict(txt_enc.state_dict())
        return ie, te

    ie1, te1 = _clone_encoders()
    norm_model, norm_sec = _train_fusion_model(
        FusionNet(ie1, te1, NormalizedConcatFusion(("image", "text"), 64), len(labels)),
        tr_loader,
        va_loader,
        epochs=8,
        freeze_encoders_epochs=4,
    )
    norm_m, norm_inf = _eval_fusion(norm_model, te_loader)
    norm_no_txt, _ = _eval_fusion(norm_model, te_loader, drop_text=True)
    norm_no_img, _ = _eval_fusion(norm_model, te_loader, drop_image=True)

    ie2, te2 = _clone_encoders()
    w_model, w_sec = _train_fusion_model(
        FusionNet(ie2, te2, WeightedFusion(("image", "text"), 64), len(labels)),
        tr_loader,
        va_loader,
        epochs=8,
        freeze_encoders_epochs=4,
    )
    w_m, w_inf = _eval_fusion(w_model, te_loader)

    results = {
        "dataset": "ashraq/fashion-product-images-small",
        "split_counts": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "image_only": {"metrics": img_metrics},
        "text_only": {"metrics": txt_metrics},
        "late_fusion": {
            "metrics": late_metrics,
            "missing_text": late_no_txt,
            "missing_image": late_no_img,
        },
        "normalized_concat_fusion": {
            "metrics": norm_m,
            "missing_text": norm_no_txt,
            "missing_image": norm_no_img,
            "training_seconds": norm_sec,
            "test_inference_seconds": norm_inf,
        },
        "weighted_fusion": {
            "metrics": w_m,
            "training_seconds": w_sec,
            "test_inference_seconds": w_inf,
        },
    }
    out_dir = Path("experiments/phase13")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
