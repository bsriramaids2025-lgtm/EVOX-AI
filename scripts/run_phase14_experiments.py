"""Phase 14 multi-seed, multi-scale generalization experiments."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.multimodal_aligned import (
    FashionProductAdapter,
    stratified_split_aligned_samples,
)
from evox.encoders.image import ImageEncoder
from evox.encoders.text import TextEncoder, VocabTokenizer
from evox.evaluation.metrics import aggregate_seed_metrics, compute_classification_metrics
from evox.fusion.modules import LateFusionHead, NormalizedConcatFusion, WeightedFusion
from evox.utils.reproducibility import set_seed


class FusionNet(nn.Module):
    def __init__(self, img_enc, txt_enc, fusion, num_classes: int, embed_dim: int = 64) -> None:
        super().__init__()
        self.img_enc = img_enc
        self.txt_enc = txt_enc
        self.fusion = fusion
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, imgs, toks, tmask, presence):
        ie = self.img_enc(imgs)
        te = self.txt_enc(toks, tmask)
        return self.head(self.fusion({"image": ie, "text": te}, presence, ("image", "text")))


def _run_single_seed(samples, seed: int, epochs_uni: int = 6, epochs_fus: int = 6) -> dict:
    set_seed(seed)
    tr_s, va_s, te_s = stratified_split_aligned_samples(samples, seed=seed)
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

    tr_loader = DataLoader(TensorDataset(tr_img, tr_tok, tr_msk, tr_y), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_img, va_tok, va_msk, va_y), batch_size=64)
    te_loader = DataLoader(TensorDataset(te_img, te_tok, te_msk, te_y), batch_size=64)
    y_all = te_y.tolist()

    crit = nn.CrossEntropyLoss()

    # Image-only
    set_seed(seed)
    img_enc = ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True)
    img_head = nn.Linear(64, len(labels))
    opt_i = torch.optim.AdamW(list(img_enc.parameters()) + list(img_head.parameters()), lr=2e-3, weight_decay=1e-4)
    for _ in range(epochs_uni):
        img_enc.train()
        img_head.train()
        for img, _, _, y in tr_loader:
            opt_i.zero_grad()
            crit(img_head(img_enc(img)), y).backward()
            opt_i.step()

    # Text-only
    set_seed(seed)
    txt_enc = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128)
    txt_head = nn.Linear(64, len(labels))
    opt_t = torch.optim.AdamW(list(txt_enc.parameters()) + list(txt_head.parameters()), lr=2e-3, weight_decay=1e-4)
    for _ in range(epochs_uni):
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
        i_preds = torch.cat([img_head(img_enc(img)).argmax(-1) for img, _, _, _ in te_loader]).tolist()
        t_preds = torch.cat([txt_head(txt_enc(tk, mk)).argmax(-1) for _, tk, mk, _ in te_loader]).tolist()
    img_m = compute_classification_metrics(y_all, i_preds, average="macro")
    txt_m = compute_classification_metrics(y_all, t_preds, average="macro")

    # Late fusion
    late = LateFusionHead(("image", "text"), len(labels))
    opt_l = torch.optim.AdamW(late.parameters(), lr=5e-2)
    for _ in range(15):
        for img, tk, mk, y in va_loader:
            opt_l.zero_grad()
            with torch.no_grad():
                li, lt = img_head(img_enc(img)), txt_head(txt_enc(tk, mk))
            crit(late({"image": li, "text": lt}, torch.ones((img.shape[0], 2), dtype=torch.bool)), y).backward()
            opt_l.step()
    with torch.no_grad():
        l_preds = torch.cat([
            late({"image": img_head(img_enc(img)), "text": txt_head(txt_enc(tk, mk))}, torch.ones((img.shape[0], 2), dtype=torch.bool)).argmax(-1)
            for img, tk, mk, _ in te_loader
        ]).tolist()
    late_m = compute_classification_metrics(y_all, l_preds, average="macro")

    def _train_fus(fusion_mod):
        ie = ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True)
        ie.load_state_dict(img_enc.state_dict())
        te = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128)
        te.load_state_dict(txt_enc.state_dict())
        model = FusionNet(ie, te, fusion_mod, len(labels))
        for ep in range(epochs_fus):
            freeze = ep < (epochs_fus // 2)
            for p in model.img_enc.parameters():
                p.requires_grad = not freeze
            for p in model.txt_enc.parameters():
                p.requires_grad = not freeze
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3 if freeze else 1e-3)
            model.train()
            for img, tk, mk, y in tr_loader:
                opt.zero_grad()
                crit(model(img, tk, mk, torch.ones((img.shape[0], 2), dtype=torch.bool)), y).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            preds = torch.cat([
                model(img, tk, mk, torch.ones((img.shape[0], 2), dtype=torch.bool)).argmax(-1)
                for img, tk, mk, _ in te_loader
            ]).tolist()
        return model, compute_classification_metrics(y_all, preds, average="macro")

    norm_model, norm_m = _train_fus(NormalizedConcatFusion(("image", "text"), 64))
    _, weight_m = _train_fus(WeightedFusion(("image", "text"), 64))

    # Corruption robustness on norm_model (Gaussian noise std=0.25 on image + text truncated to 2 tokens)
    with torch.no_grad():
        corr_preds = []
        for img, tk, mk, _ in te_loader:
            noisy_img = (img + 0.25 * torch.randn_like(img)).clamp(0.0, 1.0)
            trunc_mk = mk.clone()
            trunc_mk[:, 2:] = False
            corr_preds.append(norm_model(noisy_img, tk, trunc_mk, torch.ones((img.shape[0], 2), dtype=torch.bool)).argmax(-1))
        corr_m = compute_classification_metrics(y_all, torch.cat(corr_preds).tolist(), average="macro")

    return {
        "image_only": img_m,
        "text_only": txt_m,
        "late_fusion": late_m,
        "normalized_concat_fusion": norm_m,
        "weighted_fusion": weight_m,
        "normalized_concat_corrupted": corr_m,
    }


def run_profile(name: str, limit: int, seeds: list[int]) -> dict:
    adapter = FashionProductAdapter("data/raw/multimodal/fashion_product_images")
    samples = adapter.load_samples(limit=limit, seed=2026)
    per_seed = {}
    for s in seeds:
        per_seed[str(s)] = _run_single_seed(samples, seed=s)

    models = list(per_seed[str(seeds[0])].keys())
    aggregated = {
        m: aggregate_seed_metrics([per_seed[str(s)][m] for s in seeds])
        for m in models
    }
    return {"profile": name, "num_samples": len(samples), "seeds": seeds, "per_seed": per_seed, "aggregated": aggregated}


if __name__ == "__main__":
    t0 = time.perf_counter()
    seeds = [2026, 2027, 2028]
    results = {
        "small_1000": run_profile("small", 1000, seeds),
        "medium_5000": run_profile("medium", 5000, seeds),
        "large_10000_20000": {"status": "not_executed", "reason": "Prepared for Colab/Kaggle GPU"},
        "total_seconds": time.perf_counter() - t0,
    }
    out_dir = Path("experiments/phase14")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("small_1000 aggregated:", json.dumps(results["small_1000"]["aggregated"], indent=2))
    print("medium_5000 aggregated:", json.dumps(results["medium_5000"]["aggregated"], indent=2))
