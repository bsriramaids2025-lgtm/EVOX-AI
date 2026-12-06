"""Phase 21 cross-modal representation alignment & retrieval on Fashion Product Images."""

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from evox.data.multimodal_aligned import FashionProductAdapter, stratified_split_aligned_samples
from evox.encoders.image import ImageEncoder
from evox.encoders.text import TextEncoder, VocabTokenizer
from evox.learning.alignment import (
    CrossModalAlignmentConfig,
    CrossModalAlignmentModel,
    CrossModalRetriever,
    clip_contrastive_loss,
)
from evox.utils.reproducibility import set_seed


def main() -> None:
    cfg = CrossModalAlignmentConfig.from_yaml("configs/cross_modal_alignment.yaml")
    set_seed(cfg.seed)

    adapter = FashionProductAdapter("data/raw/multimodal/fashion_product_images")
    samples = adapter.load_samples(limit=1000, seed=cfg.seed)
    tr_s, va_s, te_s = stratified_split_aligned_samples(samples, seed=cfg.seed)

    tok = VocabTokenizer(max_vocab_size=3000, min_freq=1).fit([s.text for s in tr_s])

    def _to_tensors(items):
        imgs = torch.stack([s.decode_image((64, 64)) for s in items])
        toks, masks = tok.encode_batch([s.text for s in items], max_length=32)
        return imgs, toks, masks

    tr_img, tr_tok, tr_msk = _to_tensors(tr_s)
    te_img, te_tok, te_msk = _to_tensors(te_s)

    img_enc = ImageEncoder(input_size=(64, 64), channels=(16, 32, 64), feature_dim=64, use_batchnorm=True)
    txt_enc = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=64, feature_dim=64, max_length=32, num_heads=4, num_layers=2, feedforward_dim=128)
    align_model = CrossModalAlignmentModel(
        input_dims={"image": 64, "text": 64},
        shared_dim=cfg.shared_dim,
        temperature=cfg.temperature,
    )

    def _eval_retrieval():
        img_enc.eval()
        txt_enc.eval()
        align_model.eval()
        with torch.no_grad():
            z_img = align_model.project("image", img_enc(te_img))
            z_txt = align_model.project("text", txt_enc(te_tok, te_msk))
        return {
            "image_to_text": CrossModalRetriever.evaluate_retrieval(z_img, z_txt),
            "text_to_image": CrossModalRetriever.evaluate_retrieval(z_txt, z_img),
        }

    before_metrics = _eval_retrieval()

    params = list(img_enc.parameters()) + list(txt_enc.parameters()) + list(align_model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(tr_img, tr_tok, tr_msk), batch_size=cfg.batch_size, shuffle=True, drop_last=True)

    t0 = time.perf_counter()
    losses = []
    for _ in range(cfg.epochs):
        img_enc.train()
        txt_enc.train()
        align_model.train()
        ep_loss = 0.0
        for bx_img, bx_tok, bx_msk in loader:
            opt.zero_grad()
            z_img = align_model.project("image", img_enc(bx_img))
            z_txt = align_model.project("text", txt_enc(bx_tok, bx_msk))
            loss = clip_contrastive_loss(z_img, z_txt, align_model.logit_scale)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        losses.append(ep_loss / max(1, len(loader)))
    train_sec = time.perf_counter() - t0

    after_metrics = _eval_retrieval()

    results = {
        "dataset": "ashraq/fashion-product-images-small",
        "split_counts": {"train": len(tr_s), "val": len(va_s), "test": len(te_s)},
        "shared_dim": cfg.shared_dim,
        "contrastive_losses": losses,
        "training_seconds": train_sec,
        "before_alignment": before_metrics,
        "after_alignment": after_metrics,
        "audio_text_retrieval": {"status": "not_executed", "reason": "No genuine paired audio-text dataset in repo"},
        "video_text_retrieval": {"status": "not_executed", "reason": "No genuine paired video-text dataset in repo"},
    }
    out_dir = Path("experiments/phase21")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
