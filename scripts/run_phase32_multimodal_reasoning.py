"""Phase 32: Train and evaluate MultimodalReasoningEngine on genuine paired Fashion Product Images."""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.nn import functional as F

from evox.encoders.image import ImageEncoder
from evox.learning.alignment import CrossModalRetriever, clip_contrastive_loss
from evox.learning.reasoning import MultimodalReasoningEngine

PARQUET_PATH = Path("data/raw/multimodal/fashion_product_images/train-00000.parquet")
OUT_DIR = Path("experiments/phase32")
SEED = 42
MAX_SAMPLES = 1500
TEXT_DIM = 256
IMAGE_FEAT_DIM = 128


def hash_text_features(texts: list[str], dim: int = TEXT_DIM) -> torch.Tensor:
    feats = torch.zeros((len(texts), dim), dtype=torch.float32)
    for row_idx, text in enumerate(texts):
        tokens = [t for t in str(text).lower().split() if t]
        for tok in tokens:
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
            feats[row_idx, idx] += 1.0
        norm = feats[row_idx].norm(p=2)
        if norm > 0:
            feats[row_idx] /= norm
    return feats


def decode_image_tensor(img_struct: dict) -> torch.Tensor:
    raw_bytes = img_struct["bytes"] if isinstance(img_struct, dict) else img_struct
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((32, 32))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(
        PARQUET_PATH,
        columns=["id", "masterCategory", "productDisplayName", "image"],
    )
    n_total = min(MAX_SAMPLES, table.num_rows)
    indices = np.random.default_rng(SEED).permutation(table.num_rows)[:n_total]

    ids = [str(table["id"][int(i)].as_py()) for i in indices]
    categories = [str(table["masterCategory"][int(i)].as_py()) for i in indices]
    texts = [str(table["productDisplayName"][int(i)].as_py() or "") for i in indices]
    img_tensors = torch.stack(
        [decode_image_tensor(table["image"][int(i)].as_py()) for i in indices], dim=0
    )

    unique_cats = sorted(set(categories))
    cat_to_idx = {c: idx for idx, c in enumerate(unique_cats)}
    labels = torch.tensor([cat_to_idx[c] for c in categories], dtype=torch.long)

    img_encoder = ImageEncoder(input_size=(32, 32)).eval()
    with torch.no_grad():
        img_feats = img_encoder.encode(img_tensors)
    txt_feats = hash_text_features(texts, dim=TEXT_DIM)

    # Reproducible 1000 / 250 / 250 split
    n_train, n_val = 1000, 250
    train_slice = slice(0, n_train)
    val_slice = slice(n_train, n_train + n_val)
    test_slice = slice(n_train + n_val, n_total)

    engine = MultimodalReasoningEngine(
        input_dims={"image": IMAGE_FEAT_DIM, "text": TEXT_DIM},
        shared_dim=128,
        num_classes=len(unique_cats),
        num_heads=4,
    )
    optimizer = torch.optim.AdamW(engine.parameters(), lr=2e-3, weight_decay=1e-4)

    t0 = time.perf_counter()
    batch_size = 64
    epochs = 25
    for _ in range(epochs):
        engine.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            b_idx = perm[start : start + batch_size]
            if len(b_idx) < 2:
                continue
            out = engine.reason({"image": img_feats[b_idx], "text": txt_feats[b_idx]})
            loss_clip = clip_contrastive_loss(
                out["shared_embeddings"]["image"],
                out["shared_embeddings"]["text"],
                engine.alignment.logit_scale,
            )
            loss_cls = F.cross_entropy(out["logits"], labels[b_idx])
            loss = loss_clip + loss_cls
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    train_seconds = time.perf_counter() - t0

    engine.eval()
    with torch.no_grad():
        test_img = img_feats[test_slice]
        test_txt = txt_feats[test_slice]
        test_lbl = labels[test_slice]
        test_ids = ids[test_slice]

        t_inf = time.perf_counter()
        out_full = engine.reason({"image": test_img, "text": test_txt})
        inf_ms = ((time.perf_counter() - t_inf) / len(test_lbl)) * 1000.0

        out_img_only = engine.reason({"image": test_img})
        out_txt_only = engine.reason({"text": test_txt})

        # Simple fusion baseline: mean of shared embeddings
        simple_fused = 0.5 * (
            out_full["shared_embeddings"]["image"] + out_full["shared_embeddings"]["text"]
        )
        simple_acc = (
            (engine.classifier(simple_fused).argmax(dim=-1) == test_lbl).float().mean().item()
        )

        acc_full = (out_full["predicted_class"] == test_lbl).float().mean().item()
        acc_img = (out_img_only["predicted_class"] == test_lbl).float().mean().item()
        acc_txt = (out_txt_only["predicted_class"] == test_lbl).float().mean().item()

        # Cross-modal retrieval
        i2t_metrics = CrossModalRetriever.evaluate_retrieval(
            out_full["shared_embeddings"]["image"],
            out_full["shared_embeddings"]["text"],
        )
        t2i_metrics = CrossModalRetriever.evaluate_retrieval(
            out_full["shared_embeddings"]["text"],
            out_full["shared_embeddings"]["image"],
        )

    ckpt_path = OUT_DIR / "multimodal_reasoning.pt"
    torch.save(
        {
            "state_dict": engine.state_dict(),
            "categories": unique_cats,
            "input_dims": {"image": IMAGE_FEAT_DIM, "text": TEXT_DIM},
            "shared_dim": 128,
        },
        ckpt_path,
    )

    metrics = {
        "dataset": "fashion_product_images (paired image-text subset)",
        "total_samples": n_total,
        "splits": {"train": n_train, "val": n_val, "test": n_total - n_train - n_val},
        "num_classes": len(unique_cats),
        "categories": unique_cats,
        "epochs": epochs,
        "train_seconds": round(train_seconds, 3),
        "inference_latency_ms_per_sample": round(inf_ms, 4),
        "model_size_bytes": ckpt_path.stat().st_size,
        "classification_accuracy": {
            "image_only": round(acc_img, 4),
            "text_only": round(acc_txt, 4),
            "simple_mean_fusion": round(simple_acc, 4),
            "cross_attention_fusion": round(acc_full, 4),
        },
        "retrieval_i2t": {k: round(v, 4) for k, v in i2t_metrics.items()},
        "retrieval_t2i": {k: round(v, 4) for k, v in t2i_metrics.items()},
        "cross_modal_consistency": round(out_full["cross_modal_consistency"], 4),
    }

    (OUT_DIR / "reasoning_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
