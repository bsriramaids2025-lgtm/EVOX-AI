"""UCF101 video action-recognition training script (5-class subset on CPU/GPU)."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import UCF101Adapter
from evox.data.loaders.video import load_video_frames
from evox.encoders.image import ImageEncoder
from evox.encoders.video import TemporalTransformerVideoEncoder
from evox.evaluation.metrics import compute_classification_metrics
from evox.utils.reproducibility import set_seed


def _load_clips(root: Path, samples, l2i: dict[str, int], num_frames: int = 8):
    xs, masks, ys = [], [], []
    for s in samples:
        if s.label not in l2i:
            continue
        clip = load_video_frames(root / s.data_ref, num_frames=num_frames)
        frames = clip.frames.float() / 255.0
        frames = nn.functional.interpolate(frames, size=(64, 64), mode="bilinear", align_corners=False)
        if frames.shape[0] < num_frames:
            pad_n = num_frames - frames.shape[0]
            pad_frames = torch.zeros((pad_n, 3, 64, 64), dtype=torch.float32)
            mask = torch.tensor([True] * frames.shape[0] + [False] * pad_n, dtype=torch.bool)
            frames = torch.cat([frames, pad_frames], dim=0)
        else:
            mask = torch.ones(num_frames, dtype=torch.bool)
        xs.append(frames)
        masks.append(mask)
        ys.append(l2i[s.label])
    return torch.stack(xs), torch.stack(masks), torch.tensor(ys, dtype=torch.long)


def main() -> None:
    set_seed(2026)
    out_dir = Path("experiments/phase29")
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path("data/raw/videos/ucf101")
    adapter = UCF101Adapter(root)

    tr_all = adapter.load_samples(split="train", split_protocol=1, limit=250, seed=2026)
    te_all = adapter.load_samples(split="test", split_protocol=1, limit=150, seed=2026)

    selected_classes = sorted({s.label for s in tr_all})[:5]
    l2i = {c: i for i, c in enumerate(selected_classes)}
    tr_sub = [s for s in tr_all if s.label in l2i][:40]
    te_sub = [s for s in te_all if s.label in l2i][:20]

    x_tr, m_tr, y_tr = _load_clips(root, tr_sub, l2i, num_frames=8)
    x_te, m_te, y_te = _load_clips(root, te_sub, l2i, num_frames=8)

    frame_enc = ImageEncoder(input_size=(64, 64), channels=(16, 32), feature_dim=64, use_batchnorm=True)
    vid_enc = TemporalTransformerVideoEncoder(frame_enc, feature_dim=64, max_frames=8)
    head = nn.Linear(64, len(selected_classes))
    opt = torch.optim.AdamW(list(vid_enc.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_tr, m_tr, y_tr), batch_size=8, shuffle=True)

    t0 = time.perf_counter()
    for _ in range(5):
        vid_enc.train()
        head.train()
        for bx, bm, by in loader:
            opt.zero_grad()
            crit(head(vid_enc(bx, bm)), by).backward()
            opt.step()
    train_sec = time.perf_counter() - t0

    vid_enc.eval()
    head.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        logits = head(vid_enc(x_te, m_te))
        top1_preds = logits.argmax(dim=-1).tolist()
        top5_preds = torch.topk(logits, k=min(5, len(selected_classes)), dim=-1).indices.tolist()
    infer_ms = ((time.perf_counter() - t1) / max(1, len(x_te))) * 1000.0

    y_true = y_te.tolist()
    top5_acc = sum(1 for yt, tp in zip(y_true, top5_preds) if yt in tp) / max(1, len(y_true))
    metrics = compute_classification_metrics(y_true, top1_preds, average="macro")
    metrics["top5_accuracy"] = top5_acc
    metrics["selected_classes"] = selected_classes
    metrics["train_clips"] = len(x_tr)
    metrics["test_clips"] = len(x_te)
    metrics["training_seconds"] = train_sec
    metrics["avg_inference_ms_per_clip"] = infer_ms

    torch.save({"encoder": vid_enc.state_dict(), "head": head.state_dict(), "labels": selected_classes}, out_dir / "ucf101_video.pt")
    (out_dir / "video_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
