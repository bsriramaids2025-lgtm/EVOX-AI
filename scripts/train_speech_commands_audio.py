"""Train and evaluate a real Speech Commands audio classifier for EVOX-AI."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import SpeechCommandsAdapter
from evox.data.loaders.audio import load_audio
from evox.encoders.audio import MultiScaleResNetAudioEncoder
from evox.evaluation.metrics import compute_classification_metrics
from evox.utils.reproducibility import set_seed


def _load_split(root: Path, samples, l2i: dict[str, int] | None = None, sample_rate: int = 16000):
    xs, ys = [], []
    if l2i is None:
        labels = sorted({s.label for s in samples})
        l2i = {l: i for i, l in enumerate(labels)}
    for s in samples:
        if s.label not in l2i:
            continue
        wav, _ = load_audio(root / s.data_ref, target_sample_rate=sample_rate)
        if wav.shape[1] < sample_rate:
            wav = nn.functional.pad(wav, (0, sample_rate - wav.shape[1]))
        else:
            wav = wav[:, :sample_rate]
        xs.append(wav)
        ys.append(l2i[s.label])
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long), l2i


def main() -> None:
    set_seed(2026)
    root = Path("data/raw/audio/speech_commands")
    adapter = SpeechCommandsAdapter(root)
    tr_s = adapter.load_samples(split="train", limit=700, seed=2026)
    va_s = adapter.load_samples(split="val", limit=175, seed=2026)
    te_s = adapter.load_samples(split="test", limit=175, seed=2026)

    x_tr, y_tr, l2i = _load_split(root, tr_s)
    x_va, y_va, _ = _load_split(root, va_s, l2i=l2i)
    x_te, y_te, _ = _load_split(root, te_s, l2i=l2i)
    labels = [k for k, _ in sorted(l2i.items(), key=lambda kv: kv[1])]

    enc = MultiScaleResNetAudioEncoder(sample_rate=16000, n_mels=64, channels=(16, 32, 64), feature_dim=64)
    head = nn.Linear(64, len(labels))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)

    best_val = -1.0
    best_state = None
    t0 = time.perf_counter()
    for _ in range(8):
        enc.train()
        head.train()
        for bx, by in loader:
            opt.zero_grad()
            crit(head(enc(bx)), by).backward()
            opt.step()

        enc.eval()
        head.eval()
        with torch.no_grad():
            va_preds = head(enc(x_va)).argmax(dim=-1).tolist()
        va_acc = compute_classification_metrics(y_va.tolist(), va_preds)["accuracy"]
        if va_acc > best_val:
            best_val = va_acc
            best_state = {"encoder": {k: v.clone() for k, v in enc.state_dict().items()}, "head": {k: v.clone() for k, v in head.state_dict().items()}}
    train_sec = time.perf_counter() - t0

    if best_state is not None:
        enc.load_state_dict(best_state["encoder"])
        head.load_state_dict(best_state["head"])

    enc.eval()
    head.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        te_preds = head(enc(x_te)).argmax(dim=-1).tolist()
    infer_ms = ((time.perf_counter() - t1) / max(1, len(x_te))) * 1000.0
    metrics = compute_classification_metrics(y_te.tolist(), te_preds, average="macro")
    metrics["best_val_accuracy"] = best_val
    metrics["training_seconds"] = train_sec
    metrics["avg_inference_ms_per_sample"] = infer_ms
    metrics["num_classes"] = len(labels)

    out_dir = Path("experiments/phase28")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": enc.state_dict(), "head": head.state_dict(), "labels": labels}, out_dir / "speech_commands_audio.pt")
    (out_dir / "audio_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
