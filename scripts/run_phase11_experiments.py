"""Controlled Phase 11 baseline-vs-improved experiments for EVOX-AI."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evox.data.adapters import AGNewsAdapter, CIFAR10Adapter, SpeechCommandsAdapter
from evox.data.loaders.audio import load_audio
from evox.encoders.audio import AudioEncoder, LogMelAudioEncoder
from evox.encoders.image import ImageAugmenter, ImageEncoder
from evox.encoders.text import TextEncoder, VocabTokenizer
from evox.evaluation.metrics import compute_classification_metrics
from evox.utils.reproducibility import set_seed


def _train_eval_classifier(
    encoder: nn.Module,
    num_classes: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    augmenter: nn.Module | None = None,
    use_scheduler: bool = False,
) -> dict:
    device = torch.device("cpu")
    head = nn.Linear(encoder.embedding_dim, num_classes).to(device)
    encoder = encoder.to(device)
    params = list(encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if use_scheduler
        else None
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    for _ in range(epochs):
        encoder.train()
        head.train()
        if augmenter is not None:
            augmenter.train()
        for batch in train_loader:
            optimizer.zero_grad()
            if len(batch) == 2:
                x, y = batch
                if augmenter is not None:
                    x = augmenter(x)
                feats = encoder(x)
            else:
                x, mask, y = batch
                feats = encoder(x, mask)
            logits = head(feats)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        encoder.eval()
        head.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 2:
                    x, y = batch
                    feats = encoder(x)
                else:
                    x, mask, y = batch
                    feats = encoder(x, mask)
                preds = head(feats).argmax(dim=-1)
                val_preds.extend(preds.tolist())
                val_targets.extend(y.tolist())
        val_acc = compute_classification_metrics(val_targets, val_preds)["accuracy"]
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {
                "encoder": {k: v.clone() for k, v in encoder.state_dict().items()},
                "head": {k: v.clone() for k, v in head.state_dict().items()},
            }

    train_time = time.perf_counter() - t0
    if best_state is not None:
        encoder.load_state_dict(best_state["encoder"])
        head.load_state_dict(best_state["head"])

    encoder.eval()
    head.eval()
    test_preds, test_targets = [], []
    t1 = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 2:
                x, y = batch
                feats = encoder(x)
            else:
                x, mask, y = batch
                feats = encoder(x, mask)
            preds = head(feats).argmax(dim=-1)
            test_preds.extend(preds.tolist())
            test_targets.extend(y.tolist())
    infer_time = time.perf_counter() - t1

    metrics = compute_classification_metrics(test_targets, test_preds, average="macro")
    return {
        "metrics": metrics,
        "best_val_accuracy": best_val_acc,
        "training_seconds": train_time,
        "test_inference_seconds": infer_time,
        "parameter_count": sum(p.numel() for p in params),
    }


def run_cifar10() -> dict:
    set_seed(2026)
    adapter = CIFAR10Adapter("data/raw/images/cifar10")
    train_pairs = adapter.load_tensors(split="train", limit=1000, seed=2026)
    test_pairs = adapter.load_tensors(split="test", limit=500, seed=2026)

    x_all = torch.stack([t.float() / 255.0 for _, t in train_pairs])
    y_all = torch.tensor([s.label for s, _ in train_pairs], dtype=torch.long)
    x_tr, y_tr = x_all[:800], y_all[:800]
    x_va, y_va = x_all[800:], y_all[800:]

    x_te = torch.stack([t.float() / 255.0 for _, t in test_pairs])
    y_te = torch.tensor([s.label for s, _ in test_pairs], dtype=torch.long)

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=64)
    te_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=64)

    baseline = _train_eval_classifier(
        ImageEncoder(input_size=(32, 32), channels=(32, 64, 128), feature_dim=128),
        10,
        tr_loader,
        va_loader,
        te_loader,
        epochs=3,
        lr=1e-3,
    )
    improved = _train_eval_classifier(
        ImageEncoder(
            input_size=(32, 32),
            channels=(32, 64, 128),
            feature_dim=128,
            use_batchnorm=True,
            use_residual=True,
        ),
        10,
        tr_loader,
        va_loader,
        te_loader,
        epochs=10,
        lr=2e-3,
        augmenter=ImageAugmenter(padding=4, flip_prob=0.5),
        use_scheduler=True,
    )
    return {"dataset": "cifar10", "baseline": baseline, "improved": improved}


def run_ag_news() -> dict:
    set_seed(2026)
    adapter = AGNewsAdapter("data/raw/text/ag_news")
    train_samples = adapter.load_samples(split="train", limit=1000, seed=2026)
    test_samples = adapter.load_samples(split="test", limit=500, seed=2026)

    tr_texts = [s.text for s in train_samples[:800]]
    tr_labels = torch.tensor([s.label for s in train_samples[:800]], dtype=torch.long)
    va_texts = [s.text for s in train_samples[800:]]
    va_labels = torch.tensor([s.label for s in train_samples[800:]], dtype=torch.long)
    te_texts = [s.text for s in test_samples]
    te_labels = torch.tensor([s.label for s in test_samples], dtype=torch.long)

    tok = VocabTokenizer(max_vocab_size=5000, min_freq=1).fit(tr_texts)
    x_tr, m_tr = tok.encode_batch(tr_texts, max_length=64)
    x_va, m_va = tok.encode_batch(va_texts, max_length=64)
    x_te, m_te = tok.encode_batch(te_texts, max_length=64)

    tr_loader = DataLoader(TensorDataset(x_tr, m_tr, tr_labels), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_va, m_va, va_labels), batch_size=64)
    te_loader = DataLoader(TensorDataset(x_te, m_te, te_labels), batch_size=64)

    improved = _train_eval_classifier(
        TextEncoder(
            vocab_size=tok.vocab_size,
            embedding_dim=64,
            feature_dim=64,
            max_length=64,
            num_heads=4,
            num_layers=2,
            feedforward_dim=128,
        ),
        4,
        tr_loader,
        va_loader,
        te_loader,
        epochs=6,
        lr=2e-3,
        use_scheduler=True,
    )
    return {"dataset": "ag_news", "improved": improved}


def run_speech_commands() -> dict:
    set_seed(2026)
    root = Path("data/raw/audio/speech_commands")
    adapter = SpeechCommandsAdapter(root)
    tr_s = adapter.load_samples(split="train", limit=350, seed=2026)
    va_s = adapter.load_samples(split="val", limit=175, seed=2026)
    te_s = adapter.load_samples(split="test", limit=175, seed=2026)

    labels = sorted({s.label for s in tr_s})
    l2i = {l: i for i, l in enumerate(labels)}

    def _load_tensors(samples):
        xs, ys = [], []
        for s in samples:
            if s.label not in l2i:
                continue
            wav, _ = load_audio(root / s.data_ref, target_sample_rate=16000)
            if wav.shape[1] < 16000:
                wav = nn.functional.pad(wav, (0, 16000 - wav.shape[1]))
            else:
                wav = wav[:, :16000]
            xs.append(wav)
            ys.append(l2i[s.label])
        return torch.stack(xs), torch.tensor(ys, dtype=torch.long)

    x_tr, y_tr = _load_tensors(tr_s)
    x_va, y_va = _load_tensors(va_s)
    x_te, y_te = _load_tensors(te_s)

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=32)
    te_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=32)

    baseline = _train_eval_classifier(
        AudioEncoder(input_channels=1, channels=(16, 32, 64), feature_dim=64),
        len(labels),
        tr_loader,
        va_loader,
        te_loader,
        epochs=3,
        lr=1e-3,
    )
    improved = _train_eval_classifier(
        LogMelAudioEncoder(channels=(32, 64, 128), feature_dim=64),
        len(labels),
        tr_loader,
        va_loader,
        te_loader,
        epochs=8,
        lr=2e-3,
        use_scheduler=True,
    )
    return {"dataset": "speech_commands", "baseline": baseline, "improved": improved}


if __name__ == "__main__":
    results = {
        "cifar10": run_cifar10(),
        "ag_news": run_ag_news(),
        "speech_commands": run_speech_commands(),
        "ucf101": {"status": "not_executed", "reason": "opencv-python not installed in local CPU environment"},
    }
    out_dir = Path("experiments/phase11")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
