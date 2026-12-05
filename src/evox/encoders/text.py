"""Attention-mask-aware Transformer text encoder."""

from __future__ import annotations

import math

import torch
from torch import nn

from evox.encoders.base import BaseTextEncoder


class TextEncoder(nn.Module, BaseTextEncoder):
    """Encode integer token IDs; tokenization remains an external concern.

    Inputs are int64 token IDs ``(B,L)`` and an optional boolean valid-token
    mask ``(B,L)``. Outputs are ``(B,feature_dim)``. Hashed IDs from the Phase 06
    fallback tokenizer are treated only as categorical IDs; they have no
    pretrained semantic meaning.
    """

    def __init__(
        self,
        vocab_size: int = 30_000,
        embedding_dim: int = 128,
        feature_dim: int = 128,
        max_length: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
        pad_token_id: int = 0,
    ) -> None:
        nn.Module.__init__(self)
        BaseTextEncoder.__init__(self, feature_dim)
        dimensions = (vocab_size, embedding_dim, feature_dim, max_length, num_heads, num_layers, feedforward_dim)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in dimensions):
            raise ValueError("Text encoder dimensions and layer counts must be positive.")
        if embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if embedding_dim < 2:
            raise ValueError("embedding_dim must be at least 2 for Transformer normalization.")
        if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int) or not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id must be within [0, vocab_size).")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")
        self.vocab_size = vocab_size
        self.text_embedding_dim = embedding_dim
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_length, embedding_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(embedding_dim, feature_dim)

    def encode(
        self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 2:
            raise ValueError("Text input must be int64 token IDs with shape (B,L).")
        if inputs.dtype != torch.long:
            raise ValueError("Text token IDs must have dtype torch.int64.")
        batch, length = inputs.shape
        if batch < 1 or length < 1 or length > self.max_length:
            raise ValueError(f"Text length must be between 1 and {self.max_length}.")
        if inputs.min() < 0 or inputs.max() >= self.vocab_size:
            raise ValueError(f"Text token IDs must be within [0,{self.vocab_size}).")
        if attention_mask is None:
            attention_mask = inputs.ne(self.pad_token_id)
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.shape != inputs.shape
            or attention_mask.dtype != torch.bool
            or attention_mask.device != inputs.device
        ):
            raise ValueError("Text attention_mask must be bool (B,L) on the token device.")
        if not attention_mask.any(dim=1).all():
            raise ValueError("Every text example must contain at least one valid token.")
        positions = torch.arange(length, device=inputs.device).unsqueeze(0)
        x = self.token_embedding(inputs) + self.position_embedding(positions)
        x = self.transformer(x, src_key_padding_mask=~attention_mask)
        weights = attention_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.head(pooled)

    def forward(
        self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.encode(inputs, attention_mask)


class VocabTokenizer:
    """Vocabulary-based tokenizer built strictly from training-split texts.

    Reserves ``0`` for ``<PAD>`` and ``1`` for ``<UNK>``.
    """

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, max_vocab_size: int = 20_000, min_freq: int = 1) -> None:
        if max_vocab_size < 3:
            raise ValueError("max_vocab_size must be at least 3.")
        if min_freq < 1:
            raise ValueError("min_freq must be at least 1.")
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.token_to_id: dict[str, int] = {
            self.PAD_TOKEN: self.PAD_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }

    def fit(self, texts: list[str]) -> "VocabTokenizer":
        from collections import Counter

        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(text.lower().split())

        for token, freq in counts.most_common():
            if freq < self.min_freq:
                continue
            if len(self.token_to_id) >= self.max_vocab_size:
                break
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)
        return self

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode_batch(
        self, texts: list[str], max_length: int = 128
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not texts:
            raise ValueError("texts must be a non-empty list.")
        token_rows: list[list[int]] = []
        mask_rows: list[list[bool]] = []
        for text in texts:
            ids = [self.token_to_id.get(tok, self.UNK_ID) for tok in text.lower().split()[:max_length]]
            if not ids:
                ids = [self.UNK_ID]
            pad_len = max_length - len(ids)
            mask = [True] * len(ids) + [False] * pad_len
            ids = ids + [self.PAD_ID] * pad_len
            token_rows.append(ids)
            mask_rows.append(mask)
        return (
            torch.tensor(token_rows, dtype=torch.long),
            torch.tensor(mask_rows, dtype=torch.bool),
        )
