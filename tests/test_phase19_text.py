from pathlib import Path

import torch

from evox.encoders.text import AdvancedTextEncoder, AdvancedVocabTokenizer
from evox.learning.ssl import TextRepresentationConfig, mask_text_tokens


def test_text_representation_config_yaml() -> None:
    cfg = TextRepresentationConfig.from_yaml("configs/text_representation.yaml")
    assert cfg.encoder == "advanced_transformer"
    assert cfg.pooling == "cls"
    assert cfg.mask_prob == 0.15


def test_advanced_tokenizer_and_encoder(tmp_path: Path) -> None:
    tok = AdvancedVocabTokenizer(max_vocab_size=100, min_freq=1).fit(["world news today", "sports match"])
    vocab_file = tmp_path / "vocab.json"
    tok.save_vocab(str(vocab_file))
    restored = AdvancedVocabTokenizer.load_vocab(str(vocab_file))
    assert restored.vocab_size == tok.vocab_size

    ids, mask = restored.encode_batch(["world unknown_tok", "sports"], max_length=10)
    assert ids.shape == (2, 10)
    assert ids[0, 0].item() == AdvancedVocabTokenizer.CLS_ID

    enc = AdvancedTextEncoder(vocab_size=restored.vocab_size, embedding_dim=16, feature_dim=32, max_length=10, num_heads=2, num_layers=1, feedforward_dim=32, pooling="cls")
    masked_x, mlm_y = mask_text_tokens(ids, mask, mask_token_id=restored.MASK_ID)
    seq = enc.encode_sequence(masked_x, mask)
    assert seq.shape == (2, 10, 16)
    pooled = enc(ids, mask)
    assert pooled.shape == (2, 32)
    pooled.sum().backward()
