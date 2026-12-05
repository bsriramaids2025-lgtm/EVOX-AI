import torch

from evox.encoders.audio import LogMelAudioEncoder
from evox.encoders.image import ImageAugmenter, ImageEncoder
from evox.encoders.text import TextEncoder, VocabTokenizer
from evox.encoders.video import VideoEncoder


def test_image_encoder_batchnorm_residual_and_augmenter() -> None:
    enc = ImageEncoder(
        input_size=(32, 32),
        channels=(16, 32),
        feature_dim=64,
        use_batchnorm=True,
        use_residual=True,
    )
    aug = ImageAugmenter(padding=4, flip_prob=0.5)
    aug.train()
    x = torch.rand(4, 3, 32, 32)
    x_aug = aug(x)
    assert x_aug.shape == x.shape

    out = enc(x_aug)
    assert out.shape == (4, 64)
    out.sum().backward()


def test_vocab_tokenizer_and_text_encoder() -> None:
    tok = VocabTokenizer(max_vocab_size=100, min_freq=1).fit(["hello world", "evox ai"])
    ids, mask = tok.encode_batch(["hello unknown_tok", "evox"], max_length=8)
    assert ids.shape == (2, 8)
    assert mask.shape == (2, 8)
    assert ids[0, 1].item() == VocabTokenizer.UNK_ID

    enc = TextEncoder(vocab_size=tok.vocab_size, embedding_dim=16, feature_dim=32, max_length=8, num_heads=2, num_layers=1, feedforward_dim=32)
    out = enc(ids, mask)
    assert out.shape == (2, 32)
    out.sum().backward()


def test_logmel_audio_encoder_forward_backward() -> None:
    enc = LogMelAudioEncoder(channels=(8, 16), feature_dim=32)
    wav = torch.randn(2, 1, 16000)
    mask = torch.ones(2, 16000, dtype=torch.bool)
    out = enc(wav, mask)
    assert out.shape == (2, 32)
    out.sum().backward()


def test_video_encoder_temporal_modeling() -> None:
    frame_enc = ImageEncoder(input_size=(32, 32), channels=(8, 16), feature_dim=32, use_batchnorm=True)
    vid_enc = VideoEncoder(frame_enc, temporal_modeling=True)
    frames = torch.rand(2, 4, 3, 32, 32)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    out = vid_enc(frames, mask)
    assert out.shape == (2, 32)
    out.sum().backward()
