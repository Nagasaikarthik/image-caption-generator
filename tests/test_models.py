"""Model tests - exercise architectures end-to-end without pretrained weights."""

import pytest
import torch

from src.models.caption_model import CaptionModel
from src.models.decoder import BahdanauAttention, LSTMDecoderWithAttention
from src.models.transformer_decoder import PositionalEncoding, TransformerDecoder


# ----------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------
def test_encoder_output_shape():
    """Encoder should produce (B, P, feature_dim)."""
    from src.models.encoder import CNNEncoder

    enc = CNNEncoder(backbone="resnet50", pretrained=False, freeze=True)
    x = torch.randn(2, 3, 224, 224)
    out = enc(x)
    assert out.shape == (2, 49, 2048)  # 7x7 spatial map = 49 pixels


def test_encoder_invalid_backbone_raises():
    from src.models.encoder import CNNEncoder
    with pytest.raises(ValueError):
        CNNEncoder(backbone="not_a_real_backbone", pretrained=False)


def test_encoder_freeze_disables_grads():
    from src.models.encoder import CNNEncoder
    enc = CNNEncoder(backbone="resnet50", pretrained=False, freeze=True)
    assert all(not p.requires_grad for p in enc.backbone.parameters())


def test_encoder_fine_tune_unfreezes_last_layers():
    from src.models.encoder import CNNEncoder
    enc = CNNEncoder(backbone="resnet50", pretrained=False, freeze=True)
    enc.fine_tune(True, num_layers=2)
    # At least some params should now require grad
    assert any(p.requires_grad for p in enc.backbone.parameters())


# ----------------------------------------------------------------------
# Bahdanau attention
# ----------------------------------------------------------------------
def test_bahdanau_attention_shapes():
    att = BahdanauAttention(encoder_dim=128, decoder_dim=64, attention_dim=32)
    encoder_out = torch.randn(4, 49, 128)
    decoder_hidden = torch.randn(4, 64)
    context, alpha = att(encoder_out, decoder_hidden)
    assert context.shape == (4, 128)
    assert alpha.shape == (4, 49)


def test_bahdanau_attention_weights_sum_to_one():
    att = BahdanauAttention(encoder_dim=128, decoder_dim=64, attention_dim=32)
    encoder_out = torch.randn(2, 49, 128)
    decoder_hidden = torch.randn(2, 64)
    _, alpha = att(encoder_out, decoder_hidden)
    sums = alpha.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


# ----------------------------------------------------------------------
# LSTM decoder
# ----------------------------------------------------------------------
def test_lstm_decoder_forward_shapes():
    decoder = LSTMDecoderWithAttention(
        vocab_size=100, embed_dim=32, hidden_dim=32, encoder_dim=128, attention_dim=16
    )
    encoder_out = torch.randn(2, 16, 128)
    captions = torch.randint(1, 100, (2, 10))
    lengths = torch.tensor([10, 8])
    logits, targets, alphas, decode_lengths = decoder(encoder_out, captions, lengths)

    assert logits.dim() == 3
    assert logits.size(0) == 2
    assert logits.size(2) == 100  # vocab size
    assert targets.size(0) == 2
    assert alphas.size(2) == 16   # num pixels
    assert len(decode_lengths) == 2


def test_lstm_decoder_generate_returns_token_ids():
    decoder = LSTMDecoderWithAttention(
        vocab_size=50, embed_dim=16, hidden_dim=16, encoder_dim=64, attention_dim=8
    )
    encoder_out = torch.randn(1, 9, 64)
    ids = decoder.generate(encoder_out, bos_idx=1, eos_idx=2, max_length=10, beam_size=3)
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    assert ids[0] == 1  # starts with BOS


def test_lstm_decoder_generate_rejects_batched_input():
    decoder = LSTMDecoderWithAttention(
        vocab_size=50, embed_dim=16, hidden_dim=16, encoder_dim=64, attention_dim=8
    )
    encoder_out = torch.randn(2, 9, 64)  # batch of 2
    with pytest.raises(ValueError):
        decoder.generate(encoder_out, bos_idx=1, eos_idx=2)


# ----------------------------------------------------------------------
# Transformer decoder
# ----------------------------------------------------------------------
def test_positional_encoding_shape():
    pe = PositionalEncoding(d_model=64, max_len=100)
    x = torch.randn(2, 50, 64)
    out = pe(x)
    assert out.shape == x.shape


def test_transformer_decoder_forward_shapes():
    dec = TransformerDecoder(
        vocab_size=100, embed_dim=32, num_heads=4, num_layers=2, ff_dim=64, encoder_dim=128
    )
    encoder_out = torch.randn(2, 16, 128)
    captions = torch.randint(1, 100, (2, 10))
    lengths = torch.tensor([10, 8])
    logits, targets, alphas, _ = dec(encoder_out, captions, lengths)

    assert logits.shape == (2, 9, 100)  # T-1 because last token has no target
    assert targets.shape == (2, 9)
    assert alphas is None  # transformer decoder doesn't return spatial alphas


def test_transformer_decoder_causal_mask_is_upper_triangular():
    mask = TransformerDecoder.causal_mask(5, torch.device("cpu"))
    assert mask.shape == (5, 5)
    # Upper triangle (excluding diagonal) should be True (masked)
    assert mask[0, 1].item() is True
    assert mask[1, 0].item() is False
    assert mask[0, 0].item() is False  # diagonal not masked


def test_transformer_decoder_generate():
    dec = TransformerDecoder(
        vocab_size=50, embed_dim=16, num_heads=4, num_layers=2, ff_dim=32, encoder_dim=64
    )
    encoder_out = torch.randn(1, 9, 64)
    ids = dec.generate(encoder_out, bos_idx=1, eos_idx=2, max_length=10, beam_size=3)
    assert isinstance(ids, list)
    assert ids[0] == 1


# ----------------------------------------------------------------------
# Combined CaptionModel
# ----------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["cnn_lstm", "cnn_transformer"])
def test_caption_model_forward(arch):
    model = CaptionModel(
        vocab_size=100,
        architecture=arch,
        encoder_pretrained=False,
        embed_dim=32,
        hidden_dim=32,
        attention_dim=16,
        num_heads=4,
        num_layers=2,
        ff_dim=64,
    )
    images = torch.randn(2, 3, 224, 224)
    captions = torch.randint(1, 100, (2, 10))
    lengths = torch.tensor([10, 8])
    logits, _, _, _ = model(images, captions, lengths)
    assert logits.size(0) == 2
    assert logits.size(-1) == 100


def test_caption_model_unknown_arch_raises():
    with pytest.raises(ValueError):
        CaptionModel(vocab_size=10, architecture="bogus_arch", encoder_pretrained=False)


def test_caption_model_num_parameters():
    model = CaptionModel(
        vocab_size=100, architecture="cnn_lstm", encoder_pretrained=False,
        embed_dim=32, hidden_dim=32, attention_dim=16
    )
    n = model.num_parameters(trainable_only=True)
    assert n > 0
