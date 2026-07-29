"""Combined encoder-decoder caption model."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.encoder import CNNEncoder
from src.models.decoder import LSTMDecoderWithAttention
from src.models.transformer_decoder import TransformerDecoder


class CaptionModel(nn.Module):
    """Glue between encoder and decoder."""

    def __init__(
        self,
        vocab_size: int,
        architecture: str = "cnn_lstm",
        encoder_backbone: str = "resnet50",
        encoder_pretrained: bool = True,
        encoder_freeze: bool = True,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        attention_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        ff_dim: int = 2048,
        dropout: float = 0.5,
        max_len: int = 50,
    ) -> None:
        super().__init__()
        self.architecture = architecture

        # Everything needed to rebuild this model at load time. Saved into
        # checkpoints so inference can reconstruct the exact same shapes.
        self.hparams = {
            "vocab_size": vocab_size,
            "architecture": architecture,
            "encoder_backbone": encoder_backbone,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "attention_dim": attention_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "ff_dim": ff_dim,
            "max_len": max_len,
        }

        self.encoder = CNNEncoder(
            backbone=encoder_backbone,
            pretrained=encoder_pretrained,
            freeze=encoder_freeze,
        )
        encoder_dim = self.encoder.feature_dim

        if architecture == "cnn_lstm":
            self.decoder: nn.Module = LSTMDecoderWithAttention(
                vocab_size=vocab_size,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                encoder_dim=encoder_dim,
                attention_dim=attention_dim,
                dropout=dropout,
            )
        elif architecture == "cnn_transformer":
            self.decoder = TransformerDecoder(
                vocab_size=vocab_size,
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                ff_dim=ff_dim,
                encoder_dim=encoder_dim,
                dropout=dropout,
                max_len=max_len,
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    def forward(
        self,
        images: torch.Tensor,
        captions: torch.Tensor,
        caption_lengths: torch.Tensor,
    ):
        encoder_out = self.encoder(images)
        return self.decoder(encoder_out, captions, caption_lengths)

    @torch.no_grad()
    def generate(
        self,
        image: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_length: int = 30,
        beam_size: int = 5,
    ) -> list[int]:
        if image.dim() == 3:
            image = image.unsqueeze(0)
        encoder_out = self.encoder(image)
        return self.decoder.generate(
            encoder_out=encoder_out,
            bos_idx=bos_idx,
            eos_idx=eos_idx,
            max_length=max_length,
            beam_size=beam_size,
        )

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if not trainable_only or p.requires_grad)
