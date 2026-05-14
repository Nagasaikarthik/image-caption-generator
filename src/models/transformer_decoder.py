"""Transformer caption decoder.

Multi-head self-attention decoder that conditions on the encoder feature
map. Uses pre-norm transformer blocks with causal masking on the caption
tokens and full attention to the image features.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerDecoder(nn.Module):
    """Transformer decoder with cross-attention to encoder features."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        ff_dim: int = 2048,
        encoder_dim: int = 2048,
        dropout: float = 0.1,
        max_len: int = 50,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoding = PositionalEncoding(embed_dim, max_len=max_len)

        # Project encoder features to decoder dimension
        self.encoder_proj = nn.Linear(encoder_dim, embed_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm: more stable training
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, vocab_size)

        # Tie input embedding and output projection (helps generalization)
        self.fc.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc.bias)
        nn.init.xavier_uniform_(self.encoder_proj.weight)
        nn.init.zeros_(self.encoder_proj.bias)

    @staticmethod
    def causal_mask(size: int, device: torch.device) -> torch.Tensor:
        """Standard causal (upper-triangular) mask: True = mask out."""
        return torch.triu(torch.ones(size, size, device=device, dtype=torch.bool), diagonal=1)

    def forward(
        self,
        encoder_out: torch.Tensor,   # (B, P, encoder_dim)
        captions: torch.Tensor,       # (B, T) including <bos>
        caption_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, None, list[int]]:
        """Returns (logits, targets, alphas=None, decode_lengths)."""
        memory = self.encoder_proj(encoder_out)  # (B, P, D)

        # Use all tokens except the last as decoder input; predict shifted target
        tgt_in = captions[:, :-1]
        tgt = captions[:, 1:]

        x = self.embedding(tgt_in) * math.sqrt(self.embed_dim)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        T = tgt_in.size(1)
        causal = self.causal_mask(T, encoder_out.device)

        # Padding mask for the target sequence (True at pad positions)
        if caption_lengths is not None:
            seq_lens = (caption_lengths - 1).clamp(min=1)
            tgt_key_padding = (
                torch.arange(T, device=encoder_out.device)[None, :] >= seq_lens[:, None]
            )
        else:
            tgt_key_padding = None

        out = self.transformer(
            tgt=x,
            memory=memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_key_padding,
        )
        logits = self.fc(out)  # (B, T, V)

        decode_lengths = ((caption_lengths - 1).tolist() if caption_lengths is not None
                         else [T] * encoder_out.size(0))

        return logits, tgt, None, decode_lengths

    @torch.no_grad()
    def generate(
        self,
        encoder_out: torch.Tensor,   # (1, P, encoder_dim)
        bos_idx: int,
        eos_idx: int,
        max_length: int = 30,
        beam_size: int = 5,
    ) -> list[int]:
        """Beam search decoding."""
        if encoder_out.size(0) != 1:
            raise ValueError("generate() expects a single image (batch=1).")

        device = encoder_out.device
        memory = self.encoder_proj(encoder_out)              # (1, P, D)
        memory = memory.expand(beam_size, -1, -1).contiguous()

        seqs = torch.full((beam_size, 1), bos_idx, dtype=torch.long, device=device)
        scores = torch.zeros(beam_size, device=device)
        finished = torch.zeros(beam_size, dtype=torch.bool, device=device)

        for step in range(max_length):
            x = self.embedding(seqs) * math.sqrt(self.embed_dim)
            x = self.pos_encoding(x)
            T = seqs.size(1)
            causal = self.causal_mask(T, device)
            out = self.transformer(tgt=x, memory=memory, tgt_mask=causal)
            log_probs = F.log_softmax(self.fc(out[:, -1, :]), dim=-1)  # (k, V)

            # Mask continued growth on finished beams
            log_probs[finished] = -float("inf")
            log_probs[finished, eos_idx] = 0.0  # keep finished score stable

            log_probs = scores.unsqueeze(1) + log_probs   # (k, V)

            if step == 0:
                top_scores, top_idx = log_probs[0].topk(beam_size)
            else:
                top_scores, top_idx = log_probs.view(-1).topk(beam_size)

            beam_idx = top_idx // self.vocab_size
            word_idx = top_idx % self.vocab_size

            seqs = torch.cat([seqs[beam_idx], word_idx.unsqueeze(1)], dim=1)
            scores = top_scores
            finished = finished[beam_idx] | (word_idx == eos_idx)

            if finished.all():
                break

        # Length normalization to discourage trivially short outputs
        lengths = (seqs != eos_idx).sum(dim=1).clamp(min=1).float()
        normalized = scores / lengths
        best = int(normalized.argmax().item())
        return seqs[best].tolist()
