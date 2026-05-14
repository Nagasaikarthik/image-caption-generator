"""LSTM decoder with Bahdanau (additive) attention.

Implements the soft-attention image captioning architecture from
"Show, Attend and Tell" (Xu et al., 2015):
    - At each step, compute attention weights over encoder spatial features
    - Use weighted context + previous word embedding as LSTM input
    - Produce next-word logits
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """Additive attention over encoder spatial features."""

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_dim, attention_dim)
        self.decoder_proj = nn.Linear(decoder_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(
        self,
        encoder_out: torch.Tensor,   # (B, P, encoder_dim)
        decoder_hidden: torch.Tensor,  # (B, decoder_dim)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (context_vector, attention_weights)."""
        att1 = self.encoder_proj(encoder_out)              # (B, P, A)
        att2 = self.decoder_proj(decoder_hidden).unsqueeze(1)  # (B, 1, A)
        scores = self.score(torch.tanh(att1 + att2)).squeeze(-1)  # (B, P)
        alpha = F.softmax(scores, dim=1)                   # (B, P)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (B, encoder_dim)
        return context, alpha


class LSTMDecoderWithAttention(nn.Module):
    """LSTM caption decoder with Bahdanau attention.

    Args:
        vocab_size:     Size of the target vocabulary.
        embed_dim:      Word embedding dimension.
        hidden_dim:     LSTM hidden state size.
        encoder_dim:    Channels in the encoder feature map (e.g. 2048).
        attention_dim:  Hidden size of the attention MLP.
        dropout:        Dropout on the projection to vocab logits.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        encoder_dim: int = 2048,
        attention_dim: int = 512,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.encoder_dim = encoder_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = BahdanauAttention(encoder_dim, hidden_dim, attention_dim)
        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, hidden_dim)

        # Initial hidden / cell states from mean encoder feature
        self.init_h = nn.Linear(encoder_dim, hidden_dim)
        self.init_c = nn.Linear(encoder_dim, hidden_dim)

        # Gating scalar that controls how much context to use
        self.f_beta = nn.Linear(hidden_dim, encoder_dim)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def init_hidden_state(self, encoder_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean_feat = encoder_out.mean(dim=1)  # (B, encoder_dim)
        return self.init_h(mean_feat), self.init_c(mean_feat)

    def forward(
        self,
        encoder_out: torch.Tensor,    # (B, P, encoder_dim)
        captions: torch.Tensor,        # (B, T) - input tokens including <bos>
        caption_lengths: torch.Tensor, # (B,)   - true lengths (ints)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Teacher-forced training forward.

        Returns:
            logits:         (B, T-1, vocab_size)
            sorted_targets: (B, T-1) - captions sorted by length, shifted
            alphas:         (B, T-1, P) - attention weights for regularization
            decode_lengths: list[int] - actual decode steps per sample
        """
        batch_size = encoder_out.size(0)
        num_pixels = encoder_out.size(1)

        # Sort by descending length (helpful for variable-length batches)
        caption_lengths, sort_idx = caption_lengths.sort(dim=0, descending=True)
        encoder_out = encoder_out[sort_idx]
        captions = captions[sort_idx]

        embeddings = self.embedding(captions)  # (B, T, embed_dim)
        h, c = self.init_hidden_state(encoder_out)

        decode_lengths = (caption_lengths - 1).tolist()
        max_t = max(decode_lengths)

        logits = torch.zeros(batch_size, max_t, self.vocab_size, device=encoder_out.device)
        alphas = torch.zeros(batch_size, max_t, num_pixels, device=encoder_out.device)

        for t in range(max_t):
            active = sum(1 for l in decode_lengths if l > t)
            if active == 0:
                break

            context, alpha = self.attention(encoder_out[:active], h[:active])
            gate = torch.sigmoid(self.f_beta(h[:active]))
            context = gate * context

            x = torch.cat([embeddings[:active, t, :], context], dim=1)
            h_new, c_new = self.lstm_cell(x, (h[:active], c[:active]))

            logits[:active, t, :] = self.fc(self.dropout(h_new))
            alphas[:active, t, :] = alpha

            h = torch.cat([h_new, h[active:]], dim=0)
            c = torch.cat([c_new, c[active:]], dim=0)

        # Shift right and slice to match decoded time dim. ``logits`` has
        # shape (B, max_t, V); targets must have shape (B, max_t).
        targets = captions[:, 1 : 1 + max_t]
        return logits, targets, alphas, decode_lengths

    @torch.no_grad()
    def generate(
        self,
        encoder_out: torch.Tensor,    # (1, P, encoder_dim)
        bos_idx: int,
        eos_idx: int,
        max_length: int = 30,
        beam_size: int = 5,
    ) -> list[int]:
        """Beam search decoding for a single image."""
        if encoder_out.size(0) != 1:
            raise ValueError("generate() expects a single image (batch=1).")

        device = encoder_out.device
        k = beam_size

        # Replicate encoder output for each beam
        encoder_out = encoder_out.expand(k, -1, -1)
        h, c = self.init_hidden_state(encoder_out)

        seqs = torch.full((k, 1), bos_idx, dtype=torch.long, device=device)
        scores = torch.zeros(k, 1, device=device)

        complete_seqs: list[list[int]] = []
        complete_scores: list[float] = []

        for step in range(max_length):
            embeddings = self.embedding(seqs[:, -1])
            context, _ = self.attention(encoder_out, h)
            gate = torch.sigmoid(self.f_beta(h))
            context = gate * context

            x = torch.cat([embeddings, context], dim=1)
            h, c = self.lstm_cell(x, (h, c))
            log_probs = F.log_softmax(self.fc(h), dim=1)  # (k, V)

            log_probs = scores + log_probs  # (k, V) - broadcasted
            if step == 0:
                # All beams identical at first step
                top_scores, top_idx = log_probs[0].topk(k, dim=0)
            else:
                top_scores, top_idx = log_probs.view(-1).topk(k, dim=0)

            beam_idx = top_idx // self.vocab_size
            word_idx = top_idx % self.vocab_size

            seqs = torch.cat([seqs[beam_idx], word_idx.unsqueeze(1)], dim=1)
            scores = top_scores.unsqueeze(1)

            incomplete = [i for i, w in enumerate(word_idx.tolist()) if w != eos_idx]
            complete = [i for i, w in enumerate(word_idx.tolist()) if w == eos_idx]

            for i in complete:
                complete_seqs.append(seqs[i].tolist())
                complete_scores.append(scores[i].item())

            k -= len(complete)
            if k == 0:
                break

            seqs = seqs[incomplete]
            scores = scores[incomplete]
            h = h[beam_idx[incomplete]]
            c = c[beam_idx[incomplete]]
            encoder_out = encoder_out[beam_idx[incomplete]]

        if not complete_seqs:
            # No EOS produced; fall back to highest-scoring partial
            idx = scores.argmax().item()
            return seqs[idx].tolist()

        best = complete_scores.index(max(complete_scores))
        return complete_seqs[best]
