"""Inference module — production caption generation.

This module provides a single ``Captioner`` class that wraps either:
  1. The pre-trained BLIP model from HuggingFace (default, works out
     of the box with strong real-world performance), OR
  2. A custom-trained CaptionModel checkpoint (CNN-LSTM or
     CNN-Transformer) for users who have trained their own model.

The class exposes a unified ``caption(image)`` and ``caption_batch(images)``
API so the FastAPI server doesn't need to know which backend is in use.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class CaptionResult:
    """Single caption result with metadata."""

    caption: str
    model: str
    latency_ms: float
    confidence: float | None = None


class Captioner:
    """Unified caption generator with pluggable backend.

    Args:
        backend: 'blip' | 'cnn_lstm' | 'cnn_transformer'
        device:  'cuda', 'cpu', or 'mps'. If None, auto-selects.
        blip_model: HuggingFace model id (only used when backend='blip').
        checkpoint_path: Path to .pt checkpoint (only for custom models).
        tokenizer_path: Path to tokenizer.json (only for custom models).
        beam_size, max_length, min_length: Generation parameters.
    """

    def __init__(
        self,
        backend: str = "blip",
        device: str | None = None,
        blip_model: str = "Salesforce/blip-image-captioning-base",
        checkpoint_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        beam_size: int = 5,
        max_length: int = 30,
        min_length: int = 5,
        repetition_penalty: float = 1.2,
    ) -> None:
        self.backend = backend
        self.beam_size = beam_size
        self.max_length = max_length
        self.min_length = min_length
        self.repetition_penalty = repetition_penalty

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if backend == "blip":
            self._init_blip(blip_model)
        elif backend in ("cnn_lstm", "cnn_transformer"):
            if checkpoint_path is None or tokenizer_path is None:
                raise ValueError(
                    f"backend={backend} requires checkpoint_path and tokenizer_path."
                )
            self._init_custom(backend, checkpoint_path, tokenizer_path)
        else:
            raise ValueError(f"Unknown backend: {backend}")

        logger.info(
            "Captioner initialized: backend=%s device=%s", backend, self.device
        )

    # ------------------------------------------------------------------
    # Backend initialization
    # ------------------------------------------------------------------
    def _init_blip(self, model_id: str) -> None:
        """Load HuggingFace BLIP model + processor."""
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.model_name = model_id

    def _init_custom(
        self,
        architecture: str,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
    ) -> None:
        """Load a self-trained CaptionModel checkpoint."""
        from src.data.tokenizer import CaptionTokenizer
        from src.models.caption_model import CaptionModel

        self.tokenizer = CaptionTokenizer.load(tokenizer_path)

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        cfg = ckpt.get("config", {})

        self.model = CaptionModel(
            vocab_size=self.tokenizer.vocab_size,
            architecture=architecture,
            encoder_backbone=cfg.get("encoder_backbone", "resnet50"),
            encoder_pretrained=False,
            encoder_freeze=False,
            embed_dim=cfg.get("embed_dim", 512),
            hidden_dim=cfg.get("hidden_dim", 512),
            attention_dim=cfg.get("attention_dim", 512),
            num_heads=cfg.get("num_heads", 8),
            num_layers=cfg.get("num_layers", 6),
            ff_dim=cfg.get("ff_dim", 2048),
            dropout=0.0,
            # Must match training: PositionalEncoding registers a (1, max_len, D)
            # buffer, so a mismatch fails load_state_dict for cnn_transformer.
            max_len=cfg.get("max_len", 50),
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        from src.data.preprocessing import build_eval_transform
        self.transform = build_eval_transform(image_size=cfg.get("image_size", 224))
        self.model_name = f"{architecture}-custom"

    # ------------------------------------------------------------------
    # Image loading utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _load_image(source) -> Image.Image:
        """Load a PIL image from a path, bytes, or PIL.Image."""
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if isinstance(source, (str, Path)):
            return Image.open(source).convert("RGB")
        if isinstance(source, (bytes, bytearray)):
            return Image.open(io.BytesIO(source)).convert("RGB")
        raise TypeError(f"Unsupported image source type: {type(source)}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @torch.no_grad()
    def caption(self, image) -> CaptionResult:
        """Generate a caption for a single image."""
        img = self._load_image(image)
        start = time.perf_counter()

        if self.backend == "blip":
            inputs = self.processor(img, return_tensors="pt").to(self.device)
            output = self.model.generate(
                **inputs,
                max_length=self.max_length,
                min_length=self.min_length,
                num_beams=self.beam_size,
                repetition_penalty=self.repetition_penalty,
                early_stopping=True,
            )
            caption = self.processor.decode(output[0], skip_special_tokens=True)
        else:
            tensor = self.transform(img).to(self.device)
            token_ids = self.model.generate(
                image=tensor,
                bos_idx=self.tokenizer.bos_id,
                eos_idx=self.tokenizer.eos_id,
                max_length=self.max_length,
                beam_size=self.beam_size,
            )
            caption = self.tokenizer.decode(token_ids)

        latency_ms = (time.perf_counter() - start) * 1000
        return CaptionResult(
            caption=caption.strip(),
            model=self.model_name,
            latency_ms=latency_ms,
        )

    @torch.no_grad()
    def caption_batch(self, images: Iterable) -> list[CaptionResult]:
        """Generate captions for a batch of images."""
        pil_images = [self._load_image(im) for im in images]
        start = time.perf_counter()

        if self.backend == "blip":
            inputs = self.processor(pil_images, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_length=self.max_length,
                min_length=self.min_length,
                num_beams=self.beam_size,
                repetition_penalty=self.repetition_penalty,
                early_stopping=True,
            )
            captions = self.processor.batch_decode(outputs, skip_special_tokens=True)
        else:
            captions = []
            for im in pil_images:
                tensor = self.transform(im).to(self.device)
                token_ids = self.model.generate(
                    image=tensor,
                    bos_idx=self.tokenizer.bos_id,
                    eos_idx=self.tokenizer.eos_id,
                    max_length=self.max_length,
                    beam_size=self.beam_size,
                )
                captions.append(self.tokenizer.decode(token_ids))

        total_ms = (time.perf_counter() - start) * 1000
        per_image_ms = total_ms / max(len(pil_images), 1)
        return [
            CaptionResult(caption=c.strip(), model=self.model_name, latency_ms=per_image_ms)
            for c in captions
        ]
