"""Shared pytest fixtures."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

# Make src importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def synthetic_image_bytes() -> bytes:
    """A small synthetic 64x64 RGB image as PNG bytes."""
    img = Image.new("RGB", (64, 64), color=(120, 200, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def synthetic_image() -> Image.Image:
    return Image.new("RGB", (224, 224), color=(120, 200, 80))


@pytest.fixture
def small_tokenizer():
    from src.data.tokenizer import CaptionTokenizer
    captions = [
        "a red circle on blue background",
        "a green square next to red triangle",
        "blue circles and yellow squares",
        "a triangle in the middle of the image",
    ]
    return CaptionTokenizer.build(captions, vocab_size=100, min_freq=1)


@pytest.fixture
def device() -> torch.device:
    return torch.device("cpu")
