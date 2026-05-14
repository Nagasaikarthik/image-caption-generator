"""API integration tests using FastAPI TestClient.

These tests stub out the heavy model with a tiny custom captioner so
the test suite stays fast and doesn't need network access. The real
BLIP backend is exercised manually / in CI with caching.
"""

from __future__ import annotations

import io
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.models.inference import CaptionResult


class FakeCaptioner:
    """In-memory captioner that returns a fixed caption."""

    def __init__(self, *args, **kwargs):
        self.backend = "fake"
        self.device = torch.device("cpu")
        self.model_name = "fake-test-model"

    def caption(self, source) -> CaptionResult:
        return CaptionResult(caption="a test caption", model="fake-test-model", latency_ms=1.0)

    def caption_batch(self, sources) -> list[CaptionResult]:
        return [self.caption(s) for s in sources]


@pytest.fixture
def client():
    """Create an API test client with the captioner stubbed out."""
    with patch("src.api.main.Captioner", FakeCaptioner):
        from src.api.main import app
        with TestClient(app) as c:
            yield c


def make_png_bytes(color=(120, 200, 80), size=(64, 64)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------
# Health / root
# ----------------------------------------------------------------------
def test_root_redirects_to_docs(client):
    res = client.get("/", follow_redirects=False)
    assert res.status_code in (302, 307)
    assert "/docs" in res.headers["location"]


def test_health_returns_ok(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["backend"] == "fake"
    assert "version" in body


def test_metrics_endpoint(client):
    res = client.get("/metrics")
    assert res.status_code == 200
    # Prometheus exposition text format
    assert b"caption_api_requests_total" in res.content


# ----------------------------------------------------------------------
# /caption
# ----------------------------------------------------------------------
def test_caption_single_image(client):
    img_bytes = make_png_bytes()
    res = client.post(
        "/caption",
        files={"image": ("test.png", img_bytes, "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["caption"] == "a test caption"
    assert body["model"] == "fake-test-model"
    assert "request_id" in body
    assert "latency_ms" in body


def test_caption_request_id_in_header(client):
    img_bytes = make_png_bytes()
    res = client.post(
        "/caption",
        files={"image": ("test.png", img_bytes, "image/png")},
    )
    assert "x-request-id" in res.headers


def test_caption_rejects_non_image(client):
    res = client.post(
        "/caption",
        files={"image": ("test.txt", b"hello", "text/plain")},
    )
    assert res.status_code == 415


def test_caption_rejects_oversize_image(client):
    huge_bytes = b"\x00" * (11 * 1024 * 1024)  # 11 MB > 10 MB default limit
    res = client.post(
        "/caption",
        files={"image": ("big.png", huge_bytes, "image/png")},
    )
    assert res.status_code == 413


# ----------------------------------------------------------------------
# /caption/batch
# ----------------------------------------------------------------------
def test_caption_batch(client):
    img_bytes = make_png_bytes()
    res = client.post(
        "/caption/batch",
        files=[
            ("images", ("a.png", img_bytes, "image/png")),
            ("images", ("b.png", img_bytes, "image/png")),
            ("images", ("c.png", img_bytes, "image/png")),
        ],
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["captions"]) == 3
    assert "total_latency_ms" in body


def test_caption_batch_size_limit(client):
    img_bytes = make_png_bytes()
    files = [("images", (f"{i}.png", img_bytes, "image/png")) for i in range(20)]
    res = client.post("/caption/batch", files=files)
    assert res.status_code == 413
