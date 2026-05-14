"""Prometheus metrics for the API."""

from __future__ import annotations

from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest


REQUEST_COUNT = Counter(
    "caption_api_requests_total",
    "Total number of requests received.",
    labelnames=("method", "path", "status"),
)

REQUEST_DURATION = Histogram(
    "caption_api_request_duration_seconds",
    "End-to-end request latency.",
    labelnames=("path",),
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
)

INFERENCE_DURATION = Histogram(
    "caption_inference_duration_seconds",
    "Model inference latency (excluding I/O).",
    labelnames=("backend",),
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)


def metrics_response() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
