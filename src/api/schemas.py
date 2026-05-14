"""Pydantic request/response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CaptionResponse(BaseModel):
    """Single caption response."""

    caption: str = Field(..., description="Generated image caption")
    model: str = Field(..., description="Backend model identifier")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    request_id: str = Field(..., description="Unique request identifier")


class BatchCaptionResponse(BaseModel):
    """Batch caption response."""

    captions: list[CaptionResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    backend: str
    device: str
    version: str


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None
