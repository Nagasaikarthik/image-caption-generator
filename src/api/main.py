"""FastAPI application for image captioning.

Endpoints:
    POST /caption          single image -> caption
    POST /caption/batch    multiple images -> captions
    GET  /health           liveness probe
    GET  /metrics          Prometheus metrics
    GET  /                 redirect to /docs

Run with:
    uvicorn src.api.main:app --reload --port 8000
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response

from src.api.dependencies import settings
from src.api.schemas import (
    BatchCaptionResponse,
    CaptionResponse,
    ErrorResponse,
    HealthResponse,
)
from src.models.inference import Captioner
from src.monitoring.prometheus_metrics import (
    REQUEST_COUNT,
    REQUEST_DURATION,
    INFERENCE_DURATION,
    metrics_response,
)
from src.utils.logger import configure_logging, get_logger

# ----------------------------------------------------------------------
# Lifespan: load model at startup
# ----------------------------------------------------------------------
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(level=settings.log_level, json_format=settings.log_json)
    logger = get_logger(__name__)
    logger.info("api.startup", backend=settings.backend, device=settings.device)

    device = None if settings.device == "auto" else settings.device
    state["captioner"] = Captioner(
        backend=settings.backend,
        device=device,
        blip_model=settings.blip_model,
        checkpoint_path=settings.checkpoint_path,
        tokenizer_path=settings.tokenizer_path,
        beam_size=settings.beam_size,
        max_length=settings.max_length,
        min_length=settings.min_length,
    )
    logger.info("api.model_loaded")
    yield
    logger.info("api.shutdown")
    state.clear()


app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description=(
        "Production image captioning API. Send an image and receive a "
        "natural-language caption. Uses BLIP by default; supports custom "
        "CNN-LSTM and CNN-Transformer checkpoints."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# Middleware: request id + metrics
# ----------------------------------------------------------------------
@app.middleware("http")
async def add_request_metrics(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()

    response = await call_next(request)

    elapsed = time.perf_counter() - start
    REQUEST_COUNT.labels(
        method=request.method,
        path=request.url.path,
        status=response.status_code,
    ).inc()
    REQUEST_DURATION.labels(path=request.url.path).observe(elapsed)
    response.headers["x-request-id"] = request_id
    return response


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
async def _read_upload(upload: UploadFile) -> bytes:
    """Read uploaded file and validate size/type."""
    if upload.content_type and not upload.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type: {upload.content_type}. Expected image/*.",
        )

    data = await upload.read()
    size_mb = len(data) / (1024 * 1024)
    if size_mb > settings.max_image_size_mb:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image too large: {size_mb:.2f} MB (max {settings.max_image_size_mb} MB)",
        )
    return data


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    captioner: Captioner = state["captioner"]
    return HealthResponse(
        status="ok",
        backend=captioner.backend,
        device=str(captioner.device),
        version=settings.api_version,
    )


@app.get("/metrics", tags=["system"])
async def metrics() -> Response:
    return metrics_response()


@app.post(
    "/caption",
    response_model=CaptionResponse,
    responses={
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    tags=["captioning"],
)
async def caption_image(request: Request, image: UploadFile = File(...)) -> CaptionResponse:
    """Generate a caption for a single uploaded image."""
    request_id = request.state.request_id
    logger = get_logger(__name__).bind(request_id=request_id)
    logger.info("caption.request", filename=image.filename)

    data = await _read_upload(image)

    captioner: Captioner = state["captioner"]
    start = time.perf_counter()
    try:
        result = captioner.caption(data)
    except Exception as exc:  # noqa: BLE001
        logger.exception("caption.failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        )
    INFERENCE_DURATION.labels(backend=captioner.backend).observe(
        time.perf_counter() - start
    )

    logger.info("caption.done", caption=result.caption, latency_ms=result.latency_ms)
    return CaptionResponse(
        caption=result.caption,
        model=result.model,
        latency_ms=round(result.latency_ms, 2),
        request_id=request_id,
    )


@app.post(
    "/caption/batch",
    response_model=BatchCaptionResponse,
    tags=["captioning"],
)
async def caption_batch(
    request: Request,
    images: list[UploadFile] = File(...),
) -> BatchCaptionResponse:
    """Generate captions for multiple uploaded images."""
    request_id = request.state.request_id
    logger = get_logger(__name__).bind(request_id=request_id)

    if len(images) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Batch size {len(images)} exceeds max {settings.max_batch_size}",
        )

    blobs = [await _read_upload(img) for img in images]
    captioner: Captioner = state["captioner"]

    start = time.perf_counter()
    try:
        results = captioner.caption_batch(blobs)
    except Exception as exc:  # noqa: BLE001
        logger.exception("caption_batch.failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference failed: {exc}",
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    INFERENCE_DURATION.labels(backend=captioner.backend).observe(elapsed_ms / 1000)

    return BatchCaptionResponse(
        captions=[
            CaptionResponse(
                caption=r.caption,
                model=r.model,
                latency_ms=round(r.latency_ms, 2),
                request_id=request_id,
            )
            for r in results
        ],
        total_latency_ms=round(elapsed_ms, 2),
    )


# ----------------------------------------------------------------------
# Global exception handler
# ----------------------------------------------------------------------
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", None)
    logger = get_logger(__name__).bind(request_id=request_id)
    logger.exception("api.unhandled_error", error=str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="internal_server_error",
            detail=str(exc),
            request_id=request_id,
        ).model_dump(),
    )
