#!/usr/bin/env python
"""
Image Caption Generator - Real-World Dashboard Server

Uses Salesforce BLIP (pre-trained on 115M image-text pairs) so it can
caption ANY photo a user uploads -- animals, food, people, nature, etc.

First run downloads the model from HuggingFace (~900 MB, cached after that).

Run:  python app.py
Open: http://localhost:8000
"""
from __future__ import annotations

import io
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from PIL import Image

# ── FastAPI ───────────────────────────────────────────────────────────────────
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

BASE         = Path(__file__).resolve().parent
FRONTEND_DIR = BASE / "frontend"
MODEL_ID     = "Salesforce/blip-image-captioning-base"   # ~960 MB, great quality

_state: dict = {}


def _load_blip():
    from transformers import BlipForConditionalGeneration, BlipProcessor

    print(f"[app] Loading BLIP model: {MODEL_ID}")
    print("[app] (First run downloads ~900 MB from HuggingFace — cached after that)")
    processor = BlipProcessor.from_pretrained(MODEL_ID)
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    model     = BlipForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model.eval()
    print(f"[app] BLIP ready on {device.upper()}.\n")
    return processor, model, device


@asynccontextmanager
async def lifespan(app: FastAPI):
    processor, model, device = _load_blip()
    _state["processor"] = processor
    _state["model"]     = model
    _state["device"]    = device
    yield
    _state.clear()


app = FastAPI(title="Image Caption Generator", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── API routes (must be defined BEFORE mounting static files) ─────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_ID, "device": _state.get("device", "?")}


@app.post("/caption")
async def caption_image(image: UploadFile = File(...)):
    # --- validate ---
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Please upload an image file (JPG, PNG, WebP, …).",
        )

    data = await image.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image too large — max 10 MB.",
        )

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            detail=f"Cannot read image: {exc}")

    # --- inference ---
    processor = _state["processor"]
    model     = _state["model"]
    device    = _state["device"]

    inputs = processor(img, return_tensors="pt").to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=50,
            num_beams=5,
            min_length=5,
            repetition_penalty=1.3,
            length_penalty=1.0,
            early_stopping=True,
        )
    latency_ms = (time.perf_counter() - t0) * 1000

    caption = processor.decode(output[0], skip_special_tokens=True).strip()

    return JSONResponse({
        "caption":    caption,
        "model":      MODEL_ID,
        "latency_ms": round(latency_ms, 2),
    })


# Serve the frontend — mounted LAST so API routes take priority
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("  Image Caption Generator - Real-World AI")
    print("  Open http://localhost:8000 in your browser")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
