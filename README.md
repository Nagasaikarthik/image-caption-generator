# Image Caption Generator — Production System

End-to-end image captioning system with **dual-architecture training** (CNN-LSTM with Bahdanau attention + CNN-Transformer), **pre-trained BLIP serving** for production inference, FastAPI REST service, web frontend, Docker deployment, MLflow tracking, drift monitoring, and CI/CD.

[![CI](https://github.com/karthik/image-caption-generator/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Architecture

```
┌──────────────┐    ┌─────────────────┐    ┌────────────────┐
│  Web / Mobile│───▶│  FastAPI server │───▶│  Caption Model │
│   Frontend   │    │ (Uvicorn+Gunicorn)│    │   (BLIP/CNN+LSTM)│
└──────────────┘    └─────────────────┘    └────────────────┘
                            │                       │
                            ▼                       ▼
                    ┌──────────────┐        ┌──────────────┐
                    │  Prometheus  │        │   MLflow     │
                    │   metrics    │        │   tracking   │
                    └──────────────┘        └──────────────┘
```

**Two trainable architectures** (`src/models/`):
1. **CNN-LSTM with Bahdanau attention** — ResNet50 encoder, attention-based LSTM decoder. Educational, lightweight (~30M params), good for understanding the captioning problem.
2. **CNN-Transformer** — ResNet50 / EfficientNet encoder, multi-head self-attention transformer decoder. Modern architecture, better performance.

**Production inference** (`src/models/inference.py`) — Uses pre-trained `Salesforce/blip-image-captioning-base` from HuggingFace for high-quality captions out of the box. The custom-trained models above are drop-in replacements once trained.

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Run the API (uses pre-trained BLIP — works immediately)
uvicorn src.api.main:app --reload --port 8000

# 3. Open the web UI
open frontend/index.html
```

Or with Docker:

```bash
docker compose up --build
# UI at http://localhost:8000
```

---

## Train Your Own Model

```bash
# Download Flickr8k (or use COCO via configs/config.yaml)
bash scripts/download_flickr8k.sh

# Train CNN-LSTM with attention
python -m src.training.train --config configs/config.yaml --model cnn_lstm

# Train CNN-Transformer
python -m src.training.train --config configs/config.yaml --model cnn_transformer

# Evaluate
python -m src.training.evaluate --checkpoint checkpoints/best.pt
```

Training automatically logs to MLflow (`mlflow ui` to view).

---

## API

`POST /caption` — Generate caption for an image

```bash
curl -X POST http://localhost:8000/caption \
  -F "image=@dog.jpg"
```

```json
{
  "caption": "a golden retriever running through a grassy field",
  "model": "blip-base",
  "latency_ms": 142.3,
  "request_id": "9f3c..."
}
```

`POST /caption/batch` — Caption multiple images
`GET /health` — Health check
`GET /metrics` — Prometheus metrics
`GET /docs` — Swagger UI

---

## Project Layout

```
image-caption-generator/
├── src/
│   ├── api/              # FastAPI server, routes, schemas
│   ├── models/           # CNN-LSTM, Transformer, BLIP wrapper
│   ├── data/             # Dataset, tokenizer, preprocessing
│   ├── training/         # Trainer, eval, callbacks
│   ├── utils/            # Metrics (BLEU, METEOR, CIDEr), logging
│   └── monitoring/       # Drift detection, Prometheus metrics
├── configs/              # YAML configs (Hydra-style)
├── frontend/             # Vanilla JS web UI
├── tests/                # pytest unit + integration tests
├── scripts/              # Data download, training, deploy
├── examples/             # Sample images + outputs
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Production Features

| Concern             | Implementation                                  |
|---------------------|-------------------------------------------------|
| Serving             | FastAPI + Uvicorn workers + Gunicorn           |
| Containerization    | Multi-stage Dockerfile (~800MB final image)    |
| Observability       | Structured logging (JSON), Prometheus metrics  |
| Experiment tracking | MLflow (params, metrics, artifacts, models)    |
| Drift detection     | Embedding KS-test on incoming images           |
| Testing             | pytest, coverage, async test client            |
| CI/CD               | GitHub Actions (lint, test, build, push)       |
| Config management   | YAML + Pydantic settings                       |
| Tokenization        | BPE via HuggingFace tokenizers                 |

---

## Metrics

Reports BLEU-1/2/3/4, METEOR, CIDEr, ROUGE-L on the validation set after every epoch. Implemented in `src/utils/metrics.py` (no external eval server needed).

---

## License

MIT
