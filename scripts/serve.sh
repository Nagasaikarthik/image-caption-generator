#!/usr/bin/env bash
# Start the API server (production mode with gunicorn).

set -euo pipefail

WORKERS="${WORKERS:-2}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

exec gunicorn src.api.main:app \
    --workers "$WORKERS" \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind "$HOST:$PORT" \
    --timeout 120 \
    --access-logfile - \
    --error-logfile -
