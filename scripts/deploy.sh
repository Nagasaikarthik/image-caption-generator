#!/usr/bin/env bash
# Deploy via docker-compose.

set -euo pipefail

ACTION="${1:-up}"

case "$ACTION" in
    up)
        echo "Starting services..."
        docker compose up --build -d
        echo "Waiting for health check..."
        sleep 5
        curl -fsS http://localhost:8000/health && echo
        echo "API:        http://localhost:8000"
        echo "Docs:       http://localhost:8000/docs"
        echo "Prometheus: http://localhost:9090"
        ;;
    down)
        docker compose down
        ;;
    logs)
        docker compose logs -f api
        ;;
    *)
        echo "Usage: $0 {up|down|logs}"
        exit 1
        ;;
esac
