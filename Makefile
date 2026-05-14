.PHONY: help install install-dev test test-cov lint format clean run docker-build docker-up docker-down train evaluate

PYTHON := python
PIP := pip

help:
	@echo "Available targets:"
	@echo "  install       Install runtime dependencies"
	@echo "  install-dev   Install dev dependencies (test, lint)"
	@echo "  test          Run unit tests"
	@echo "  test-cov      Run tests with coverage report"
	@echo "  lint          Run ruff + mypy"
	@echo "  format        Format with black + ruff --fix"
	@echo "  run           Start the FastAPI server with reload"
	@echo "  docker-build  Build the Docker image"
	@echo "  docker-up     Start docker-compose stack"
	@echo "  docker-down   Stop docker-compose stack"
	@echo "  train         Train CNN-LSTM (uses configs/config.yaml)"
	@echo "  evaluate      Evaluate best checkpoint on test split"
	@echo "  clean         Remove caches and build artifacts"

install:
	$(PIP) install -r requirements.txt
	$(PYTHON) -c "import nltk; nltk.download('punkt', quiet=True)"

install-dev:
	$(PIP) install -r requirements-dev.txt
	$(PYTHON) -c "import nltk; nltk.download('punkt', quiet=True)"

test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=src --cov-report=term --cov-report=html

lint:
	ruff check src tests
	black --check src tests
	mypy src --ignore-missing-imports || true

format:
	ruff check --fix src tests
	black src tests

run:
	uvicorn src.api.main:app --reload --port 8000

docker-build:
	docker build -t image-caption-generator:latest .

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

train:
	$(PYTHON) -m src.training.train --config configs/config.yaml --model cnn_lstm

evaluate:
	$(PYTHON) -m src.training.evaluate --checkpoint checkpoints/best.pt --config configs/config.yaml

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov/ .coverage coverage.xml
	rm -rf build/ dist/ *.egg-info
