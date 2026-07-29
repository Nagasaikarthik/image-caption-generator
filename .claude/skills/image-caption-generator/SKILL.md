---
name: image-caption-generator
description: Working guide to the image-caption-generator codebase — a dual-architecture (CNN-LSTM + CNN-Transformer) image captioning system with a pre-trained BLIP serving path, FastAPI service, training/eval pipeline, and Docker/Prometheus/MLflow ops. Use when adding endpoints, changing model architectures, touching the training loop or tokenizer, adjusting metrics, or debugging the API/serving stack.
---

# Image Caption Generator

Image captioning system with two trainable architectures and a zero-training
pre-trained serving path. Python 3.10+, PyTorch, FastAPI.

## Read this first: there are TWO FastAPI apps

This trips people up constantly. Know which one you are editing.

| | `app.py` (root) | `src/api/main.py` |
|---|---|---|
| Role | Standalone demo dashboard | Production service |
| Backend | Hard-coded BLIP | Pluggable (`CAPTION_BACKEND`) |
| Serves `frontend/` | Yes — `StaticFiles` mounted at `/` | No — `/` redirects to `/docs` |
| Endpoints | `/caption`, `/health` | `+ /caption/batch`, `/metrics`, `/docs` |
| Uses `src/` code | No — inlines its own BLIP loading | Yes — `Captioner`, settings, logging, metrics |
| Launched by | `python app.py` | Makefile `run`, Dockerfile, `scripts/serve.sh`, all tests |

`app.py` deliberately duplicates inference so it runs without the rest of the
package. **A feature added to one does not exist in the other.** When asked to
"add X to the API", ask which — or add to `src/api/main.py`, the one everything
else targets.

Note the ordering constraint in `app.py`: `app.mount("/", StaticFiles(...))`
must stay last, or it swallows the API routes.

## Layout

```
app.py                      Standalone BLIP demo server (self-contained)
configs/config.yaml         Training/data/model config (YAML, not env)
src/
  api/       main.py        Production FastAPI app
             dependencies.py  Pydantic Settings, env prefix CAPTION_
             schemas.py     Request/response models
  models/    encoder.py     CNNEncoder -> (B, num_pixels, feature_dim)
             decoder.py     LSTM + Bahdanau attention (Show, Attend and Tell)
             transformer_decoder.py  Pre-norm transformer decoder
             caption_model.py  Glue: encoder + chosen decoder
             inference.py   Captioner — unified backend wrapper
  data/      tokenizer.py   Word-level CaptionTokenizer (JSON serialized)
             dataset.py     CaptionDataset / Flickr8kDataset / collate
             preprocessing.py  Train + eval torchvision transforms
  training/  trainer.py     Trainer: AMP, MLflow, early stop, checkpoints
             train.py       CLI entry point
             evaluate.py    Standalone eval CLI
  utils/     metrics.py     BLEU/ROUGE-L/CIDEr-lite (self-contained)
             logger.py      structlog JSON logging
             helpers.py     seed, device, yaml, param counts
  monitoring/  prometheus_metrics.py  Counters/histograms
               drift_detection.py     KS-test on embedding norms
frontend/                   Vanilla JS UI (no build step)
scripts/     synthetic_demo.py  Offline end-to-end smoke test
             benchmark.py, train.sh, serve.sh, deploy.sh, download_flickr8k.sh
tests/                      pytest — models, api, tokenizer, metrics, monitoring
```

## Environment — use the venv, not bare `python`

This machine has two interpreters, and **the one on PATH is the wrong one**:

- `python` -> Python 3.12 **arm64**, has only torch/PIL/scipy. `python app.py`
  fails here with `ModuleNotFoundError`.
- Python 3.14 x64 (`py -V:3.14`) has transformers/fastapi/uvicorn/etc.

A venv built on 3.14 is checked in at `.venv/` (gitignored). Always use it:

```bash
./.venv/Scripts/python.exe -m pytest tests/ -v
./.venv/Scripts/python.exe app.py
```

To recreate it:
```bash
py -V:3.14 -m venv .venv --system-site-packages
./.venv/Scripts/python.exe -m pip install pydantic-settings prometheus-client pytest pytest-cov
```

`--system-site-packages` matters: it reuses the ~2.5 GB torch/transformers
install instead of re-downloading.

**Do not `pip install -r requirements.txt` verbatim.** It pins
`numpy>=1.24,<2.0`, but the working environment has numpy 2.4.4 with torch,
pandas 3.0 and sklearn 1.8 all built against numpy 2.x. Honoring that pin
downgrades numpy and breaks them. The pin is stale.

`mlflow` is deliberately not installed — it is imported lazily inside
`Trainer.fit`/`train_epoch` and `train.py:main`, so nothing else needs it.
Install it only when you actually train.

Status as of last verification: **64/64 tests pass in ~6.3 s**, `app.py`
serves correct captions on CPU (~1.7-3.4 s/image, no GPU present), and
`src/api/main.py` imports cleanly.

## Two configuration systems — do not mix them

- **`configs/config.yaml`** drives *training and evaluation*. Read via
  `load_yaml()` and indexed as nested dicts (`cfg["model"]["decoder"]["embed_dim"]`).
- **`Settings` in `src/api/dependencies.py`** drives *serving*. Env vars with a
  `CAPTION_` prefix, or a `.env` file. See `.env.example`.

The `inference:` block in `config.yaml` is **not** read by the API — the API
reads `Settings`. Changing `config.yaml` will not change server behavior.

## The architecture contract

`CaptionModel` swaps decoders behind one interface. Both decoders must honor it:

```python
forward(encoder_out, captions, caption_lengths)
    -> (logits, targets, alphas, decode_lengths)
generate(encoder_out, bos_idx, eos_idx, max_length, beam_size)
    -> list[int]              # batch size MUST be 1; raises ValueError otherwise
```

`alphas` is `(B, T, num_pixels)` for the LSTM decoder and `None` for the
transformer (no spatial attention map exposed). Anything consuming `alphas`
must handle `None` — see `Trainer._compute_loss`, which skips the
doubly-stochastic regularization term when it is `None`.

If you add a third decoder, implement both methods with these exact shapes and
register it in `CaptionModel.__init__`; nothing else needs to change.

### Encoder

`CNNEncoder` strips ResNet's `avgpool` + `fc` so a spatial map survives for
attention. Output is `(B, H'*W', C)` — 49 pixels x 2048 dims for ResNet50 at
224x224. Backbones live in `CNNEncoder.SUPPORTED`.

`tiny_cnn` is a special non-SUPPORTED backbone (~80k params, 96x96 input) that
exists so `scripts/synthetic_demo.py` and fast tests can run on CPU with no
downloads. It is not for real use.

## Common tasks

**Run the production API**
```bash
make run                    # uvicorn src.api.main:app --reload --port 8000
```

**Run the demo dashboard with UI** (downloads ~900 MB BLIP on first run)
```bash
python app.py               # http://localhost:8000
```

**Tests** — fast, no network. `tests/test_api.py` patches
`src.api.main.Captioner` with a `FakeCaptioner`, and model tests always pass
`pretrained=False`. Preserve both properties; a test that downloads weights
will break CI.
```bash
make test          # or: pytest tests/ -v
make test-cov
```

**Lint/format** — ruff + black, line length 100. `make lint` / `make format`.
mypy runs advisory-only (`|| true`) in both the Makefile and CI.

**End-to-end smoke test with no internet**
```bash
python scripts/synthetic_demo.py
```
Trains CNN-LSTM on generated shape images, writes to `examples/outputs/`.
This is the fastest way to verify the full train -> beam search -> metrics
pipeline still works after a change.

**Train / evaluate**
```bash
python -m src.training.train --config configs/config.yaml --model cnn_lstm
python -m src.training.evaluate --checkpoint checkpoints/best.pt
```

## Gotchas

- **`Trainer.evaluate` runs per-image beam search every epoch** (batch loop,
  `beam_size=3`). On Flickr8k-scale data this dominates epoch time. Expect it;
  do not mistake it for a hang.
- **`generate()` is strictly batch-size-1** on both decoders. Batch captioning
  for custom backends loops one image at a time in
  `Captioner.caption_batch` — only the BLIP path is truly batched.
- **The tokenizer must match the checkpoint.** Vocab size is baked into the
  embedding and output layers. Loading `best.pt` with a rebuilt tokenizer that
  has a different vocab size fails at `load_state_dict`. `train.py` reuses a
  saved `artifacts/tokenizer.json` if present rather than rebuilding.
- **Custom backends need both paths.** `Captioner` raises `ValueError` unless
  `checkpoint_path` *and* `tokenizer_path` are set when
  `backend != "blip"`.
- **METEOR is not implemented.** The README claims it; `compute_metrics`
  returns `bleu1..bleu4`, `rouge_l`, `cider_lite` only. Do not reference
  `metrics["meteor"]`.
- **`cider_lite` is not CIDEr.** No IDF weighting. Fine for in-loop training
  signal, wrong for reporting — use `pycocoevalcap` for that.
### Checkpoint config (fixed — keep it that way)

`ckpt["config"]` carries the **model** hyperparameters, sourced from
`CaptionModel.hparams`; the TrainerConfig lives under `ckpt["trainer_config"]`.
This matters because `Captioner._init_custom` rebuilds the network from
`ckpt["config"]`. It previously received the TrainerConfig, so all eight dims
fell back to defaults and any non-default checkpoint raised
`RuntimeError: Error(s) in loading state_dict`.

If you add a constructor arg to `CaptionModel`, add it to `self.hparams` too,
or checkpoints silently stop round-tripping. Values inference needs that the
model doesn't know (e.g. `image_size`) go through `Trainer(checkpoint_meta=...)`.
Guarded by `tests/test_checkpoint.py`.

### Split construction (fixed — keep it that way)

Use `train.build_splits()`. `random_split` returns `Subset` views over ONE
shared dataset object, so `val_ds.dataset.transform = eval_tf` also overwrites
the train split's transform — that bug silently disabled augmentation for
entire runs. `build_splits` gives the eval splits their own `CaptionDataset`
over the same samples, seeded identically so the partition matches exactly.

Both `random_split` calls **must** keep the same seed or the splits diverge and
leak. Guarded by `tests/test_data_splits.py`.

### Still open

- **METEOR does not exist.** README and the features table advertise it;
  `compute_metrics` returns only `bleu1..bleu4`, `rouge_l`, `cider_lite`.
  Never index `metrics["meteor"]`.
- **`ruff check src` reports 26 pre-existing errors**, so the CI lint gate
  (a hard failure in `.github/workflows/ci.yml`) does not currently pass.
  Untouched — fixing it is a separate cleanup. Don't add to the count.

## Ops

- **Docker**: multi-stage, non-root `app` user, gunicorn + 2 uvicorn workers,
  `HEALTHCHECK` on `/health`. `docker compose up` also starts Prometheus on
  :9090 and persists the HuggingFace cache in the `hf_cache` volume.
- **Logging**: structlog, JSON by default. Call `configure_logging()` once at
  startup, then `get_logger(__name__)`. Log as
  `logger.info("event.name", key=value)` — event-name-plus-kwargs, not
  f-strings. Bind `request_id` for request-scoped logs.
- **Metrics**: three module-level Prometheus collectors in
  `prometheus_metrics.py`. They are global singletons — re-importing the module
  in a test can raise duplicate-registration errors.
- **MLflow**: `file:./mlruns` by default; `mlflow ui` to browse. Params logged
  at start, metrics per epoch, best checkpoint + tokenizer as artifacts.
