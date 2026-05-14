#!/usr/bin/env python
"""End-to-end demo on synthetic shapes data.

Why this exists
---------------
This script is a *minimal end-to-end smoke test* of the entire training
+ inference pipeline. Production training uses real datasets (Flickr8k
or COCO) and pre-trained encoder weights, both of which require an
internet connection. This demo:

  1. Generates a small dataset of synthetic images of geometric shapes
     with paired captions ("a red circle on a blue background").
  2. Trains the CNN-LSTM with attention model from scratch (no
     pre-trained encoder) for a handful of epochs on CPU.
  3. Runs beam-search inference on held-out synthetic images.
  4. Saves predictions + metrics to examples/outputs/.

The captions the model learns to produce here are simple and template-
y by design — that's the whole point. It proves that all the pieces
fit together end-to-end. Plug in Flickr8k + ImageNet-pretrained
ResNet50 and you get a real-world model.

Run with:
    python scripts/synthetic_demo.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

# Make src importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import build_eval_transform
from src.data.tokenizer import CaptionTokenizer
from src.models.caption_model import CaptionModel
from src.utils.helpers import set_seed
from src.utils.metrics import compute_metrics


# ----------------------------------------------------------------------
# Synthetic shapes dataset
# ----------------------------------------------------------------------
SHAPES = ["circle", "square", "triangle"]
COLORS = {
    "red":    (220,  60,  60),
    "blue":   ( 60, 100, 220),
    "green":  ( 60, 180,  90),
    "yellow": (240, 210,  60),
}
BACKGROUNDS = {
    "white": (245, 245, 245),
    "gray":  (160, 160, 160),
    "black": ( 30,  30,  30),
}


def render_shape_image(
    shape: str,
    color_name: str,
    bg_name: str,
    size: int = 96,
    seed: int | None = None,
) -> Image.Image:
    """Render a single shape on a colored background."""
    if seed is not None:
        random.seed(seed)
    img = Image.new("RGB", (size, size), color=BACKGROUNDS[bg_name])
    draw = ImageDraw.Draw(img)
    color = COLORS[color_name]

    margin = size // 4
    cx, cy = size // 2 + random.randint(-8, 8), size // 2 + random.randint(-8, 8)
    radius = size // 3

    if shape == "circle":
        draw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            fill=color,
            outline=(0, 0, 0),
            width=2,
        )
    elif shape == "square":
        draw.rectangle(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            fill=color,
            outline=(0, 0, 0),
            width=2,
        )
    elif shape == "triangle":
        pts = [
            (cx, cy - radius),
            (cx - radius, cy + radius),
            (cx + radius, cy + radius),
        ]
        draw.polygon(pts, fill=color, outline=(0, 0, 0))
    return img


def caption_for(shape: str, color: str, bg: str) -> str:
    return f"a {color} {shape} on a {bg} background"


def generate_dataset(n_per_combo: int = 6) -> list[tuple[Image.Image, str]]:
    """Generate every (shape, color, bg) combination N times with jitter."""
    samples: list[tuple[Image.Image, str]] = []
    for shape in SHAPES:
        for color in COLORS:
            for bg in BACKGROUNDS:
                for k in range(n_per_combo):
                    seed = hash((shape, color, bg, k)) % (2**31)
                    img = render_shape_image(shape, color, bg, seed=seed)
                    samples.append((img, caption_for(shape, color, bg)))
    random.Random(0).shuffle(samples)
    return samples


class ShapesDataset(Dataset):
    def __init__(self, samples, tokenizer: CaptionTokenizer, transform, max_length: int = 12):
        self.samples = samples
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, caption = self.samples[idx]
        ids, length = self.tokenizer.encode_with_padding(caption, self.max_length)
        return {
            "image": self.transform(img),
            "caption": torch.tensor(ids, dtype=torch.long),
            "length": torch.tensor(length, dtype=torch.long),
            "raw_caption": caption,
        }


def collate(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "caption": torch.stack([b["caption"] for b in batch]),
        "length": torch.stack([b["length"] for b in batch]),
        "raw_caption": [b["raw_caption"] for b in batch],
    }


# ----------------------------------------------------------------------
# Tiny training loop (matches src/training/trainer.py logic, simplified)
# ----------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, tokenizer, device):
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        images = batch["image"].to(device)
        captions = batch["caption"].to(device)
        lengths = batch["length"].to(device)

        optimizer.zero_grad()
        logits, targets, alphas, _ = model(images, captions, lengths)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=tokenizer.pad_id,
        )
        if alphas is not None:
            # Doubly-stochastic attention regularization
            loss = loss + 1.0 * ((1.0 - alphas.sum(dim=1)) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def generate_captions(model, samples, tokenizer, transform, device, max_length=12, beam_size=3):
    model.eval()
    results = []
    for img, ref in samples:
        tensor = transform(img).unsqueeze(0).to(device)
        ids = model.generate(
            image=tensor[0],
            bos_idx=tokenizer.bos_id,
            eos_idx=tokenizer.eos_id,
            max_length=max_length,
            beam_size=beam_size,
        )
        hyp = tokenizer.decode(ids)
        results.append({"reference": ref, "hypothesis": hyp})
    return results


# ----------------------------------------------------------------------
# Main demo
# ----------------------------------------------------------------------
def main():
    set_seed(42)
    device = torch.device("cpu")  # demo runs on CPU

    out_dir = Path("examples/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = Path("examples/sample_images")
    sample_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Image Caption Generator - End-to-End Synthetic Demo")
    print("=" * 60)
    print()

    # Build dataset
    print("[1/5] Generating synthetic shapes dataset...")
    all_samples = generate_dataset(n_per_combo=8)
    print(f"      Total samples: {len(all_samples)}")

    # Train/val split
    n_val = max(20, len(all_samples) // 8)
    val_samples = all_samples[:n_val]
    train_samples = all_samples[n_val:]
    print(f"      Train: {len(train_samples)}   Val: {len(val_samples)}")

    # Build tokenizer
    print("\n[2/5] Building tokenizer from captions...")
    tokenizer = CaptionTokenizer.build(
        [c for _, c in all_samples], vocab_size=100, min_freq=1
    )
    tokenizer.save(out_dir / "tokenizer.json")
    print(f"      Vocab size: {tokenizer.vocab_size}")

    # Datasets / loaders
    transform = build_eval_transform(image_size=96)
    train_ds = ShapesDataset(train_samples, tokenizer, transform, max_length=12)
    val_ds = ShapesDataset(val_samples, tokenizer, transform, max_length=12)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate)

    # Model — tiny encoder so it trains fast on CPU offline. The same
    # CaptionModel class supports ResNet50/EfficientNet for production.
    print("\n[3/5] Building CaptionModel (CNN-LSTM + Bahdanau attention)...")
    model = CaptionModel(
        vocab_size=tokenizer.vocab_size,
        architecture="cnn_lstm",
        encoder_backbone="tiny_cnn",     # ~80k param custom CNN for demo speed
        encoder_pretrained=False,
        encoder_freeze=False,
        embed_dim=64,
        hidden_dim=128,
        attention_dim=64,
        dropout=0.1,
    ).to(device)
    n_trainable = model.num_parameters(trainable_only=True)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"      Trainable params: {n_trainable:,}")
    print(f"      Total params:     {n_total:,}")

    # Train
    print("\n[4/5] Training (this is a tiny demo run)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    EPOCHS = 18
    history = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, tokenizer, device)

        # Quick val loss
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            n = 0
            for batch in val_loader:
                images = batch["image"].to(device)
                captions = batch["caption"].to(device)
                lengths = batch["length"].to(device)
                logits, targets, _, _ = model(images, captions, lengths)
                val_loss += F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=tokenizer.pad_id,
                ).item()
                n += 1
            val_loss /= max(n, 1)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"      Epoch {epoch:2d}/{EPOCHS}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

    # Inference + save outputs
    print("\n[5/5] Running beam-search inference on held-out images...")
    # Pick 8 diverse held-out samples
    showcase = []
    seen = set()
    for img, ref in val_samples:
        key = ref
        if key not in seen:
            showcase.append((img, ref))
            seen.add(key)
        if len(showcase) >= 8:
            break

    predictions = generate_captions(model, showcase, tokenizer, transform, device)

    # Save sample images so the user can see what was captioned
    for i, (img, ref) in enumerate(showcase):
        img.save(sample_dir / f"shape_{i:02d}.png")

    refs = [p["reference"] for p in predictions]
    hyps = [p["hypothesis"] for p in predictions]
    metrics = compute_metrics(refs, hyps)

    # Console report
    print()
    print("=" * 60)
    print("INFERENCE RESULTS")
    print("=" * 60)
    for i, p in enumerate(predictions):
        print(f"\nImage {i+1}: examples/sample_images/shape_{i:02d}.png")
        print(f"  Reference:  {p['reference']}")
        print(f"  Generated:  {p['hypothesis']}")

    print()
    print("=" * 60)
    print("METRICS (corpus level)")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    print()

    # Save full output
    output = {
        "demo": "synthetic_shapes",
        "architecture": "cnn_lstm",
        "epochs": EPOCHS,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "vocab_size": tokenizer.vocab_size,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "training_history": history,
        "metrics": metrics,
        "predictions": predictions,
        "note": (
            "This is a sandbox demo on synthetic shape images. The model "
            "was trained from scratch (no pre-trained encoder) for 18 "
            "epochs on CPU. For real-world image captioning, train on "
            "Flickr8k or COCO with ImageNet-pretrained ResNet50, or use "
            "the included BLIP backend in the API for instant high-quality "
            "captions on real photos."
        ),
    }
    output_path = out_dir / "synthetic_demo_results.json"
    output_path.write_text(json.dumps(output, indent=2))
    print(f"Full results saved to: {output_path}")
    print(f"Sample images saved to: {sample_dir}/")
    print()


if __name__ == "__main__":
    main()
