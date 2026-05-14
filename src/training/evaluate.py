"""Standalone evaluation script.

Usage:
    python -m src.training.evaluate --checkpoint checkpoints/best.pt --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.data.dataset import Flickr8kDataset, caption_collate_fn
from src.data.preprocessing import build_eval_transform
from src.data.tokenizer import CaptionTokenizer
from src.models.caption_model import CaptionModel
from src.utils.helpers import get_device, load_yaml, set_seed
from src.utils.logger import configure_logging, get_logger
from src.utils.metrics import compute_metrics


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--output", default="evaluation_results.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    configure_logging(level=cfg["logging"]["level"], json_format=False)
    set_seed(cfg["project"]["seed"])
    device = get_device(cfg["project"]["device"])

    tokenizer_path = Path(cfg["paths"]["artifacts"]) / "tokenizer.json"
    tokenizer = CaptionTokenizer.load(tokenizer_path)

    eval_tf = build_eval_transform(image_size=cfg["data"]["image_size"])
    full = Flickr8kDataset.from_captions_file(
        captions_file=cfg["data"]["captions_file"],
        image_dir=cfg["data"]["image_dir"],
        tokenizer=tokenizer,
        transform=eval_tf,
        max_length=cfg["data"]["max_caption_length"],
    )

    n = len(full)
    n_train = int(n * cfg["data"]["train_split"])
    n_val = int(n * cfg["data"]["val_split"])
    n_test = n - n_train - n_val
    _, val_ds, test_ds = random_split(
        full, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(cfg["project"]["seed"])
    )

    eval_ds = test_ds if args.split == "test" else val_ds
    loader = DataLoader(
        eval_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        collate_fn=caption_collate_fn,
    )

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = CaptionModel(
        vocab_size=tokenizer.vocab_size,
        architecture=cfg["model"]["architecture"],
        encoder_backbone=cfg["model"]["encoder"]["backbone"],
        encoder_pretrained=False,
        encoder_freeze=False,
        embed_dim=cfg["model"]["decoder"]["embed_dim"],
        hidden_dim=cfg["model"]["decoder"]["hidden_dim"],
        attention_dim=cfg["model"]["decoder"]["attention_dim"],
        num_heads=cfg["model"]["decoder"]["num_heads"],
        num_layers=cfg["model"]["decoder"]["num_layers"],
        ff_dim=cfg["model"]["decoder"]["ff_dim"],
        dropout=0.0,
        max_len=cfg["data"]["max_caption_length"] + 2,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    refs: list[str] = []
    hyps: list[str] = []
    samples: list[dict] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating ({args.split})"):
            images = batch["image"].to(device)
            for i in range(images.size(0)):
                ids = model.generate(
                    image=images[i],
                    bos_idx=tokenizer.bos_id,
                    eos_idx=tokenizer.eos_id,
                    max_length=cfg["data"]["max_caption_length"],
                    beam_size=args.beam_size,
                )
                hyp = tokenizer.decode(ids)
                ref = batch["raw_caption"][i]
                hyps.append(hyp)
                refs.append(ref)
                if len(samples) < 50:
                    samples.append({"reference": ref, "hypothesis": hyp})

    metrics = compute_metrics(references=refs, hypotheses=hyps)
    output = {
        "split": args.split,
        "beam_size": args.beam_size,
        "n_samples": len(hyps),
        "metrics": metrics,
        "samples": samples,
    }
    Path(args.output).write_text(json.dumps(output, indent=2))
    logger.info("evaluation.complete", **metrics, output=args.output)


if __name__ == "__main__":
    main()
