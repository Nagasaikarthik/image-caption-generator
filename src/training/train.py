"""Training entry point.

Usage:
    python -m src.training.train --config configs/config.yaml --model cnn_lstm
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from src.data.dataset import CaptionDataset, Flickr8kDataset, caption_collate_fn
from src.data.preprocessing import build_eval_transform, build_train_transform
from src.data.tokenizer import CaptionTokenizer
from src.models.caption_model import CaptionModel
from src.training.trainer import Trainer, TrainerConfig
from src.utils.helpers import ensure_dir, get_device, load_yaml, set_seed
from src.utils.logger import configure_logging, get_logger


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an image captioning model.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument(
        "--model",
        choices=["cnn_lstm", "cnn_transformer"],
        help="Override model.architecture from the config file.",
    )
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from.")
    return p.parse_args()


def build_tokenizer(captions_file: Path, vocab_size: int, min_freq: int, save_path: Path) -> CaptionTokenizer:
    """Build (or load) tokenizer."""
    if save_path.exists():
        logger.info("tokenizer.loading", path=str(save_path))
        return CaptionTokenizer.load(save_path)

    import csv

    captions: list[str] = []
    with open(captions_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cap = row.get("caption", "").strip()
            if cap:
                captions.append(cap)

    logger.info("tokenizer.building", n_captions=len(captions))
    tok = CaptionTokenizer.build(captions, vocab_size=vocab_size, min_freq=min_freq)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(save_path)
    logger.info("tokenizer.saved", path=str(save_path), vocab_size=tok.vocab_size)
    return tok


def build_splits(full_train, cfg: dict, tokenizer, eval_tf):
    """Split into (train, val, test) with the correct transform on each.

    ``random_split`` returns Subset *views* over ONE shared dataset object, so
    `val_ds.dataset.transform = eval_tf` would also overwrite the transform the
    train split reads — silently disabling augmentation for the whole run.
    Instead the eval splits get their own dataset instance sharing the same
    parsed samples. Both splits use the same seed, so the index partition is
    identical and no sample leaks between them.
    """
    full_eval = CaptionDataset(
        samples=full_train.samples,
        tokenizer=tokenizer,
        transform=eval_tf,
        max_length=cfg["data"]["max_caption_length"],
        image_root=cfg["data"]["image_dir"],
    )

    n = len(full_train)
    n_train = int(n * cfg["data"]["train_split"])
    n_val = int(n * cfg["data"]["val_split"])
    lengths = [n_train, n_val, n - n_train - n_val]
    seed = cfg["project"]["seed"]

    train_ds = random_split(full_train, lengths, generator=torch.Generator().manual_seed(seed))[0]
    _, val_ds, test_ds = random_split(
        full_eval, lengths, generator=torch.Generator().manual_seed(seed)
    )
    return train_ds, val_ds, test_ds


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    configure_logging(level=cfg["logging"]["level"], json_format=cfg["logging"]["json_format"])
    set_seed(cfg["project"]["seed"])
    device = get_device(cfg["project"]["device"])

    if args.model:
        cfg["model"]["architecture"] = args.model

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    tokenizer_path = Path(cfg["paths"]["artifacts"]) / "tokenizer.json"
    tokenizer = build_tokenizer(
        captions_file=Path(cfg["data"]["captions_file"]),
        vocab_size=cfg["data"]["vocab_size"],
        min_freq=cfg["data"]["min_word_freq"],
        save_path=tokenizer_path,
    )

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    train_tf = build_train_transform(
        image_size=cfg["data"]["image_size"],
        horizontal_flip=cfg["data"]["augment"]["horizontal_flip"],
        color_jitter=cfg["data"]["augment"]["color_jitter"],
        random_crop_pad=cfg["data"]["augment"]["random_crop_pad"],
    )
    eval_tf = build_eval_transform(image_size=cfg["data"]["image_size"])

    full_train = Flickr8kDataset.from_captions_file(
        captions_file=cfg["data"]["captions_file"],
        image_dir=cfg["data"]["image_dir"],
        tokenizer=tokenizer,
        transform=train_tf,
        max_length=cfg["data"]["max_caption_length"],
    )
    train_ds, val_ds, test_ds = build_splits(full_train, cfg, tokenizer, eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        collate_fn=caption_collate_fn,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        collate_fn=caption_collate_fn,
        pin_memory=device.type == "cuda",
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = CaptionModel(
        vocab_size=tokenizer.vocab_size,
        architecture=cfg["model"]["architecture"],
        encoder_backbone=cfg["model"]["encoder"]["backbone"],
        encoder_pretrained=cfg["model"]["encoder"]["pretrained"],
        encoder_freeze=cfg["model"]["encoder"]["freeze"],
        embed_dim=cfg["model"]["decoder"]["embed_dim"],
        hidden_dim=cfg["model"]["decoder"]["hidden_dim"],
        attention_dim=cfg["model"]["decoder"]["attention_dim"],
        num_heads=cfg["model"]["decoder"]["num_heads"],
        num_layers=cfg["model"]["decoder"]["num_layers"],
        ff_dim=cfg["model"]["decoder"]["ff_dim"],
        dropout=cfg["model"]["decoder"]["dropout"],
        max_len=cfg["data"]["max_caption_length"] + 2,
    )

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("checkpoint.resumed", path=args.resume, epoch=ckpt.get("epoch"))

    # ------------------------------------------------------------------
    # MLflow
    # ------------------------------------------------------------------
    import mlflow
    mlflow.set_tracking_uri(cfg["logging"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["logging"]["mlflow_experiment"])
    run = mlflow.start_run()
    mlflow.log_params(
        {
            "architecture": cfg["model"]["architecture"],
            "backbone": cfg["model"]["encoder"]["backbone"],
            "vocab_size": tokenizer.vocab_size,
            "batch_size": cfg["training"]["batch_size"],
            "lr": cfg["training"]["learning_rate"],
            "epochs": cfg["training"]["epochs"],
        }
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    trainer_cfg = TrainerConfig(
        epochs=cfg["training"]["epochs"],
        learning_rate=cfg["training"]["learning_rate"],
        encoder_lr=cfg["training"]["encoder_lr"],
        weight_decay=cfg["training"]["weight_decay"],
        grad_clip=cfg["training"]["grad_clip"],
        mixed_precision=cfg["training"]["mixed_precision"],
        early_stopping_patience=cfg["training"]["early_stopping_patience"],
        checkpoint_dir=cfg["paths"]["checkpoints"],
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer=tokenizer,
        config=trainer_cfg,
        device=device,
        mlflow_run=run,
        checkpoint_meta={"image_size": cfg["data"]["image_size"]},
    )

    result = trainer.fit()
    mlflow.log_metric("best_bleu4", result["best_bleu4"])

    # Log best checkpoint as MLflow artifact
    best_ckpt = Path(trainer_cfg.checkpoint_dir) / "best.pt"
    if best_ckpt.exists():
        mlflow.log_artifact(str(best_ckpt))
    mlflow.log_artifact(str(tokenizer_path))

    mlflow.end_run()
    logger.info("training.complete", best_bleu4=result["best_bleu4"])


if __name__ == "__main__":
    main()
