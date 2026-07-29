"""Training loop with mixed precision, MLflow tracking, and checkpointing."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.helpers import count_parameters, ensure_dir
from src.utils.logger import get_logger
from src.utils.metrics import compute_metrics


logger = get_logger(__name__)


@dataclass
class TrainerConfig:
    epochs: int = 30
    learning_rate: float = 4e-4
    encoder_lr: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    mixed_precision: bool = True
    early_stopping_patience: int = 5
    log_every: int = 50
    checkpoint_dir: str = "checkpoints"
    alpha_c: float = 1.0  # doubly-stochastic attention regularization (cnn_lstm only)


class Trainer:
    """Captioning trainer.

    Handles teacher-forced training with cross-entropy, mixed precision,
    gradient clipping, optional encoder fine-tuning, MLflow logging,
    and best-checkpoint saving by validation BLEU-4.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tokenizer,
        config: TrainerConfig,
        device: torch.device,
        mlflow_run=None,
        checkpoint_meta: dict | None = None,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.mlflow_run = mlflow_run
        # Extra values inference needs that the model itself doesn't know
        # (e.g. image_size, which lives in the data config).
        self.checkpoint_meta = dict(checkpoint_meta or {})

        # Two-group optimizer: encoder uses smaller LR when fine-tuning
        encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
        decoder_params = list(model.decoder.parameters())

        param_groups = [{"params": decoder_params, "lr": config.learning_rate}]
        if encoder_params:
            param_groups.append({"params": encoder_params, "lr": config.encoder_lr})

        self.optimizer = AdamW(param_groups, weight_decay=config.weight_decay)
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=config.epochs * max(len(train_loader), 1)
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.mixed_precision and device.type == "cuda")

        trainable, total = count_parameters(self.model)
        logger.info(
            "trainer.initialized",
            architecture=getattr(model, "architecture", "unknown"),
            trainable_params=trainable,
            total_params=total,
            device=str(device),
        )

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    def _compute_loss(
        self,
        logits: torch.Tensor,    # (B, T, V)
        targets: torch.Tensor,    # (B, T)
        decode_lengths: list[int],
        alphas: torch.Tensor | None,
    ) -> torch.Tensor:
        # Mask pad positions per-sample by truncating
        # (PackedSequence approach gives identical loss but with more code)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=self.tokenizer.pad_id,
            reduction="mean",
        )

        # Doubly-stochastic attention regularization (Show, Attend and Tell)
        if alphas is not None and self.config.alpha_c > 0:
            reg = self.config.alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()
            loss = loss + reg

        return loss

    # ------------------------------------------------------------------
    # Train / Eval loops
    # ------------------------------------------------------------------
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [train]", leave=False)

        for step, batch in enumerate(pbar):
            images = batch["image"].to(self.device, non_blocking=True)
            captions = batch["caption"].to(self.device, non_blocking=True)
            lengths = batch["length"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=self.config.mixed_precision and self.device.type == "cuda"):
                logits, targets, alphas, decode_lengths = self.model(images, captions, lengths)
                loss = self._compute_loss(logits, targets, decode_lengths, alphas)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")

            if step % self.config.log_every == 0 and self.mlflow_run is not None:
                import mlflow
                mlflow.log_metric("train/loss_step", loss.item(), step=epoch * len(self.train_loader) + step)

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, epoch: int) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        all_refs: list[str] = []
        all_hyps: list[str] = []

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [val]", leave=False)
        for batch in pbar:
            images = batch["image"].to(self.device)
            captions = batch["caption"].to(self.device)
            lengths = batch["length"].to(self.device)

            logits, targets, alphas, decode_lengths = self.model(images, captions, lengths)
            loss = self._compute_loss(logits, targets, decode_lengths, alphas)
            total_loss += loss.item()
            n_batches += 1

            # Greedy decode for each image (full beam search would be slow per-batch)
            for i in range(images.size(0)):
                token_ids = self.model.generate(
                    image=images[i],
                    bos_idx=self.tokenizer.bos_id,
                    eos_idx=self.tokenizer.eos_id,
                    max_length=30,
                    beam_size=3,
                )
                hyp = self.tokenizer.decode(token_ids)
                all_hyps.append(hyp)
                all_refs.append(batch["raw_caption"][i])

        metrics = compute_metrics(references=all_refs, hypotheses=all_hyps)
        metrics["val_loss"] = total_loss / max(n_batches, 1)
        return metrics

    # ------------------------------------------------------------------
    # Main fit loop
    # ------------------------------------------------------------------
    def fit(self) -> dict[str, Any]:
        best_bleu4 = -math.inf
        patience = 0
        ckpt_dir = ensure_dir(self.config.checkpoint_dir)
        history: list[dict] = []

        for epoch in range(1, self.config.epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            val_metrics = self.evaluate(epoch)
            elapsed = time.time() - t0

            log_payload = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["val_loss"],
                "bleu4": val_metrics["bleu4"],
                "bleu1": val_metrics["bleu1"],
                "rouge_l": val_metrics["rouge_l"],
                "cider_lite": val_metrics["cider_lite"],
                "elapsed_s": elapsed,
            }
            logger.info("trainer.epoch_done", **log_payload)
            history.append(log_payload)

            if self.mlflow_run is not None:
                import mlflow
                mlflow.log_metrics(
                    {f"train/loss_epoch": train_loss, **{f"val/{k}": v for k, v in val_metrics.items()}},
                    step=epoch,
                )

            # Best checkpoint
            if val_metrics["bleu4"] > best_bleu4:
                best_bleu4 = val_metrics["bleu4"]
                patience = 0
                self._save_checkpoint(ckpt_dir / "best.pt", epoch, val_metrics)
            else:
                patience += 1
                if patience >= self.config.early_stopping_patience:
                    logger.info("trainer.early_stopping", epoch=epoch, best_bleu4=best_bleu4)
                    break

            # Always save last
            self._save_checkpoint(ckpt_dir / "last.pt", epoch, val_metrics)

        return {"best_bleu4": best_bleu4, "history": history}

    # ------------------------------------------------------------------
    def _save_checkpoint(self, path: Path, epoch: int, metrics: dict) -> None:
        # ``config`` must carry the MODEL hyperparameters — that is what
        # Captioner._init_custom reads to rebuild the network at load time.
        # Saving the TrainerConfig here instead makes every checkpoint
        # unloadable at non-default dims.
        model_config = {**getattr(self.model, "hparams", {}), **self.checkpoint_meta}
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "metrics": metrics,
                "config": model_config,
                "trainer_config": asdict(self.config),
            },
            path,
        )
