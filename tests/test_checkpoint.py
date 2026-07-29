"""Checkpoint save/load round-trip.

Regression guard: `Trainer._save_checkpoint` used to write the TrainerConfig
into ckpt["config"], but `Captioner._init_custom` reads that key for the MODEL
hyperparameters (encoder_backbone, embed_dim, ...). Every one silently fell
back to a default, so any checkpoint trained at non-default dims raised
RuntimeError on load. These tests fail if that regresses.
"""

from __future__ import annotations

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.tokenizer import CaptionTokenizer
from src.models.caption_model import CaptionModel
from src.models.inference import Captioner
from src.training.trainer import Trainer, TrainerConfig

IMAGE_SIZE = 96  # tiny_cnn operates on 96x96

# Deliberately non-default everywhere, so defaults cannot accidentally pass.
MODEL_KWARGS = {
    "encoder_backbone": "tiny_cnn",
    "encoder_pretrained": False,
    "encoder_freeze": False,
    "embed_dim": 32,
    "hidden_dim": 64,
    "attention_dim": 32,
    "num_heads": 2,
    "num_layers": 2,
    "ff_dim": 48,
    "max_len": 14,
}


@pytest.fixture
def tokenizer() -> CaptionTokenizer:
    return CaptionTokenizer.build(
        ["a red circle on a white background", "a blue square on a gray background"],
        vocab_size=60,
        min_freq=1,
    )


def _make_trainer(model, tokenizer, ckpt_dir) -> Trainer:
    """Real Trainer with placeholder loaders (only len() is used at init)."""
    loader = DataLoader([0], batch_size=1)
    return Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        tokenizer=tokenizer,
        config=TrainerConfig(epochs=1, checkpoint_dir=str(ckpt_dir)),
        device=torch.device("cpu"),
        checkpoint_meta={"image_size": IMAGE_SIZE},
    )


@pytest.mark.parametrize("architecture", ["cnn_lstm", "cnn_transformer"])
def test_checkpoint_roundtrips_through_captioner(architecture, tokenizer, tmp_path):
    """A checkpoint saved by Trainer must load and caption via Captioner."""
    model = CaptionModel(
        vocab_size=tokenizer.vocab_size, architecture=architecture, **MODEL_KWARGS
    )
    trainer = _make_trainer(model, tokenizer, tmp_path)

    ckpt_path = tmp_path / "best.pt"
    tok_path = tmp_path / "tokenizer.json"
    trainer._save_checkpoint(ckpt_path, epoch=1, metrics={"bleu4": 0.0})
    tokenizer.save(tok_path)

    # This raised RuntimeError (state_dict shape mismatch) before the fix.
    captioner = Captioner(
        backend=architecture,
        device="cpu",
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        max_length=8,
        beam_size=2,
    )

    result = captioner.caption(Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (120, 200, 80)))
    assert isinstance(result.caption, str)
    assert result.model == f"{architecture}-custom"


@pytest.mark.parametrize("architecture", ["cnn_lstm", "cnn_transformer"])
def test_checkpoint_config_holds_model_hparams(architecture, tokenizer, tmp_path):
    """ckpt['config'] must carry model dims, not the TrainerConfig."""
    model = CaptionModel(
        vocab_size=tokenizer.vocab_size, architecture=architecture, **MODEL_KWARGS
    )
    trainer = _make_trainer(model, tokenizer, tmp_path)

    ckpt_path = tmp_path / "best.pt"
    trainer._save_checkpoint(ckpt_path, epoch=1, metrics={})
    cfg = torch.load(ckpt_path, map_location="cpu", weights_only=False)["config"]

    # Every key Captioner._init_custom reads must be present...
    for key in (
        "encoder_backbone", "embed_dim", "hidden_dim", "attention_dim",
        "num_heads", "num_layers", "ff_dim", "max_len", "image_size",
    ):
        assert key in cfg, f"ckpt['config'] missing {key!r}"

    # ...and hold the real training values, not defaults.
    assert cfg["embed_dim"] == 32
    assert cfg["hidden_dim"] == 64
    assert cfg["encoder_backbone"] == "tiny_cnn"
    assert cfg["max_len"] == 14
    assert cfg["image_size"] == IMAGE_SIZE

    # Trainer settings are still recorded, just under their own key.
    assert torch.load(ckpt_path, map_location="cpu", weights_only=False)["trainer_config"]["epochs"] == 1


def test_model_exposes_hparams(tokenizer):
    """CaptionModel.hparams is the source of truth for checkpoint config."""
    model = CaptionModel(
        vocab_size=tokenizer.vocab_size, architecture="cnn_lstm", **MODEL_KWARGS
    )
    assert model.hparams["embed_dim"] == 32
    assert model.hparams["architecture"] == "cnn_lstm"
    assert model.hparams["vocab_size"] == tokenizer.vocab_size
