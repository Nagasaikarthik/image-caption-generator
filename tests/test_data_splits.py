"""Train/val/test split construction in src/training/train.py.

Regression guard: `random_split` returns Subset views over ONE shared dataset
object. train.py used to do `val_ds.dataset.transform = eval_tf`, which
overwrote the transform for the *train* split too — silently training with no
augmentation.

These tests call ``train.build_splits`` directly. Reimplementing the split
logic here instead would guard nothing.
"""

from __future__ import annotations

import pytest

from src.data.dataset import CaptionDataset
from src.data.preprocessing import build_eval_transform, build_train_transform
from src.data.tokenizer import CaptionTokenizer
from src.training.train import build_splits

CFG = {
    "data": {
        "train_split": 0.8,
        "val_split": 0.1,
        "max_caption_length": 10,
        "image_dir": "images/",
    },
    "project": {"seed": 42},
}


@pytest.fixture
def transforms():
    return build_train_transform(image_size=64), build_eval_transform(image_size=64)


@pytest.fixture
def splits(transforms):
    train_tf, eval_tf = transforms
    tok = CaptionTokenizer.build(["a cat on a mat"], vocab_size=40, min_freq=1)
    samples = [(f"img_{i}.png", "a cat on a mat") for i in range(100)]
    full_train = CaptionDataset(samples, tok, transform=train_tf, max_length=10)
    return build_splits(full_train, CFG, tok, eval_tf)


def test_train_split_keeps_augmentation(splits, transforms):
    """The train split must NOT be downgraded to the eval transform."""
    train_tf, eval_tf = transforms
    train_ds, _, _ = splits
    assert train_ds.dataset.transform is train_tf
    assert train_ds.dataset.transform is not eval_tf


def test_eval_splits_use_eval_transform(splits, transforms):
    _, eval_tf = transforms
    train_ds, val_ds, test_ds = splits
    assert val_ds.dataset.transform is eval_tf
    assert test_ds.dataset.transform is eval_tf
    # The whole point: eval splits are backed by a different object.
    assert val_ds.dataset is not train_ds.dataset


def test_splits_do_not_leak(splits):
    """Same seed on both datasets => identical partition, no overlap."""
    train_ds, val_ds, test_ds = splits
    tr, va, te = set(train_ds.indices), set(val_ds.indices), set(test_ds.indices)

    assert not (tr & va), "train/val overlap - split leakage"
    assert not (tr & te), "train/test overlap - split leakage"
    assert not (va & te), "val/test overlap - split leakage"
    assert len(tr | va | te) == 100
    assert (len(tr), len(va), len(te)) == (80, 10, 10)


def test_mutating_eval_transform_cannot_affect_train_split(splits, transforms):
    """Directly reproduces the original bug's mechanism."""
    train_tf, _ = transforms
    train_ds, val_ds, _ = splits
    val_ds.dataset.transform = "SENTINEL"
    assert train_ds.dataset.transform is train_tf
