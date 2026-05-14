"""Tokenizer tests."""

import json
from pathlib import Path

import pytest

from src.data.tokenizer import BOS, EOS, PAD, UNK, CaptionTokenizer, basic_tokenize


def test_basic_tokenize_lowercases():
    assert basic_tokenize("Hello WORLD") == ["hello", "world"]


def test_basic_tokenize_separates_punctuation():
    assert basic_tokenize("a dog, running.") == ["a", "dog", ",", "running", "."]


def test_build_includes_specials():
    tok = CaptionTokenizer.build(["a cat sits"], vocab_size=50, min_freq=1)
    for sp in (PAD, BOS, EOS, UNK):
        assert sp in tok.word2idx
    assert tok.pad_id == 0
    assert tok.bos_id == 1
    assert tok.eos_id == 2
    assert tok.unk_id == 3


def test_build_respects_min_freq():
    captions = ["one two", "one three", "one four"]
    tok = CaptionTokenizer.build(captions, vocab_size=100, min_freq=2)
    assert "one" in tok.word2idx
    assert "two" not in tok.word2idx  # only appears once


def test_build_respects_vocab_size():
    captions = [" ".join(f"word{i}" for i in range(20))] * 10
    tok = CaptionTokenizer.build(captions, vocab_size=10, min_freq=1)
    # 4 specials + at most 6 words = 10 total
    assert tok.vocab_size <= 10


def test_encode_with_specials(small_tokenizer):
    ids = small_tokenizer.encode("a red circle")
    assert ids[0] == small_tokenizer.bos_id
    assert ids[-1] == small_tokenizer.eos_id


def test_encode_without_specials(small_tokenizer):
    ids = small_tokenizer.encode("a red circle", add_special=False)
    assert ids[0] != small_tokenizer.bos_id


def test_encode_unknown_words_become_unk(small_tokenizer):
    ids = small_tokenizer.encode("xyzzy", add_special=False)
    assert all(i == small_tokenizer.unk_id for i in ids)


def test_encode_with_padding(small_tokenizer):
    ids, length = small_tokenizer.encode_with_padding("a red circle", max_length=20)
    assert len(ids) == 20
    assert length <= 20
    # Trailing padding
    assert all(i == small_tokenizer.pad_id for i in ids[length:])


def test_encode_with_padding_truncates(small_tokenizer):
    long_text = " ".join(["red"] * 50)
    ids, length = small_tokenizer.encode_with_padding(long_text, max_length=10)
    assert len(ids) == 10
    assert length == 10


def test_decode_round_trip(small_tokenizer):
    original = "a red circle on blue background"
    ids = small_tokenizer.encode(original)
    decoded = small_tokenizer.decode(ids)
    assert "red" in decoded
    assert "circle" in decoded


def test_decode_skips_specials(small_tokenizer):
    ids = [small_tokenizer.bos_id, *small_tokenizer.encode("red", add_special=False), small_tokenizer.eos_id]
    decoded = small_tokenizer.decode(ids)
    assert BOS not in decoded
    assert EOS not in decoded


def test_decode_stops_at_eos(small_tokenizer):
    word_ids = small_tokenizer.encode("red circle", add_special=False)
    ids = [small_tokenizer.bos_id, word_ids[0], small_tokenizer.eos_id, word_ids[1]]
    decoded = small_tokenizer.decode(ids)
    assert "circle" not in decoded


def test_save_and_load(tmp_path: Path, small_tokenizer):
    save_path = tmp_path / "tokenizer.json"
    small_tokenizer.save(save_path)

    assert save_path.exists()
    loaded = CaptionTokenizer.load(save_path)
    assert loaded.vocab_size == small_tokenizer.vocab_size
    assert loaded.word2idx == small_tokenizer.word2idx


def test_load_invalid_json_raises(tmp_path: Path):
    p = tmp_path / "bad.json"
    p.write_text("{}")  # missing word2idx and specials
    with pytest.raises((KeyError, AssertionError)):
        CaptionTokenizer.load(p)
