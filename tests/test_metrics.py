"""Metrics tests."""

from src.utils.metrics import (
    _lcs_length,
    compute_bleu,
    compute_cider_lite,
    compute_metrics,
    compute_rouge_l,
)


def test_lcs_length():
    assert _lcs_length(list("abcdef"), list("abcdef")) == 6
    assert _lcs_length(list("abc"), list("xyz")) == 0
    assert _lcs_length(list("abcde"), list("ace")) == 3
    assert _lcs_length([], list("abc")) == 0


def test_bleu_perfect_match_is_high():
    refs = [[["a", "cat", "sits", "on", "the", "mat"]]]
    hyps = [["a", "cat", "sits", "on", "the", "mat"]]
    scores = compute_bleu(refs, hyps)
    assert scores["bleu1"] > 0.99
    assert scores["bleu4"] > 0.5  # smoothing keeps it under 1.0


def test_bleu_no_overlap_is_low():
    refs = [[["a", "cat", "sits", "on", "mat"]]]
    hyps = [["totally", "different", "words", "here", "now"]]
    scores = compute_bleu(refs, hyps)
    assert scores["bleu1"] < 0.1


def test_rouge_l_perfect_match():
    refs = [[["a", "cat", "sits"]]]
    hyps = [["a", "cat", "sits"]]
    score = compute_rouge_l(refs, hyps)
    assert score > 0.99


def test_rouge_l_partial_match():
    refs = [[["a", "cat", "sits", "on", "the", "mat"]]]
    hyps = [["a", "cat", "sits"]]
    score = compute_rouge_l(refs, hyps)
    assert 0.0 < score < 1.0


def test_cider_lite_perfect_match():
    refs = [[["a", "cat", "sits", "on", "the", "mat"]]]
    hyps = [["a", "cat", "sits", "on", "the", "mat"]]
    score = compute_cider_lite(refs, hyps)
    assert score > 0.5


def test_compute_metrics_returns_all_keys():
    refs = ["a cat sits", "a dog runs"]
    hyps = ["a cat sits", "a dog walks"]
    m = compute_metrics(refs, hyps)
    for key in ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider_lite"]:
        assert key in m
        assert 0.0 <= m[key] <= 1.0


def test_compute_metrics_multi_ref():
    multi = [
        ["a cat sits", "a feline rests"],
        ["a dog runs", "a hound dashes"],
    ]
    hyps = ["a cat sits", "a dog runs"]
    m = compute_metrics(references=[], hypotheses=hyps, multi_ref=multi)
    assert m["bleu1"] > 0.5
