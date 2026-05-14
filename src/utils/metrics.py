"""Caption evaluation metrics.

Implements BLEU-1..4 (corpus-level), ROUGE-L, and a CIDEr-style score
without external dependencies beyond the standard library + nltk for
the BLEU smoothing function.

For competitive benchmarks (publishing CIDEr-D, METEOR), use the
official ``pycocoevalcap`` package; this module is for in-loop training
metrics that you want fast and self-contained.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu


# ---------------------------------------------------------------------
# BLEU
# ---------------------------------------------------------------------
def compute_bleu(
    references: list[list[list[str]]],   # for each sample: list of ref token-lists
    hypotheses: list[list[str]],          # for each sample: hypothesis token-list
) -> dict[str, float]:
    """Returns BLEU-1, BLEU-2, BLEU-3, BLEU-4 (corpus level)."""
    smoothie = SmoothingFunction().method4
    return {
        "bleu1": corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=smoothie),
        "bleu2": corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie),
        "bleu3": corpus_bleu(references, hypotheses, weights=(1/3, 1/3, 1/3, 0), smoothing_function=smoothie),
        "bleu4": corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie),
    }


# ---------------------------------------------------------------------
# ROUGE-L
# ---------------------------------------------------------------------
def _lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length."""
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def compute_rouge_l(
    references: list[list[list[str]]],
    hypotheses: list[list[str]],
    beta: float = 1.2,
) -> float:
    """Sentence-level ROUGE-L averaged over corpus."""
    f_scores = []
    for refs, hyp in zip(references, hypotheses):
        if not hyp:
            f_scores.append(0.0)
            continue
        # Take max over multiple references
        best_f = 0.0
        for ref in refs:
            lcs = _lcs_length(ref, hyp)
            if lcs == 0:
                continue
            p = lcs / len(hyp)
            r = lcs / len(ref)
            denom = r + (beta ** 2) * p
            if denom == 0:
                continue
            f = (1 + beta ** 2) * p * r / denom
            best_f = max(best_f, f)
        f_scores.append(best_f)
    return sum(f_scores) / max(len(f_scores), 1)


# ---------------------------------------------------------------------
# CIDEr (n-gram TF-IDF cosine, without IDF for simplicity at training time)
# ---------------------------------------------------------------------
def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_cider_lite(
    references: list[list[list[str]]],
    hypotheses: list[list[str]],
    n_max: int = 4,
) -> float:
    """A lightweight CIDEr-style score without IDF.

    For competition reporting, prefer pycocoevalcap.cider — this is for
    quick in-training feedback and trends correctly with full CIDEr.
    """
    scores = []
    for refs, hyp in zip(references, hypotheses):
        per_n = []
        for n in range(1, n_max + 1):
            hyp_ng = _ngrams(hyp, n)
            if not hyp_ng:
                per_n.append(0.0)
                continue
            best = 0.0
            for ref in refs:
                ref_ng = _ngrams(ref, n)
                common = sum((hyp_ng & ref_ng).values())
                total = sum(hyp_ng.values())
                if total == 0:
                    continue
                best = max(best, common / total)
            per_n.append(best)
        scores.append(sum(per_n) / n_max)
    return sum(scores) / max(len(scores), 1)


# ---------------------------------------------------------------------
# Combined
# ---------------------------------------------------------------------
def compute_metrics(
    references: list[list[str]],          # one reference per sample (or list of refs)
    hypotheses: list[str],
    multi_ref: list[list[str]] | None = None,
) -> dict[str, float]:
    """Compute BLEU/ROUGE-L/CIDEr-lite metrics from raw strings.

    Args:
        references:  Single reference per sample (back-compat).
        hypotheses:  Generated captions per sample.
        multi_ref:   Optional - if provided, used instead of `references`
                     and treated as multiple references per sample.
    """
    def tok(s: str) -> list[str]:
        return s.lower().split()

    if multi_ref is not None:
        ref_tokens: list[list[list[str]]] = [[tok(r) for r in refs] for refs in multi_ref]
    else:
        ref_tokens = [[tok(r)] for r in references]

    hyp_tokens = [tok(h) for h in hypotheses]

    metrics: dict[str, float] = {}
    metrics.update(compute_bleu(ref_tokens, hyp_tokens))
    metrics["rouge_l"] = compute_rouge_l(ref_tokens, hyp_tokens)
    metrics["cider_lite"] = compute_cider_lite(ref_tokens, hyp_tokens)
    return metrics
