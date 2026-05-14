"""Image embedding drift detector.

Maintains a rolling buffer of incoming image embeddings and runs a
Kolmogorov–Smirnov test against a reference set to flag distribution
shift. Useful for catching upstream changes (new camera type, OCR
crops, etc.) before model performance degrades.

Usage:
    detector = ImageDriftDetector(reference_embeddings)
    detector.add(embedding)
    if detector.is_drifting(p_threshold=0.01):
        alert(...)
"""

from __future__ import annotations

import collections

import numpy as np
from scipy import stats


class ImageDriftDetector:
    """KS-test based drift detector on a single embedding dimension or norm.

    For full multivariate drift, use Maximum Mean Discrepancy (MMD) or
    Population Stability Index per cluster. KS-test on embedding norm is
    a fast, low-cost first signal.
    """

    def __init__(
        self,
        reference_embeddings: np.ndarray,
        window_size: int = 1000,
    ) -> None:
        if reference_embeddings.ndim != 2:
            raise ValueError("reference_embeddings must be (N, D)")

        self.reference_norms = np.linalg.norm(reference_embeddings, axis=1)
        self.window_size = window_size
        self.recent: collections.deque[float] = collections.deque(maxlen=window_size)

    def add(self, embedding: np.ndarray) -> None:
        if embedding.ndim == 2 and embedding.shape[0] == 1:
            embedding = embedding[0]
        self.recent.append(float(np.linalg.norm(embedding)))

    def is_drifting(self, p_threshold: float = 0.01, min_samples: int = 100) -> bool:
        if len(self.recent) < min_samples:
            return False
        recent = np.array(self.recent)
        _stat, p_value = stats.ks_2samp(self.reference_norms, recent)
        return bool(p_value < p_threshold)

    def status(self) -> dict:
        if len(self.recent) < 10:
            return {"samples": len(self.recent), "p_value": None, "drifting": False}
        recent = np.array(self.recent)
        stat, p_value = stats.ks_2samp(self.reference_norms, recent)
        return {
            "samples": len(self.recent),
            "ks_statistic": float(stat),
            "p_value": float(p_value),
            "drifting": p_value < 0.01,
            "reference_size": len(self.reference_norms),
        }
