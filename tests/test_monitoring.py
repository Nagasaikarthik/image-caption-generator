"""Drift detection tests."""

import numpy as np
import pytest

from src.monitoring.drift_detection import ImageDriftDetector


def test_drift_detector_no_drift_with_same_distribution():
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, size=(2000, 64))
    detector = ImageDriftDetector(ref, window_size=500)

    similar = rng.normal(0, 1, size=(500, 64))
    for emb in similar:
        detector.add(emb)

    # Use a strict p threshold; with same distribution we expect p > 0.001
    assert detector.is_drifting(p_threshold=0.001) is False


def test_drift_detector_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, size=(500, 64))
    detector = ImageDriftDetector(ref, window_size=200)

    # Embeddings with totally different scale
    drifted = rng.normal(0, 1, size=(150, 64)) * 10.0
    for emb in drifted:
        detector.add(emb)

    assert detector.is_drifting(p_threshold=0.01) is True


def test_drift_detector_below_min_samples_returns_false():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, size=(500, 64))
    detector = ImageDriftDetector(ref)

    for _ in range(5):
        detector.add(rng.normal(0, 1, size=64))

    assert detector.is_drifting(min_samples=100) is False


def test_drift_detector_status_has_expected_keys():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, size=(500, 64))
    detector = ImageDriftDetector(ref)
    for _ in range(20):
        detector.add(rng.normal(0, 1, size=64))

    status = detector.status()
    assert "samples" in status
    assert "ks_statistic" in status
    assert "p_value" in status
    assert "drifting" in status


def test_drift_detector_rejects_1d_reference():
    with pytest.raises(ValueError):
        ImageDriftDetector(np.array([1.0, 2.0, 3.0]))


def test_drift_detector_window_eviction():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, size=(100, 8))
    detector = ImageDriftDetector(ref, window_size=10)

    for _ in range(50):
        detector.add(rng.normal(0, 1, size=8))

    assert len(detector.recent) == 10
