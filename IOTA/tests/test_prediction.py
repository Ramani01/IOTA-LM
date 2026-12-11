"""Unit tests for PredictionEngine and PatternDiscovery."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from iota.language.prediction import PredictionEngine
from iota.language.pattern_discovery import PatternDiscovery
from iota.core.particle import InformationParticle


def test_prediction_normalization_and_support():
    """Verify predictive distribution is strictly normalized with no zero probabilities."""
    engine = PredictionEngine(smoothing_alpha=1.0)
    p = InformationParticle(context=b"test")
    p.update_counts(100)

    dist = engine.predict(particles=[p], context=b"test")
    assert dist.shape == (256,)
    assert abs(float(np.sum(dist)) - 1.0) < 1e-6
    assert np.all(dist > 0.0)
    assert np.all(np.isfinite(dist))


def test_prediction_fallback_uniform():
    """Verify fallback to uniform distribution when no particles are available."""
    engine = PredictionEngine(smoothing_alpha=1.0)
    dist = engine.predict(particles=[], context=b"")
    assert dist.shape == (256,)
    assert abs(float(np.sum(dist)) - 1.0) < 1e-6
    # Uniform across 256 bytes
    assert abs(dist[0] - (1.0 / 256.0)) < 1e-4


def test_log_loss_computation():
    """Verify negative log loss is positive, finite, and consistent."""
    engine = PredictionEngine()
    dist = np.full(256, 1.0 / 256.0)
    loss = engine.log_loss(dist, 65)  # byte 'A'
    assert abs(loss - 8.0) < 1e-5


def test_pattern_discovery_observation():
    """Verify pattern discovery tracks recurring sequences."""
    pd = PatternDiscovery(min_count=2, max_len=4)
    # Feed "ABCD" multiple times
    for _ in range(3):
        for b in b"ABCD":
            pd.observe(b)

    patterns = pd.discover_patterns()
    assert len(patterns) > 0

