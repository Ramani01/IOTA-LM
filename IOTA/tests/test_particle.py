"""Unit tests for InformationParticle."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from iota.core.particle import InformationParticle


def test_particle_predict_normalization():
    """Verify predictive distribution is strictly non-negative and sums to 1.0."""
    p = InformationParticle(context=b"he")
    dist = p.predict()
    assert dist.shape == (256,)
    assert np.all(dist >= 0.0)
    assert abs(float(np.sum(dist)) - 1.0) < 1e-6


def test_particle_update_counts():
    """Verify updating counts increments both target count and total."""
    p = InformationParticle(context=b"ab")
    target = ord("c")
    p.update_counts(target)
    assert p.counts[target] == 1
    assert p.total == 1

    p.update_counts(target)
    assert p.counts[target] == 2
    assert p.total == 2


def test_particle_serialization_roundtrip():
    """Verify to_dict and from_dict reconstruct particle state faithfully."""
    p = InformationParticle(context=b"pattern")
    p.update_counts(65)
    p.update_counts(66)
    p.update_utility(0.75)
    p.add_relationship(target_id=12345, weight=0.5, rtype=1)

    d = p.to_dict()
    p2 = InformationParticle.from_dict(d)

    assert p2.context == p.context
    assert p2.total == p.total
    assert np.array_equal(p2.counts, p.counts)
    assert abs(p2.utility - p.utility) < 1e-5
    assert len(p2.relationships) == len(p.relationships)
    assert p2.relationships[0][0] == 12345


def test_particle_relationship_bounding():
    """Verify relationships cannot exceed maximum bound."""
    p = InformationParticle(context=b"node")
    for i in range(40):
        p.add_relationship(target_id=i, weight=0.1, rtype=0)
    assert len(p.relationships) <= p.MAX_RELATIONSHIPS



def test_particle_causal_ordering():
    """Verify predict reflects only past state and remains valid before and after learning."""
    p = InformationParticle(context=b"prefix")
    dist_prior = p.predict().copy()
    assert abs(float(np.sum(dist_prior)) - 1.0) < 1e-6

    p.update_counts(ord("x"))
    dist_posterior = p.predict()

    # Posterior probability for observed symbol increases
    assert dist_posterior[ord("x")] > dist_prior[ord("x")]
    assert abs(float(np.sum(dist_posterior)) - 1.0) < 1e-6

