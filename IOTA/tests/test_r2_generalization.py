"""Unit and regression tests for R2 Hierarchical Escape and Compositional Generalization."""

import math
import numpy as np
import pytest

from iota.model import IOTAModel
from iota.language.prediction import PredictionEngine
from iota.language.generation import UTF8FSM, TextGenerator
from training.instruction_trainer import InstructionTrainer
from chat import chat_turn


def test_r2_probability_axioms():
    """Verify R2 absolute discounting guarantees sum to 1.0, non-negative, and finite."""
    engine = PredictionEngine()
    unigram = engine.get_base_distribution()

    # Create dummy particle with counts
    class DummyParticle:
        def __init__(self, counts, total, context=b"test"):
            self.counts = counts
            self.total = total
            self.context = context
            self.utility = 1.0
            self.particle_id = 12345

    counts = np.zeros(256, dtype=np.float64)
    counts[ord('A')] = 5.0
    counts[ord('B')] = 3.0
    p = DummyParticle(counts, 8.0)

    dist = engine.predict_r2(particles=[p], patterns=None, context=b"test", discount=0.5)

    assert dist.shape == (256,)
    assert abs(float(np.sum(dist)) - 1.0) < 1e-6
    assert np.all(dist >= 0.0)
    assert np.all(np.isfinite(dist))
    # 'A' and 'B' should have higher probability than unobserved symbols
    assert dist[ord('A')] > dist[ord('C')]
    assert dist[ord('B')] > dist[ord('C')]


def test_r2_escape_on_empty_context():
    """Verify R2 smoothly falls back to unigram distribution on empty or unobserved context."""
    engine = PredictionEngine()
    unigram = engine.get_base_distribution()

    dist = engine.predict_r2(particles=[], patterns=None, context=b"unknown_context")
    assert dist.shape == (256,)
    assert abs(float(np.sum(dist)) - 1.0) < 1e-6
    # Should match unigram prior within numerical precision
    assert np.allclose(dist, unigram, atol=1e-5)


def test_inference_bounded_memory():
    """Verify inference turn maintains bounded memory and does not allocate particles."""
    model = IOTAModel()
    model.initialize({"max_context": 16, "max_particles": 1024})

    # Execute chat turn on unfamiliar prompt
    metrics = chat_turn(model, "Completely unfamiliar prompt XYZ 123", max_bytes=30)
    # Peak RAM should be well under 1.0 MiB (typically < 0.1 MiB)
    assert metrics["peak_ram_mb"] < 0.5, f"Expected < 0.5 MiB, got {metrics['peak_ram_mb']:.2f} MiB"


def test_generalization_paraphrases_base_instruct():
    """Verify model successfully generalizes across question paraphrases using R2."""
    import os
    ckpt = "checkpoints/base_instruct.json"
    if not os.path.exists(ckpt):
        cand = os.path.join(os.path.dirname(__file__), "..", ckpt)
        if os.path.exists(cand):
            ckpt = cand

    if not os.path.exists(ckpt):
        pytest.skip("base_instruct.json checkpoint not available for integration test.")

    model = IOTAModel()
    model.load(ckpt)

    test_pairs = [
        ("Could you tell me what your name is?", "IOTA-LM"),
        ("what is your name again", "IOTA-LM"),
        ("What is the capital city of France?", "Paris"),
        ("Explain Shannon entropy", "Shannon entropy"),
        ("Can you define an Information Particle for me?", "Information Particle"),
    ]

    for question, expected_substr in test_pairs:
        metrics = chat_turn(model, question, max_bytes=100, temperature=0.0, seed=42)
        resp = metrics["response"]
        assert expected_substr.lower() in resp.lower(), (
            f"Question: '{question}' failed to produce expected substring '{expected_substr}'. Got: '{resp}'"
        )


def test_temperature_sweep_consistency():
    """Verify greedy (T=0) produces deterministic argmax, while higher T scales soft distributions."""
    import os
    ckpt = "checkpoints/base_instruct.json"
    if not os.path.exists(ckpt):
        cand = os.path.join(os.path.dirname(__file__), "..", ckpt)
        if os.path.exists(cand):
            ckpt = cand

    if not os.path.exists(ckpt):
        pytest.skip("base_instruct.json checkpoint not available for temperature sweep test.")

    model = IOTAModel()
    model.load(ckpt)

    prompt = "whats your name"
    # Greedy decoding should be identical on repeated runs and contain core entity
    r_greedy1 = chat_turn(model, prompt, max_bytes=50, temperature=0.0)["response"]
    r_greedy2 = chat_turn(model, prompt, max_bytes=50, temperature=0.0)["response"]
    assert r_greedy1 == r_greedy2
    assert "IOTA-LM" in r_greedy1

    # Temperature 0.7 should also generate non-empty, valid text
    r_t07 = chat_turn(model, prompt, max_bytes=50, temperature=0.7, seed=42)["response"]
    assert len(r_t07) > 0

