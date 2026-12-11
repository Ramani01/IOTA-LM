"""Curiosity engine and active learning priority scoring for IOTA-ALS."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional
import numpy as np


class CuriosityScorer:
    """Computes active learning priority score Q(d) = (alpha*N + beta*U + gamma*R + delta*T) / (epsilon + C)."""

    def __init__(
        self,
        alpha: float = 0.35,  # Novelty weight
        beta: float = 0.35,   # Predictive uncertainty weight
        gamma: float = 0.15,  # Relevance weight
        delta: float = 0.15,  # Trust weight
        epsilon: float = 0.1, # Cost regularization
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon

    def compute_novelty(self, text: str, model=None) -> float:
        """Estimate novelty N(d) in [0, 1] based on particle context overlap."""
        if model is None or not hasattr(model, "store"):
            return 0.5  # Neutral default

        words = text.lower().split()[:100]
        if not words:
            return 0.0

        known_count = 0
        store = model.store
        for w in words:
            ctx = w.encode("utf-8")
            if store.get_by_context(ctx) is not None:
                known_count += 1

        overlap = known_count / len(words)
        return float(np.clip(1.0 - overlap, 0.0, 1.0))

    def compute_uncertainty(self, text: str, model=None, sample_bytes: int = 128) -> float:
        """Estimate predictive uncertainty U(d) in [0, 1] via sample cross-entropy."""
        if model is None:
            return 0.5

        data = text.encode("utf-8")[:sample_bytes]
        if len(data) < 10:
            return 0.5

        # Evaluate model log loss on slice
        model.reset_context()
        total_loss = 0.0
        for b in data:
            pred = model.predict()
            p = max(float(pred[b]), 1e-12)
            total_loss += -math.log2(p)
            model.observe(b)

        avg_bpb = total_loss / len(data)
        # Normalize BPB (8.0 bits/byte is uniform noise = max uncertainty)
        normalized_u = float(np.clip(avg_bpb / 8.0, 0.0, 1.0))
        return normalized_u

    def compute_relevance(self, text: str, category: str = "") -> float:
        """Estimate educational/structural relevance R(d) in [0, 1]."""
        score = 0.5
        # Reward syntactic structure (paragraphs, punctuation)
        if "\n\n" in text:
            score += 0.2
        if any(punct in text for punct in (".", ";", ":", "?", "!")):
            score += 0.1
        if any(cat in category.lower() for cat in ("science", "programming", "mathematics", "knowledge")):
            score += 0.2
        return float(np.clip(score, 0.0, 1.0))

    def compute_priority(
        self,
        text: str,
        model=None,
        source_trust: float = 0.8,
        category: str = "",
    ) -> Dict[str, float]:
        """Compute full Q(d) priority score."""
        n_score = self.compute_novelty(text, model)
        u_score = self.compute_uncertainty(text, model)
        r_score = self.compute_relevance(text, category)
        t_score = float(np.clip(source_trust, 0.0, 1.0))

        # Normalized cost proxy: C in [0, 1]
        byte_len = len(text.encode("utf-8"))
        c_score = float(np.clip(byte_len / (500 * 1024), 0.01, 1.0))

        numerator = (
            self.alpha * n_score
            + self.beta * u_score
            + self.gamma * r_score
            + self.delta * t_score
        )
        denominator = self.epsilon + c_score
        q_d = numerator / denominator

        return {
            "priority_q": float(q_d),
            "novelty": n_score,
            "uncertainty": u_score,
            "relevance": r_score,
            "trust": t_score,
            "cost_proxy": c_score,
        }

