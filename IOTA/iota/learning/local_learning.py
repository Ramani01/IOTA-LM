"""Local learning law: delta_U_i = alpha * B_i - beta * C_i - gamma * S_i."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Sequence
import numpy as np

if TYPE_CHECKING:
    from iota.memory.storage import KnowledgeStore
    from iota.core.particle import InformationParticle


class LocalLearningLaw:
    """Calculates credit and updates particle utilities locally.

    Parameters
    ----------
    alpha:
        Weight for predictive benefit B_i.
    beta:
        Weight for computational cost C_i.
    gamma:
        Weight for storage cost S_i.
    learning_rate:
        EMA smoothing factor for utility updates.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.01,
        gamma: float = 0.001,
        learning_rate: float = 0.1,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.learning_rate = float(learning_rate)

    def compute_benefit(
        self,
        predicted_prob: float,
        baseline_prob: float = 1.0 / 256.0,
    ) -> float:
        """Calculate predictive benefit as reduction in cross-entropy over baseline.

        Parameters
        ----------
        predicted_prob:
            The model/particle assigned probability to the actual target byte.
        baseline_prob:
            Uniform baseline probability (1/256).

        Returns
        -------
        float
            Positive value when prediction was better than uniform baseline.
        """
        p = max(predicted_prob, 1e-12)
        base_bits = -math.log2(baseline_prob)
        actual_bits = -math.log2(p)
        return max(0.0, base_bits - actual_bits)

    def compute_cost(self, ops_used: int, max_ops: int = 32) -> float:
        """Calculate normalized computational cost."""
        return float(ops_used) / float(max(max_ops, 1))

    def compute_storage(self, particle: InformationParticle) -> float:
        """Calculate normalized storage cost based on memory footprint in KiB."""
        return particle.__sizeof__() / 1024.0

    def delta_utility(
        self,
        predicted_prob: float,
        target: int,
        ops_used: int,
        max_ops: int,
        particle: InformationParticle,
    ) -> float:
        """Compute net utility adjustment delta_U."""
        b = self.compute_benefit(predicted_prob)
        c = self.compute_cost(ops_used, max_ops)
        s = self.compute_storage(particle)
        return self.alpha * b - self.beta * c - self.gamma * s

    def update(
        self,
        knowledge_store: KnowledgeStore,
        target: int,
        prediction: np.ndarray,
        active_ids: Sequence[int] = (),
        ops_used: int = 1,
        max_ops: int = 32,
    ) -> None:
        """Apply local utility updates to all active particles.

        Parameters
        ----------
        knowledge_store:
            Storage holding the particle population.
        target:
            Observed actual byte (0..255).
        prediction:
            Blended prediction distribution over 256 bytes.
        active_ids:
            IDs of particles that contributed to this prediction step.
        ops_used:
            Estimated computation operations executed.
        max_ops:
            Maximum computation budget per step.
        """
        for pid in active_ids:
            particle = knowledge_store.get(pid)
            if particle is None:
                continue

            # Evaluate this particle's own local Laplace probability for target (zero-allocation scalar)
            p_prob = (float(particle.counts[target]) + 1.0) / (float(particle.total) + 256.0)

            # Compute delta
            delta = self.delta_utility(
                predicted_prob=p_prob,
                target=target,
                ops_used=ops_used,
                max_ops=max_ops,
                particle=particle,
            )

            # Update particle's utility using EMA
            particle.update_utility(benefit=delta, gamma=self.learning_rate)

            # Record history
            particle.record_prediction(pred_prob=p_prob, actual=target)

