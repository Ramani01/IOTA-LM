"""Credit assignment: evaluate individual particle contributions counterfactually."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence
import numpy as np

if TYPE_CHECKING:
    from iota.core.particle import InformationParticle


class CreditAssignment:
    """Assigns predictive credit to particles via bounded counterfactual evaluation.

    Parameters
    ----------
    max_counterfactual:
        Maximum number of particles to evaluate counterfactually per step to
        bound CPU overhead.
    """

    def __init__(self, max_counterfactual: int = 8) -> None:
        self.max_counterfactual = max_counterfactual

    def assign(
        self,
        active_particles: Sequence[InformationParticle],
        full_prediction: np.ndarray,
        actual_byte: int,
        engine: Any = None,
    ) -> dict[int, float]:
        """Compute relative credit for each active particle.

        Credit is proportional to how much the particle improved the log-likelihood
        of the actual byte relative to a leave-one-out or baseline mixture.

        Parameters
        ----------
        active_particles:
            Sequence of particles active at the current step.
        full_prediction:
            Blended prediction vector (shape 256).
        actual_byte:
            Target byte (0..255).
        engine:
            Optional engine reference for counterfactual blending.

        Returns
        -------
        dict[int, float]
            Mapping from particle_id to scalar credit value.
        """
        credits: dict[int, float] = {}
        if not active_particles:
            return credits

        target_prob = max(float(full_prediction[actual_byte]), 1e-12)
        target_bits = -math.log2(target_prob)

        # Evaluate up to max_counterfactual particles
        candidates = active_particles[: self.max_counterfactual]
        for p in candidates:
            p_dist = p.predict()
            p_prob = max(float(p_dist[actual_byte]), 1e-12)
            p_bits = -math.log2(p_prob)

            # Positive credit if particle predicted better than average
            credit = max(-2.0, min(2.0, target_bits - p_bits))
            credits[p.particle_id] = float(credit)

        return credits

