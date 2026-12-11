"""TransformationEngine: drives the IOTA-LM activate/transform/predict/learn/consolidate loop."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING


import numpy as np

from iota.core.particle import InformationParticle

if TYPE_CHECKING:
    from iota.memory.storage import KnowledgeStore


class TransformationEngine:
    """Implements the five-phase IOTA-LM transformation law.

    Parameters
    ----------
    max_ops_per_byte:
        Hard cap on the number of operations consumed per input byte.
    alpha:
        Relationship reinforcement rate.
    beta:
        Relationship decay rate.
    gamma:
        Utility EMA learning rate.
    """

    def __init__(
        self,
        max_ops_per_byte: int = 32,
        alpha: float = 0.1,
        beta: float = 0.001,
        gamma: float = 0.1,
        knowledge_store: "KnowledgeStore" | None = None,
        relationship_graph: Any = None,
        computation_budget: Any = None,
        interaction_manager: Any = None,
        max_context: int = 8,
        learning_rate: float = 0.1,
        **kwargs: Any,
    ) -> None:
        self.max_ops_per_byte: int = kwargs.get("budget_per_byte", max_ops_per_byte)
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.knowledge_store = knowledge_store
        self.relationship_graph = relationship_graph
        self.computation_budget = computation_budget
        self.interaction_manager = interaction_manager
        self.max_context: int = max_context
        self.learning_rate: float = learning_rate
        self.frozen: bool = False
        self._recent_active: list[InformationParticle] = []
        self._context_buffer: bytearray = bytearray()


    # ------------------------------------------------------------------
    # Phase 1 – ACTIVATE
    # ------------------------------------------------------------------

    def activate(
        self, context: bytes, store: "KnowledgeStore" | None = None
    ) -> list[InformationParticle]:
        """Return particles whose context matches a suffix of *context*.

        Suffix lengths checked: 1 .. min(max_context, len(context)).
        At most 16 particles are returned (longer suffixes take priority).

        Parameters
        ----------
        context:
            Recent byte history (the lookup key).
        store:
            The knowledge store to query.

        Returns
        -------
        list[InformationParticle]
            Activated particles, longest-suffix match first.
        """
        if store is None:
            store = self.knowledge_store
        if store is None:
            return []

        active: list[InformationParticle] = []
        max_len = min(self.max_context, len(context))
        max_active = max(16, self.max_context)
        for length in range(max_len, 0, -1):
            suffix = context[-length:]
            particle = store.get_by_context(suffix)
            if particle is not None:
                particle.access_count += 1
                active.append(particle)
                if len(active) >= max_active:
                    break
        self._recent_active = active
        return active


    # ------------------------------------------------------------------
    # Phase 2 – TRANSFORM
    # ------------------------------------------------------------------

    def transform(
        self,
        particles: list[InformationParticle],
        byte: int,
        ops_budget: int,
    ) -> int:
        """Update counts and relationship weights for active particles.

        Each particle consumes 1 operation for a count update plus 1 for each
        co-activation reinforcement (capped by *ops_budget*).

        Parameters
        ----------
        particles:
            Particles activated in Phase 1.
        byte:
            The input byte being processed.
        ops_budget:
            Maximum operations allowed for this call.

        Returns
        -------
        int
            Number of operations actually used.
        """
        ops_used = 0
        # Phase 2A: Update transition counts for all active particles first
        for p in particles:
            if ops_used >= ops_budget:
                break
            p.update_counts(byte)
            ops_used += 1

        # Phase 2B: Reinforce relationships among co-activated particles with remaining budget
        if len(particles) > 1 and ops_used < ops_budget:
            for i, p in enumerate(particles):
                if ops_used >= ops_budget:
                    break
                for other in particles[i + 1 :]:
                    if ops_used >= ops_budget:
                        break
                    added = p.add_relationship(other.particle_id, self.alpha, 0)
                    if not added:
                        p.reinforce_relationship(other.particle_id, self.alpha)
                    ops_used += 1

        # Phase 2C: Apply background decay to all existing relationships
        for p in particles:
            p.decay_relationships(self.beta)

        return ops_used

    # ------------------------------------------------------------------
    # Phase 3 – PREDICT
    # ------------------------------------------------------------------

    def predict(
        self,
        particles: list[InformationParticle],
        store: "KnowledgeStore",
    ) -> np.ndarray:
        """Blend particle predictions into a single distribution.

        Weights are computed as a softmax over utility scores.
        Fallback to uniform 1/256 when no particles are active.

        The output is guaranteed to:
        - sum to 1.0 (within floating-point tolerance)
        - have all values >= 1e-10

        Parameters
        ----------
        particles:
            Active particles whose predictions are to be blended.
        store:
            Knowledge store (not used directly; available for future use).

        Returns
        -------
        np.ndarray
            Shape ``(256,)``, dtype ``float64``.
        """
        if not particles:
            return np.full(256, 1.0 / 256.0, dtype=np.float64)

        utilities = np.array([p.utility for p in particles], dtype=np.float64)
        # Numerically stable softmax
        utilities -= utilities.max()
        weights = np.exp(utilities)
        weights /= weights.sum()

        blended = np.zeros(256, dtype=np.float64)
        for w, p in zip(weights, particles):
            blended += w * p.predict()

        # Enforce floor and re-normalise
        blended = np.maximum(blended, 1e-10)
        blended /= blended.sum()
        return blended

    def freeze(self) -> None:
        """Freeze transformation engine: prevent creating new particles."""
        self.frozen = True

    def unfreeze(self) -> None:
        """Unfreeze transformation engine: allow particle creation."""
        self.frozen = False

    def observe(self, byte: int) -> None:
        """Feed an observed byte into the transformation engine."""
        self._context_buffer.append(byte)
        if len(self._context_buffer) > self.max_context:
            self._context_buffer = self._context_buffer[-self.max_context:]
        # Register or update particle for current context suffixes in knowledge_store only if not frozen
        if not self.frozen and self.knowledge_store is not None:
            ctx = bytes(self._context_buffer)
            for length in range(1, min(len(ctx), self.max_context) + 1):
                suffix = ctx[-length:]
                p = self.knowledge_store.get_or_create(suffix)
                p.access_count += 1


    # ------------------------------------------------------------------
    # Phase 4 – LEARN
    # ------------------------------------------------------------------

    def learn(
        self,
        *args,
        **kwargs,
    ) -> None:
        """Update utility or execute local transformation.

        Supports both:
          learn(target: int)
          learn(particles, predicted_prob_of_actual, actual_byte, ops_used)
        """
        if len(args) == 1 and isinstance(args[0], int):
            target = int(args[0])
            if self._recent_active:
                self.transform(self._recent_active, target, self.max_ops_per_byte)
            return

        if len(args) >= 4:
            particles = args[0]
            predicted_prob_of_actual = args[1]
            actual_byte = args[2]
            ops_used = args[3]
            prob = max(float(predicted_prob_of_actual), 1e-300)
            benefit = max(0.0, math.log2(prob) - math.log2(1.0 / 256.0))
            cost = ops_used / max(self.max_ops_per_byte, 1)
            net_benefit = benefit - cost
            for p in particles:
                p.update_utility(max(0.0, net_benefit), gamma=self.gamma)
                p.record_prediction(prob, actual_byte)

    def reset_context(self) -> None:
        """Clear transient context and active particle buffer."""
        self._context_buffer.clear()
        self._recent_active.clear()

    def to_dict(self) -> dict:
        """Serialise engine configuration."""
        return {
            "max_ops_per_byte": self.max_ops_per_byte,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "max_context": self.max_context,
            "learning_rate": self.learning_rate,
        }

    def from_dict(self, data: dict) -> None:
        """Restore engine configuration from dictionary."""
        self.max_ops_per_byte = data.get("max_ops_per_byte", self.max_ops_per_byte)
        self.alpha = data.get("alpha", self.alpha)
        self.beta = data.get("beta", self.beta)
        self.gamma = data.get("gamma", self.gamma)
        self.max_context = data.get("max_context", self.max_context)
        self.learning_rate = data.get("learning_rate", self.learning_rate)

    # ------------------------------------------------------------------
    # Phase 5 – CONSOLIDATE
    # ------------------------------------------------------------------

    def consolidate(self, store: "KnowledgeStore", max_particles: int) -> int:
        """Evict lowest-utility particles when the store is over capacity.

        Parameters
        ----------
        store:
            The knowledge store to trim.
        max_particles:
            Maximum allowed number of particles.

        Returns
        -------
        int
            Number of particles evicted.
        """
        excess = store.size() - max_particles
        if excess <= 0:
            return 0

        # Sort particles by utility ascending; evict the weakest
        sorted_ids = sorted(
            store.particles.keys(),
            key=lambda pid: store.particles[pid].utility,
        )
        evicted = 0
        for pid in sorted_ids[:excess]:
            store.evict(pid)
            evicted += 1
        return evicted

