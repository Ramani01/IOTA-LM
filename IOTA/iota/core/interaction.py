"""InteractionManager: neighbourhood selection, update scheduling, conflict resolution."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING


import numpy as np

from iota.core.particle import InformationParticle

if TYPE_CHECKING:
    from iota.memory.storage import KnowledgeStore


class InteractionManager:
    """Manages inter-particle interactions within the IOTA-LM engine.

    Parameters
    ----------
    max_fanout:
        Maximum number of neighbour particles returned by
        :meth:`select_neighborhood`.
    """

    def __init__(self, max_fanout: int = 16, max_relationships: int | None = None, **kwargs: Any) -> None:
        if max_relationships is not None:
            max_fanout = max_relationships
        self.max_fanout: int = max_fanout


    # ------------------------------------------------------------------
    # Neighbourhood selection
    # ------------------------------------------------------------------

    def select_neighborhood(
        self,
        particle: InformationParticle,
        store: "KnowledgeStore",
    ) -> list[InformationParticle]:
        """Return up to *max_fanout* related particles sorted by weight.

        Only relationships whose targets exist in *store* are included.
        Results are sorted by relationship weight, descending.

        Parameters
        ----------
        particle:
            The source particle.
        store:
            The knowledge store to look up neighbours in.

        Returns
        -------
        list[InformationParticle]
            Neighbouring particles, highest-weight first.
        """
        scored: list[tuple[float, InformationParticle]] = []
        for target_id, weight, _rtype in particle.relationships:
            neighbour = store.get(target_id)
            if neighbour is not None:
                scored.append((weight, neighbour))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[: self.max_fanout]]

    # ------------------------------------------------------------------
    # Update scheduling
    # ------------------------------------------------------------------

    def schedule_updates(
        self,
        active_particles: list[InformationParticle],
        budget: int,
    ) -> list[InformationParticle]:
        """Return the subset of particles to update this step, within *budget*.

        Particles are prioritised by utility (highest first).  At most
        *budget* particles are returned.

        Parameters
        ----------
        active_particles:
            Candidates for updating this step.
        budget:
            Maximum number of particles to schedule.

        Returns
        -------
        list[InformationParticle]
            Scheduled particles, highest-utility first.
        """
        sorted_particles = sorted(
            active_particles, key=lambda p: p.utility, reverse=True
        )
        return sorted_particles[:budget]

    # ------------------------------------------------------------------
    # Conflict resolution
    # ------------------------------------------------------------------

    def resolve_conflicts(
        self, particles: list[InformationParticle]
    ) -> np.ndarray:
        """Produce a consensus prediction by utility-weighted average.

        If *particles* is empty, returns a uniform distribution.

        Parameters
        ----------
        particles:
            Particles whose predictions may conflict.

        Returns
        -------
        np.ndarray
            Shape ``(256,)``, dtype ``float64``, sums to 1.0, all >= 1e-10.
        """
        if not particles:
            return np.full(256, 1.0 / 256.0, dtype=np.float64)

        utilities = np.array([p.utility for p in particles], dtype=np.float64)
        # Use softmax-style weights so all utilities contribute positively
        utilities -= utilities.max()
        weights = np.exp(utilities)
        total_w = weights.sum()
        if total_w == 0.0:
            weights = np.ones(len(particles), dtype=np.float64)
            total_w = float(len(particles))
        weights /= total_w

        blended = np.zeros(256, dtype=np.float64)
        for w, p in zip(weights, particles):
            blended += w * p.predict()

        blended = np.maximum(blended, 1e-10)
        blended /= blended.sum()
        return blended
