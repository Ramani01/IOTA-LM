"""ConsolidationEngine: consolidation, pruning, and merging of InformationParticles."""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Optional
import numpy as np

if TYPE_CHECKING:
    from iota.memory.storage import KnowledgeStore
    from iota.core.particle import InformationParticle


class ConsolidationEngine:
    """Manages memory consolidation, pruning low-utility particles, and merging patterns.

    Parameters
    ----------
    min_utility:
        Particles with utility below this threshold are eligible for eviction.
    merge_threshold:
        Cosine similarity threshold between count vectors to consider two particles for merging.
    """

    def __init__(self, min_utility: float = 0.01, merge_threshold: float = 0.95) -> None:
        self.min_utility = min_utility
        self.merge_threshold = merge_threshold
        self._scan_cursor: int = 0

    def evict_candidates(self, store: KnowledgeStore, n: int) -> list[int]:
        """Identify *n* particles with lowest utility scores in O(N log n)."""
        if not store.particles or n <= 0:
            return []
        candidates = (
            p for p in store.particles.values()
            if b"Assistant:" not in p.context and b"User:" not in p.context
        )
        lowest = heapq.nsmallest(n, candidates, key=lambda p: (p.utility, -p.access_count))
        return [p.particle_id for p in lowest]

    def consolidate(self, store: KnowledgeStore) -> int:
        """Prune low-utility or excess particles from *store*.

        If store.size() exceeds store.max_particles, evicts enough particles
        to bring the store under capacity. Also prunes particles below min_utility
        if they are not recent.

        Parameters
        ----------
        store:
            The active KnowledgeStore.

        Returns
        -------
        int
            Number of evicted particles.
        """
        evicted = 0
        current_size = store.size()
        max_size = store.max_particles

        # If over capacity, prune excess
        if current_size > max_size:
            excess = current_size - max_size
            candidates = self.evict_candidates(store, excess)
            for pid in candidates:
                store.evict(pid)
                evicted += 1

        # Also prune dead particles using a rotating cursor across the store
        keys = list(store.particles.keys())
        if keys:
            start = self._scan_cursor % len(keys)
            sample_ids = keys[start : start + 100]
            self._scan_cursor = (start + 100) % len(keys)
            for pid in sample_ids:
                p = store.get(pid)
                if (
                    p is not None
                    and p.utility < self.min_utility
                    and p.access_count < 2
                    and b"Assistant:" not in p.context
                    and b"User:" not in p.context
                ):
                    store.evict(pid)
                    evicted += 1

        return evicted

    def should_merge(self, p1: InformationParticle, p2: InformationParticle) -> bool:
        """Check if two particles have highly similar prediction distributions."""
        v1 = p1.predict()
        v2 = p2.predict()
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return False
        cos_sim = float(np.dot(v1, v2) / (norm1 * norm2))
        return cos_sim >= self.merge_threshold

    def merge(self, p1: InformationParticle, p2: InformationParticle) -> InformationParticle:
        """Merge p2 into p1 by combining counts and taking the max utility."""
        p1.counts += p2.counts
        p1.total += p2.total
        p1.utility = max(p1.utility, p2.utility)
        p1.access_count += p2.access_count
        return p1

    def run(self, store: KnowledgeStore, max_particles: Optional[int] = None) -> dict:
        """Execute a full consolidation cycle and return statistics."""
        initial_size = store.size()
        evicted = self.consolidate(store)
        return {
            "initial_size": initial_size,
            "final_size": store.size(),
            "evicted": evicted,
        }

