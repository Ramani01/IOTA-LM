"""RelationshipGraph: thin statistics wrapper over inter-particle relationship edges."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING


from iota.core.particle import InformationParticle

if TYPE_CHECKING:
    from iota.memory.storage import KnowledgeStore


class RelationshipGraph:
    """Tracks aggregate statistics about inter-particle directed edges.

    The authoritative relationship data lives inside each
    :class:`~iota.core.particle.InformationParticle`; this class provides a
    queryable, statistics-only view over those edges.

    Notes
    -----
    Edges are **not** stored redundantly here — all mutations go through the
    particle objects themselves.  This keeps memory usage bounded.
    """

    def __init__(self, max_relationships: int = 16, **kwargs: Any) -> None:
        self.max_relationships: int = max_relationships
        # Lightweight edge registry: src_id -> list[(dst_id, weight, rtype)]
        # Kept in sync lazily; use particle.relationships as source of truth.
        self._edge_cache: dict[int, list[tuple[int, float, int]]] = {}


    # ------------------------------------------------------------------
    # Edge management
    # ------------------------------------------------------------------

    def add_edge(
        self,
        src_id: int,
        dst_id: int,
        weight: float,
        rtype: int,
    ) -> None:
        """Register a directed edge from *src_id* to *dst_id*.

        Parameters
        ----------
        src_id:
            Source particle ID.
        dst_id:
            Destination particle ID.
        weight:
            Edge weight in [0, 1].
        rtype:
            Relationship type code.
        """
        edges = self._edge_cache.setdefault(src_id, [])
        # Avoid duplicates
        for i, (d, _w, _r) in enumerate(edges):
            if d == dst_id:
                edges[i] = (dst_id, float(weight), int(rtype))
                return
        edges.append((int(dst_id), float(weight), int(rtype)))

    def get_neighbors(
        self,
        particle_id: int,
        store: "KnowledgeStore",
    ) -> list[tuple[int, float]]:
        """Return (particle_id, weight) pairs for neighbours of *particle_id*.

        Results are sorted by weight, descending.  Only neighbours present in
        *store* are included.

        Parameters
        ----------
        particle_id:
            The source particle whose neighbours are requested.
        store:
            Knowledge store for existence checks.

        Returns
        -------
        list[tuple[int, float]]
            ``[(neighbour_id, weight), ...]`` sorted by weight descending.
        """
        particle = store.get(particle_id)
        if particle is None:
            return []

        # Use the particle's own relationship list as the source of truth
        result: list[tuple[int, float]] = []
        for target_id, weight, _rtype in particle.relationships:
            if store.get(target_id) is not None:
                result.append((target_id, weight))

        result.sort(key=lambda x: x[1], reverse=True)
        return result

    def prune_weak(
        self,
        particle: InformationParticle,
        threshold: float = 0.01,
    ) -> int:
        """Remove relationships below *threshold* from *particle*.

        Parameters
        ----------
        particle:
            Particle whose relationships are pruned in-place.
        threshold:
            Minimum weight to retain.

        Returns
        -------
        int
            Number of relationships removed.
        """
        before = len(particle.relationships)
        particle.relationships = [
            (tid, w, rt)
            for tid, w, rt in particle.relationships
            if w >= threshold
        ]
        # Sync cache
        self._edge_cache[particle.particle_id] = [
            (tid, w, rt) for tid, w, rt in particle.relationships
        ]
        return before - len(particle.relationships)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        """Return aggregate statistics over all cached edges.

        Returns
        -------
        dict
            Keys: ``edge_count``, ``avg_weight``, ``min_weight``,
            ``max_weight``, ``src_count``.
        """
        all_edges = [
            (dst, w, rt)
            for edges in self._edge_cache.values()
            for dst, w, rt in edges
        ]
        if not all_edges:
            return {
                "edge_count": 0,
                "avg_weight": 0.0,
                "min_weight": 0.0,
                "max_weight": 0.0,
                "src_count": 0,
            }
        weights = [w for _, w, _ in all_edges]
        return {
            "edge_count": len(all_edges),
            "avg_weight": sum(weights) / len(weights),
            "min_weight": min(weights),
            "max_weight": max(weights),
            "src_count": len(self._edge_cache),
        }

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"RelationshipGraph(edges={s['edge_count']}, "
            f"src_count={s['src_count']}, avg_w={s['avg_weight']:.4f})"
        )
