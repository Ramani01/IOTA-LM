"""KnowledgeStore: hash-indexed, capacity-bounded particle storage with serialisation."""

from __future__ import annotations

import gzip
import json
from typing import Any, Optional


from iota.core.particle import InformationParticle


def _fnv1a_32(data: bytes) -> int:
    """Return the 32-bit FNV-1a hash of *data*.

    Parameters
    ----------
    data:
        Arbitrary bytes to hash.

    Returns
    -------
    int
        32-bit unsigned hash value.
    """
    h = 2166136261  # FNV offset basis
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


class KnowledgeStore:
    """Manages the full population of :class:`InformationParticle` objects.

    Parameters
    ----------
    max_particles:
        Hard capacity limit.  When exceeded, callers should invoke
        :meth:`evict` to prune the store.
    """

    def __init__(
        self,
        max_particles: int = 65536,
        max_relationships: int = 16,
        **kwargs: Any,
    ) -> None:
        self.max_particles: int = max_particles
        self.max_relationships: int = max_relationships
        self.particles: dict[int, InformationParticle] = {}
        self.context_index: dict[bytes, int] = {}
        self._total_bytes_est: int = 0


    # ------------------------------------------------------------------
    # Core access
    # ------------------------------------------------------------------

    def get_or_create(self, context: bytes, step: int = 0) -> InformationParticle:
        """Return the particle for *context*, creating one if absent.

        Parameters
        ----------
        context:
            Byte pattern (1–8 bytes) that identifies the particle.
        step:
            Current training step (used as ``created_at`` for new particles).

        Returns
        -------
        InformationParticle
            Existing or newly created particle.
        """
        existing_pid = self.context_index.get(context)
        if existing_pid is not None:
            existing = self.particles.get(existing_pid)
            if existing is not None:
                return existing

        particle_id = self._fnv1a_hash(context)
        if particle_id in self.particles:
            return self.particles[particle_id]

        particle = InformationParticle(context=context, created_at=step)
        self.particles[particle_id] = particle
        self.context_index[context] = particle_id
        self._total_bytes_est += particle.__sizeof__()
        return particle

    def get(self, particle_id: int) -> Optional[InformationParticle]:
        """Look up a particle by its numeric ID.

        Parameters
        ----------
        particle_id:
            32-bit FNV-1a hash of the particle's context.

        Returns
        -------
        Optional[InformationParticle]
            The particle, or ``None`` if not found.
        """
        return self.particles.get(particle_id)

    def get_by_context(self, context: bytes) -> Optional[InformationParticle]:
        """Look up a particle by its context bytes.

        Parameters
        ----------
        context:
            Byte pattern to look up.

        Returns
        -------
        Optional[InformationParticle]
            The particle, or ``None`` if not found.
        """
        particle_id = self.context_index.get(context)
        if particle_id is None:
            return None
        return self.particles.get(particle_id)

    def evict(self, particle_id: int) -> None:
        """Remove a particle from the store.

        Parameters
        ----------
        particle_id:
            ID of the particle to remove.  No-op if not present.
        """
        particle = self.particles.pop(particle_id, None)
        if particle is not None:
            self.context_index.pop(particle.context, None)
            self._total_bytes_est = max(0, self._total_bytes_est - particle.__sizeof__())

    # ------------------------------------------------------------------
    # Size / memory
    # ------------------------------------------------------------------

    def size(self) -> int:
        """Return the current number of particles in the store.

        Returns
        -------
        int
            Particle count.
        """
        return len(self.particles)

    def total_bytes(self) -> int:
        """Estimate the total memory footprint of all particles in bytes in O(1)."""
        return self._total_bytes_est

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialise the store to a dictionary."""
        return {
            "max_particles": self.max_particles,
            "particles": {
                str(pid): p.to_dict() for pid, p in self.particles.items()
            },
        }

    def from_dict(self, data: dict) -> None:
        """Deserialise the store from a dictionary."""
        self.max_particles = int(data.get("max_particles", self.max_particles))
        self.particles = {}
        self.context_index = {}
        self._total_bytes_est = 0
        for pid_str, pdict in data.get("particles", {}).items():
            p = InformationParticle.from_dict(pdict)
            self.particles[p.particle_id] = p
            self.context_index[p.context] = p.particle_id
            self._total_bytes_est += p.__sizeof__()

    def save(self, path: str) -> None:
        """Serialise the store to a JSON (or gzipped .json.gz) file at *path*."""
        data = self.to_dict()
        if str(path).endswith(".gz"):
            with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as fh:
                json.dump(data, fh, separators=(",", ":"))
        else:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, separators=(",", ":"))

    def load(self, path: str) -> None:
        """Deserialise the store from a JSON (or gzipped .json.gz) file at *path*."""
        with open(path, "rb") as raw_fh:
            magic = raw_fh.read(2)
        if magic == b"\x1f\x8b":
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
        else:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        self.from_dict(data)


    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fnv1a_hash(self, data: bytes) -> int:
        """Compute the 32-bit FNV-1a hash of *data*.

        Parameters
        ----------
        data:
            Bytes to hash.

        Returns
        -------
        int
            32-bit unsigned integer hash.
        """
        return _fnv1a_32(data)

    def __repr__(self) -> str:
        return (
            f"KnowledgeStore(size={self.size()}, "
            f"capacity={self.max_particles}, "
            f"memory≈{self.total_bytes() // 1024} KiB)"
        )
