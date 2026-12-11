"""InformationParticle: core primitive of the IOTA-LM architecture.

Each particle represents a byte-pattern context and maintains:
- Laplace-smoothed frequency counts over 256 possible next bytes
- Bounded relationship list to other particles
- EMA utility score reflecting predictive benefit
- Compact prediction-history ring buffer
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# FNV-1a 32-bit hash (duplicated here so particle.py is self-contained)
# ---------------------------------------------------------------------------

def _fnv1a_32(data: bytes) -> int:
    """Return the 32-bit FNV-1a hash of *data*."""
    h = 2166136261  # offset basis
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


# ---------------------------------------------------------------------------
# InformationParticle
# ---------------------------------------------------------------------------

@dataclass
class InformationParticle:
    """An Information Particle (IP) in the IOTA-LM architecture.

    Parameters
    ----------
    context:
        The byte pattern (1–8 bytes) that this particle represents.
    created_at:
        Training step at which this particle was created.

    Notes
    -----
    ``counts`` stores *raw* occurrence counts (uint32).  ``predict()`` returns
    Laplace-smoothed probabilities so it is always a valid distribution.
    ``relationships`` is bounded at ``MAX_RELATIONSHIPS`` entries.
    """

    MAX_RELATIONSHIPS: ClassVar[int] = 32
    MAX_HISTORY: ClassVar[int] = 16
    MAX_CONTEXT: ClassVar[int] = 64


    # --- core fields --------------------------------------------------------
    context: bytes
    created_at: int = 0

    # Derived / computed after __post_init__
    particle_id: int = field(init=False)
    counts: np.ndarray = field(init=False)        # shape (256,), dtype uint32
    total: int = field(init=False, default=0)
    relationships: list[tuple[int, float, int]] = field(init=False)
    utility: float = field(init=False, default=0.0)
    history: collections.deque = field(init=False)
    access_count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Validate context and initialise derived fields."""
        if not (1 <= len(self.context) <= self.MAX_CONTEXT):
            raise ValueError(
                f"context must be 1–{self.MAX_CONTEXT} bytes, got {len(self.context)}"
            )
        self.particle_id = _fnv1a_32(self.context)
        self.counts = np.zeros(256, dtype=np.uint32)
        self.total = 0
        self.relationships = []
        self.history = collections.deque(maxlen=self.MAX_HISTORY)
        self.access_count = 0

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, alpha: float = 1.0) -> np.ndarray:
        """Return Laplace-smoothed probability distribution over 256 bytes.

        Parameters
        ----------
        alpha:
            Laplace (additive) smoothing strength.  Default 1.0 gives
            standard add-one smoothing.

        Returns
        -------
        np.ndarray
            Shape ``(256,)``, dtype ``float64``, sums to 1.0, all values > 0.
        """
        smoothed = self.counts.astype(np.float64) + alpha
        total_smoothed = smoothed.sum()
        return smoothed / total_smoothed  # always sums to 1.0

    # ------------------------------------------------------------------
    # Count updates
    # ------------------------------------------------------------------

    def update_counts(self, byte: int) -> None:
        """Increment the frequency count for *byte* and ``total``.

        Parameters
        ----------
        byte:
            Observed next byte (0–255).
        """
        if not (0 <= byte <= 255):
            raise ValueError(f"byte must be 0–255, got {byte}")
        self.counts[byte] += 1
        self.total += 1
        self.access_count += 1

    # ------------------------------------------------------------------
    # Relationship management
    # ------------------------------------------------------------------

    def add_relationship(
        self, target_id: int, weight: float, rtype: int
    ) -> bool:
        """Add a directed relationship to *target_id*.

        Parameters
        ----------
        target_id:
            Particle ID of the target.
        weight:
            Initial relationship weight, clamped to [0, 1].
        rtype:
            Relationship type code (application-defined integer).

        Returns
        -------
        bool
            ``True`` if added; ``False`` if the relationship list is full or
            the relationship already exists.
        """
        if len(self.relationships) >= self.MAX_RELATIONSHIPS:
            return False
        w = float(weight)
        weight = 0.0 if w < 0.0 else (1.0 if w > 1.0 else w)
        # Avoid duplicates
        for tid, _, _ in self.relationships:
            if tid == target_id:
                return False
        self.relationships.append((target_id, weight, rtype))
        return True

    def reinforce_relationship(self, target_id: int, delta_w: float) -> None:
        """Increase (or decrease) the weight of an existing relationship.

        If *target_id* is not found, the call is a no-op.

        Parameters
        ----------
        target_id:
            Particle ID whose relationship weight to adjust.
        delta_w:
            Signed weight delta; result is clamped to [0, 1].
        """
        for i, (tid, w, rt) in enumerate(self.relationships):
            if tid == target_id:
                nw = w + delta_w
                new_w = 0.0 if nw < 0.0 else (1.0 if nw > 1.0 else float(nw))
                self.relationships[i] = (tid, new_w, rt)
                return

    def decay_relationships(self, decay: float = 0.001) -> None:
        """Apply multiplicative decay to all relationship weights.

        Parameters
        ----------
        decay:
            Decay amount subtracted from each weight; result clamped to 0.
        """
        if not self.relationships:
            return
        self.relationships = [
            (tid, 0.0 if w - decay < 0.0 else (1.0 if w - decay > 1.0 else float(w - decay)), rt)
            for tid, w, rt in self.relationships
        ]

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def update_utility(self, benefit: float, gamma: float = 0.1) -> None:
        """Update utility via exponential moving average.

        Parameters
        ----------
        benefit:
            Measured benefit (non-negative).
        gamma:
            EMA learning rate.  ``utility ← (1-γ)·utility + γ·benefit``.
        """
        self.utility = (1.0 - gamma) * self.utility + gamma * float(benefit)

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def record_prediction(self, pred_prob: float, actual: int) -> None:
        """Push a (predicted_probability, actual_byte) pair onto the history ring.

        Parameters
        ----------
        pred_prob:
            Predicted probability assigned to *actual*.
        actual:
            The byte that was actually observed (0–255).
        """
        self.history.append((float(pred_prob), int(actual)))

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dictionary using sparse count encoding.

        Returns
        -------
        dict
            All fields encoded as basic Python types.
        """
        nz_idx = np.flatnonzero(self.counts)
        counts_sparse = {int(i): int(self.counts[i]) for i in nz_idx}
        return {
            "particle_id": self.particle_id,
            "context": list(self.context),
            "counts_sparse": counts_sparse,
            "total": self.total,
            "relationships": list(self.relationships),
            "utility": round(self.utility, 6),
            "history": list(self.history),
            "access_count": self.access_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "InformationParticle":
        """Deserialise an ``InformationParticle`` from a dictionary.

        Supports both sparse (``counts_sparse``) and legacy dense (``counts``) formats.
        """
        ctx = bytes(d["context"])
        p = cls(context=ctx, created_at=d.get("created_at", 0))
        if "counts_sparse" in d:
            p.counts = np.zeros(256, dtype=np.uint32)
            for idx_str, val in d["counts_sparse"].items():
                p.counts[int(idx_str)] = int(val)
        elif "counts" in d:
            p.counts = np.array(d["counts"], dtype=np.uint32)
        p.total = int(d["total"])
        p.relationships = [tuple(r) for r in d.get("relationships", [])]  # type: ignore[misc]
        p.utility = float(d.get("utility", 0.0))
        p.history = collections.deque(
            [tuple(h) for h in d.get("history", [])], maxlen=cls.MAX_HISTORY
        )
        p.access_count = int(d.get("access_count", 0))
        return p

    # ------------------------------------------------------------------
    # Memory estimate
    # ------------------------------------------------------------------

    def __sizeof__(self) -> int:
        """Estimate the memory footprint in bytes.

        Returns
        -------
        int
            Approximate size in bytes (not including Python object overhead).
        """
        base = object.__sizeof__(self)
        base += self.counts.nbytes          # 256 * 4 = 1 024 bytes
        base += len(self.context)
        base += len(self.relationships) * 24  # ~3 items * 8 bytes each
        base += len(self.history) * 16
        return base

    def __repr__(self) -> str:
        return (
            f"InformationParticle(id={self.particle_id:#010x}, "
            f"ctx={self.context!r}, total={self.total}, utility={self.utility:.4f})"
        )
