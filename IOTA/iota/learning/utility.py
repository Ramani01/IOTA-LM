"""Utility tracker: aggregate and rank particle utilities over time."""

from __future__ import annotations

from typing import Dict, List, Optional


class UtilityTracker:
    """Tracks exponential moving averages of particle predictive utilities.

    Parameters
    ----------
    ema_alpha:
        Smoothing parameter for utility updates.
    """

    def __init__(self, ema_alpha: float = 0.1) -> None:
        self.ema_alpha = float(ema_alpha)
        self._utilities: Dict[int, float] = {}

    def update(self, particle_id: int, delta_u: float) -> None:
        """Update tracked utility for *particle_id*."""
        current = self._utilities.get(particle_id, 0.0)
        self._utilities[particle_id] = (1.0 - self.ema_alpha) * current + self.ema_alpha * float(delta_u)

    def get_utility(self, particle_id: int) -> float:
        """Return tracked utility for *particle_id*, defaulting to 0.0."""
        return self._utilities.get(particle_id, 0.0)

    def get_lowest(self, k: int) -> List[int]:
        """Return IDs of the *k* particles with lowest utility."""
        if not self._utilities or k <= 0:
            return []
        sorted_items = sorted(self._utilities.items(), key=lambda kv: kv[1])
        return [kv[0] for kv in sorted_items[:k]]

    def get_highest(self, k: int) -> List[int]:
        """Return IDs of the *k* particles with highest utility."""
        if not self._utilities or k <= 0:
            return []
        sorted_items = sorted(self._utilities.items(), key=lambda kv: -kv[1])
        return [kv[0] for kv in sorted_items[:k]]

    def remove(self, particle_id: int) -> None:
        """Remove a particle ID from tracking (e.g. on eviction)."""
        self._utilities.pop(particle_id, None)

    def all_utilities(self) -> Dict[int, float]:
        """Return a copy of all tracked utilities."""
        return dict(self._utilities)

