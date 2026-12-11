"""ComputationBudget and OperationCounter: adaptive stopping and operation accounting."""

from __future__ import annotations

import math
from typing import Any


import numpy as np


class ComputationBudget:
    """Tracks operation budget and applies entropy-based early stopping.

    Parameters
    ----------
    max_ops:
        Total operation budget for a single processing step.
    entropy_threshold:
        Normalised entropy threshold below which prediction is considered
        confident enough to stop early.  Range [0, 1].  Default 0.1.
    """

    def __init__(
        self,
        max_ops: int = 32,
        entropy_threshold: float = 0.1,
        budget_per_byte: int | None = None,
        **kwargs: Any,
    ) -> None:
        if budget_per_byte is not None:
            max_ops = budget_per_byte
        if max_ops <= 0:
            raise ValueError(f"max_ops must be positive, got {max_ops}")
        self.max_ops: int = max_ops
        self.used_ops: int = 0
        self.entropy_threshold: float = float(entropy_threshold)


    # ------------------------------------------------------------------
    # Budget queries and consumption
    # ------------------------------------------------------------------

    def remaining(self) -> int:
        """Return the number of operations still available.

        Returns
        -------
        int
            ``max_ops - used_ops``, floored at 0.
        """
        return max(0, self.max_ops - self.used_ops)

    def consume(self, n: int = 1) -> bool:
        """Attempt to consume *n* operations from the budget.

        Parameters
        ----------
        n:
            Number of operations to consume.

        Returns
        -------
        bool
            ``True`` if the operations were within budget; ``False`` if the
            budget was exceeded (operations are still counted).
        """
        self.used_ops += n
        return self.used_ops <= self.max_ops

    def should_stop(self, distribution: np.ndarray) -> bool:
        """Return ``True`` if prediction entropy is below the threshold.

        Normalised entropy is computed as ``H(p) / log2(256)`` so that the
        threshold is scale-independent.

        Parameters
        ----------
        distribution:
            Probability distribution over 256 bytes, shape ``(256,)``.

        Returns
        -------
        bool
            ``True`` if the model is already confident (low entropy).
        """
        # Guard against zero or near-zero entries
        p = np.maximum(distribution, 1e-300)
        entropy = -float(np.sum(p * np.log2(p)))
        max_entropy = math.log2(256)  # = 8.0
        normalised = entropy / max_entropy
        return normalised < self.entropy_threshold

    def reset(self) -> None:
        """Reset *used_ops* to zero for the next processing step."""
        self.used_ops = 0


class OperationCounter:
    """Fine-grained per-type operation counter.

    A lightweight accounting tool that tracks how many operations of each
    named type have been performed.  The full energy-accounting version lives
    in the ``energy`` module; this class provides the basic interface.
    """

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def count(self, op_type: str, n: int = 1) -> None:
        """Record *n* operations of type *op_type*.

        Parameters
        ----------
        op_type:
            Arbitrary operation type label (e.g. ``"predict"``, ``"update"``).
        n:
            Number of operations to add.
        """
        self.counts[op_type] = self.counts.get(op_type, 0) + n

    def get(self, op_type: str) -> int:
        """Return the count for *op_type* (0 if never counted).

        Parameters
        ----------
        op_type:
            Operation type label.

        Returns
        -------
        int
            Accumulated count.
        """
        return self.counts.get(op_type, 0)

    def total(self) -> int:
        """Return the sum of all recorded operations.

        Returns
        -------
        int
            Grand total across all operation types.
        """
        return sum(self.counts.values())

    def reset(self) -> None:
        """Clear all counters."""
        self.counts.clear()

    def __repr__(self) -> str:
        return f"OperationCounter(total={self.total()}, counts={self.counts!r})"
