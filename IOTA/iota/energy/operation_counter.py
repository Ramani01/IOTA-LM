"""Operation counter: track CPU operations, accesses, and memory allocations."""

from __future__ import annotations

from typing import Dict, Any


class OperationCounter:
    """Thread-safe accumulator for discrete operation counts and hardware proxies."""

    OP_TYPES = (
        "predict_call",
        "observe_call",
        "update_call",
        "arithmetic",
        "comparison",
        "memory_read",
        "memory_write",
        "allocation",
        "hash_lookup",
    )

    def __init__(self) -> None:
        self.counts: Dict[str, int] = {t: 0 for t in self.OP_TYPES}
        self._bytes_processed: int = 0

    def count(self, op_type: str, n: int = 1) -> None:
        """Increment count for *op_type* by *n*."""
        if op_type not in self.counts:
            self.counts[op_type] = 0
        self.counts[op_type] += int(n)

    def byte_processed(self, n: int = 1) -> None:
        """Increment total bytes processed counter."""
        self._bytes_processed += int(n)

    def get(self, op_type: str) -> int:
        """Return the count for *op_type*."""
        return self.counts.get(op_type, 0)

    def total(self) -> int:
        """Return the sum of all counts."""
        return sum(self.counts.values())

    def per_byte_summary(self) -> Dict[str, float]:
        """Return operations per byte processed."""
        denom = max(self._bytes_processed, 1)
        return {k: v / denom for k, v in self.counts.items()}

    def reset(self) -> None:
        """Reset all counters to zero."""
        for k in self.counts:
            self.counts[k] = 0
        self._bytes_processed = 0

    def summary(self) -> Dict[str, Any]:
        """Return current snapshot of counts."""
        return {
            "bytes_processed": self._bytes_processed,
            "total_ops": self.total(),
            "counts": dict(self.counts),
            "per_byte": self.per_byte_summary(),
        }

