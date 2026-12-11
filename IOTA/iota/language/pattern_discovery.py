"""pattern_discovery.py — Discover recurring byte sequences adaptively."""

from __future__ import annotations


class PatternDiscovery:
    """Discover recurring byte sequences adaptively.

    For every byte observed the engine records the occurrence counts of
    all *suffixes* of the concatenation ``context + bytes([byte])``, up
    to length ``max_len``.  Once a suffix has been seen at least
    ``min_count`` times it is considered a *discovered pattern*.

    Parameters
    ----------
    max_patterns:
        Upper bound on the number of distinct patterns stored.  When
        full, the least-frequent patterns are evicted before new ones
        are inserted.
    min_count:
        Minimum observation count for a pattern to be considered
        discovered.
    max_len:
        Maximum suffix length to track (inclusive).
    """

    def __init__(
        self,
        max_patterns: int = 1024,
        min_count: int = 3,
        max_len: int = 8,
    ) -> None:
        self.max_patterns: int = max_patterns
        self.min_count: int = min_count
        self.max_len: int = max_len
        self._buffer: bytearray = bytearray()
        # pattern (bytes) -> total occurrence count
        self.patterns: dict[bytes, int] = {}
        # pattern -> {next_byte -> count}
        self._next_counts: dict[bytes, dict[int, int]] = {}

    # ------------------------------------------------------------------
    # Core observation
    # ------------------------------------------------------------------

    def observe(self, *args) -> None:
        """Record occurrence of patterns.

        Supports both observe(byte: int) and observe(context: bytes, byte: int).
        """
        if len(args) == 1:
            byte = int(args[0])
            context = bytes(self._buffer)
            self._buffer.append(byte)
            if len(self._buffer) > self.max_len:
                self._buffer = self._buffer[-self.max_len:]
        elif len(args) == 2:
            context = bytes(args[0])
            byte = int(args[1])
        else:
            raise TypeError(f"observe() takes 1 or 2 positional arguments, got {len(args)}")

        combined: bytes = context + bytes([byte])

        n: int = len(combined)
        for length in range(1, min(n, self.max_len) + 1):
            suffix: bytes = combined[-length:]
            # The *pattern* is everything but the last byte; the last
            # byte is the «next byte» for prediction purposes.
            pattern: bytes = suffix[:-1]  # may be empty
            next_b: int = suffix[-1]

            # Update pattern occurrence count
            self.patterns[pattern] = self.patterns.get(pattern, 0) + 1

            # Update next-byte histogram
            if pattern not in self._next_counts:
                self._next_counts[pattern] = {}
            self._next_counts[pattern][next_b] = (
                self._next_counts[pattern].get(next_b, 0) + 1
            )

        # Evict if over capacity
        if len(self.patterns) > self.max_patterns:
            self._evict()

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def discover_patterns(self) -> list[bytes]:
        """Return patterns seen at least ``min_count`` times.

        Returns
        -------
        list[bytes]
            Patterns sorted by descending observation count.
        """
        return sorted(
            (p for p, c in self.patterns.items() if c >= self.min_count),
            key=lambda p: self.patterns[p],
            reverse=True,
        )

    def get_pattern_prob(self, pattern: bytes, next_byte: int) -> float | None:
        """Return empirical ``P(next_byte | pattern)`` if pattern seen enough.

        Parameters
        ----------
        pattern:
            The conditioning context (may be empty bytes for unigram).
        next_byte:
            The byte whose probability is requested.

        Returns
        -------
        float | None
            Empirical probability, or ``None`` if the pattern has not
            been seen at least ``min_count`` times.
        """
        count: int = self.patterns.get(pattern, 0)
        if count < self.min_count:
            return None
        next_hist: dict[int, int] = self._next_counts.get(pattern, {})
        total: int = sum(next_hist.values())
        if total == 0:
            return None
        return next_hist.get(next_byte, 0) / total

    def consolidate(self) -> int:
        """Remove patterns with count below ``min_count``.

        Returns
        -------
        int
            Number of patterns removed.
        """
        to_remove: list[bytes] = [
            p for p, c in self.patterns.items() if c < self.min_count
        ]
        for p in to_remove:
            del self.patterns[p]
            self._next_counts.pop(p, None)
        return len(to_remove)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self) -> dict:
        """Serialise state to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Keys ``patterns``, ``next_counts``, ``max_patterns``,
            ``min_count``, ``max_len``.
        """
        return {
            "max_patterns": self.max_patterns,
            "min_count": self.min_count,
            "max_len": self.max_len,
            # bytes keys → hex strings for JSON compatibility
            "patterns": {p.hex(): c for p, c in self.patterns.items()},
            "next_counts": {
                p.hex(): counts
                for p, counts in self._next_counts.items()
            },
        }

    def load(self, d: dict) -> None:
        """Restore state from a dictionary produced by :meth:`save`.

        Parameters
        ----------
        d:
            A dictionary as returned by :meth:`save`.
        """
        self.max_patterns = d["max_patterns"]
        self.min_count = d["min_count"]
        self.max_len = d["max_len"]
        self.patterns = {bytes.fromhex(k): v for k, v in d["patterns"].items()}
        self._next_counts = {
            bytes.fromhex(k): {int(nb): cnt for nb, cnt in v.items()}
            for k, v in d["next_counts"].items()
        }

    to_dict = save
    from_dict = load


    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _evict(self) -> None:
        """Remove the least-frequent patterns until within capacity."""
        # Sort ascending by count and remove the bottom entries
        sorted_patterns: list[bytes] = sorted(
            self.patterns, key=lambda p: self.patterns[p]
        )
        n_remove: int = len(self.patterns) - self.max_patterns
        for p in sorted_patterns[:n_remove]:
            del self.patterns[p]
            self._next_counts.pop(p, None)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"PatternDiscovery(patterns={len(self.patterns)}, "
            f"max_patterns={self.max_patterns}, min_count={self.min_count})"
        )
