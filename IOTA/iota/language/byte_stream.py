"""byte_stream.py — Streaming byte input with windowed context and UTF-8 awareness."""

from __future__ import annotations

from collections import deque


class ByteStream:
    """Streaming byte input with windowed context and UTF-8 awareness.

    Internally uses :class:`collections.deque` with *maxlen* set to
    *max_context* so the rolling window is maintained in O(1) per byte.

    Parameters
    ----------
    max_context:
        Maximum number of bytes kept in the rolling window (default 8).
    """

    def __init__(self, max_context: int = 8) -> None:
        self.max_context: int = max_context
        self._buffer: deque[int] = deque(maxlen=max_context)

    # ------------------------------------------------------------------
    # Core feeding API
    # ------------------------------------------------------------------

    def feed(self, byte: int) -> None:
        """Add one byte to the rolling window.

        Parameters
        ----------
        byte:
            An integer in ``[0, 255]``.  Values outside this range will
            cause a :exc:`ValueError`.
        """
        if not (0 <= byte <= 255):
            raise ValueError(f"byte must be in [0, 255], got {byte!r}")
        self._buffer.append(byte)

    def feed_text(self, text: str) -> None:
        """UTF-8 encode *text* and feed each byte into the stream.

        Parameters
        ----------
        text:
            Any Python :class:`str`.  The string is encoded as UTF-8 and
            each byte is fed via :meth:`feed`.
        """
        for b in text.encode("utf-8"):
            self.feed(b)

    # ------------------------------------------------------------------
    # Context retrieval
    # ------------------------------------------------------------------

    def get_context(self, length: int | None = None) -> bytes:
        """Return the most recent *length* bytes from the rolling window.

        This is a *causal* window — it never includes future bytes.

        Parameters
        ----------
        length:
            Number of bytes to return.  If *None* or greater than the
            current buffer size, returns all available bytes.

        Returns
        -------
        bytes
            Up to *length* most-recent bytes as a :class:`bytes` object.
        """
        buf = bytes(self._buffer)
        if length is None:
            return buf
        return buf[-length:] if length < len(buf) else buf

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear the rolling window, resetting the stream to its initial state."""
        self._buffer.clear()

    # ------------------------------------------------------------------
    # UTF-8 boundary check
    # ------------------------------------------------------------------

    def is_valid_utf8_boundary(self) -> bool:
        """Check whether the current buffer ends at a UTF-8 character boundary.

        A position is a valid UTF-8 boundary if the bytes accumulated so
        far form a complete, decodable UTF-8 string.

        Returns
        -------
        bool
            ``True`` if the buffer ends at a character boundary (or is
            empty); ``False`` if the last byte(s) are part of an
            incomplete multi-byte sequence.
        """
        try:
            bytes(self._buffer).decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return the number of bytes currently held in the window."""
        return len(self._buffer)

    def __repr__(self) -> str:  # pragma: no cover
        return f"ByteStream(max_context={self.max_context}, buffer={bytes(self._buffer)!r})"
