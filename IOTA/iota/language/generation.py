"""generation.py — Generate text/bytes from a trained IOTA model with UTF-8 FSM constraints."""

from __future__ import annotations

from typing import Optional, Sequence
import numpy as np

from iota.language.prediction import PredictionEngine


class UTF8FSM:
    """UTF-8 Finite State Machine enforcing RFC 3629 / Unicode Standard constraints.

    States:
      0: Initial state (expecting start of new Unicode character)
      1: Expecting 1 standard continuation byte (0x80..0xBF)
      2: In 3-byte sequence starting with 0xE0 (next byte: 0xA0..0xBF)
      3: In 3-byte sequence starting with 0xE1..0xEC, 0xEE..0xEF (next byte: 0x80..0xBF)
      4: In 3-byte sequence starting with 0xED (surrogate avoidance; next byte: 0x80..0x9F)
      5: In 4-byte sequence starting with 0xF0 (next byte: 0x90..0xBF)
      6: In 4-byte sequence starting with 0xF1..0xF3 (next byte: 0x80..0xBF)
      7: In 4-byte sequence starting with 0xF4 (max Unicode bound; next byte: 0x80..0x8F)
      8: In 4-byte sequence after 1st continuation byte (next byte: 0x80..0xBF)
    """

    _MASKS: dict[tuple[int, bool], np.ndarray] = {}

    @classmethod
    def get_mask(cls, state: int, allow_control: bool = False) -> np.ndarray:
        """Return a boolean mask of length 256 indicating valid next bytes."""
        key = (state, allow_control)
        if key in cls._MASKS:
            return cls._MASKS[key]

        mask = np.zeros(256, dtype=bool)
        if state == 0:
            # 1-byte ASCII (0x00..0x7F)
            for b in range(0x80):
                if allow_control:
                    mask[b] = True
                else:
                    # Allow newline (10), tab (9), carriage return (13), printable ASCII (32..126)
                    if b in (9, 10, 13) or 32 <= b <= 126:
                        mask[b] = True
            # 2-byte sequence leader (0xC2..0xDF; 0xC0 and 0xC1 are overlong invalid)
            for b in range(0xC2, 0xE0):
                mask[b] = True
            # 3-byte and 4-byte sequence leaders (0xE0..0xF4; 0xF5..0xFF are invalid)
            for b in range(0xE0, 0xF5):
                mask[b] = True
        elif state == 1:
            for b in range(0x80, 0xC0):
                mask[b] = True
        elif state == 2:  # 0xE0
            for b in range(0xA0, 0xC0):
                mask[b] = True
        elif state == 3:  # 0xE1..0xEC, 0xEE..0xEF
            for b in range(0x80, 0xC0):
                mask[b] = True
        elif state == 4:  # 0xED
            for b in range(0x80, 0xA0):
                mask[b] = True
        elif state == 5:  # 0xF0
            for b in range(0x90, 0xC0):
                mask[b] = True
        elif state == 6:  # 0xF1..0xF3
            for b in range(0x80, 0xC0):
                mask[b] = True
        elif state == 7:  # 0xF4
            for b in range(0x80, 0x90):
                mask[b] = True
        elif state == 8:  # 2nd continuation for 4-byte
            for b in range(0x80, 0xC0):
                mask[b] = True

        cls._MASKS[key] = mask
        return mask

    @classmethod
    def next_state(cls, state: int, byte: int) -> int:
        """Compute the next FSM state given the current state and incoming byte."""
        if state == 0:
            if byte < 0x80:
                return 0
            elif 0xC2 <= byte <= 0xDF:
                return 1
            elif byte == 0xE0:
                return 2
            elif (0xE1 <= byte <= 0xEC) or (0xEE <= byte <= 0xEF):
                return 3
            elif byte == 0xED:
                return 4
            elif byte == 0xF0:
                return 5
            elif 0xF1 <= byte <= 0xF3:
                return 6
            elif byte == 0xF4:
                return 7
            else:
                return 0
        elif state == 1:
            return 0
        elif state in (2, 3, 4):
            return 1
        elif state in (5, 6, 7):
            return 8
        elif state == 8:
            return 1
        return 0


class TextGenerator:
    """Generate text from a trained IOTA model.

    The generator operates autoregressively at the *byte* level:
    1. Reset the model's rolling context.
    2. Feed the prompt bytes (observe-only — no weight updates).
    3. At each step, obtain P(next_byte|context) and apply UTF-8 FSM masking.
    4. Sample the next byte using nucleus (top-p) or top-k filtering.
    5. Feed the sampled byte back into the model.
    6. Return a valid UTF-8 byte string.
    """

    _STOP_TOKEN: int = 0  # NUL byte treated as end-of-sequence

    def __init__(self, prediction_engine: PredictionEngine | None = None) -> None:
        self._engine: PredictionEngine = (
            prediction_engine if prediction_engine is not None else PredictionEngine()
        )

    # ------------------------------------------------------------------
    # Public generation API
    # ------------------------------------------------------------------

    def generate(
        self,
        model,
        prompt: bytes,
        max_bytes: int = 200,
        temperature: float = 0.7,
        seed: int = 42,
        top_k: int | None = 40,
        top_p: float = 0.85,
        rng: Optional[np.random.Generator] = None,
        allow_control: bool = False,
        stop_sequences: Optional[Sequence[bytes]] = None,
    ) -> bytes:
        """Generate bytes autoregressively from model conditioned on prompt."""
        if rng is None:
            rng = np.random.default_rng(seed)

        # 1. Reset model context
        model.reset()

        # 2. Feed prompt (observe only, no learning)
        for b in prompt:
            model.observe(b)

        # 3–5. Autoregressive generation loop
        generated = bytearray()
        fsm_state = 0
        default_stops = [b"\x00"]
        active_stops = list(stop_sequences) if stop_sequences else default_stops

        for _ in range(max_bytes):
            context: bytes = model.get_context()
            particles: list = model.get_active_particles()
            patterns = getattr(model, "pattern_discovery", None)
            store = getattr(model, "_knowledge_store", getattr(model, "store", None))

            dist: np.ndarray = self._engine.predict(
                particles, patterns, context, knowledge_store=store
            )

            # Apply UTF-8 validity mask
            mask = UTF8FSM.get_mask(fsm_state, allow_control=allow_control)
            masked_dist = dist * mask
            m_sum = masked_dist.sum()
            if m_sum < 1e-12:
                # Fallback to unmasked if FSM mask zeroed out completely
                masked_dist = dist
                m_sum = masked_dist.sum()
            if m_sum > 0:
                masked_dist /= m_sum

            next_byte: int = self._sample(
                masked_dist, temperature=temperature, rng=rng, top_k=top_k, top_p=top_p
            )

            if next_byte == self._STOP_TOKEN:
                break

            generated.append(next_byte)
            model.observe(next_byte)
            fsm_state = UTF8FSM.next_state(fsm_state, next_byte)

            # Check for stop sequences
            stopped = False
            for seq in active_stops:
                if generated.endswith(seq):
                    generated = generated[:-len(seq)]
                    stopped = True
                    break
            if stopped:
                break

        # 6. Return strictly valid UTF-8 output
        raw: bytes = bytes(generated)
        return self._utf8_safe(raw)

    def greedy(
        self,
        model,
        prompt: bytes,
        max_bytes: int = 200,
        allow_control: bool = False,
        stop_sequences: Optional[Sequence[bytes]] = None,
    ) -> bytes:
        """Greedy decoding — argmax at every step with UTF-8 FSM constraint."""
        model.reset()
        for b in prompt:
            model.observe(b)

        generated = bytearray()
        fsm_state = 0
        default_stops = [b"\x00"]
        active_stops = list(stop_sequences) if stop_sequences else default_stops

        for _ in range(max_bytes):
            context: bytes = model.get_context()
            particles: list = model.get_active_particles()
            patterns = getattr(model, "pattern_discovery", None)
            store = getattr(model, "_knowledge_store", getattr(model, "store", None))

            dist: np.ndarray = self._engine.predict(
                particles, patterns, context, knowledge_store=store
            )

            mask = UTF8FSM.get_mask(fsm_state, allow_control=allow_control)
            masked_dist = dist * mask
            if masked_dist.sum() > 0:
                next_byte = int(np.argmax(masked_dist))
            else:
                next_byte = int(np.argmax(dist))

            if next_byte == self._STOP_TOKEN:
                break

            generated.append(next_byte)
            model.observe(next_byte)
            fsm_state = UTF8FSM.next_state(fsm_state, next_byte)

            stopped = False
            for seq in active_stops:
                if generated.endswith(seq):
                    generated = generated[:-len(seq)]
                    stopped = True
                    break
            if stopped:
                break

        return self._utf8_safe(bytes(generated))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sample(
        self,
        probs: np.ndarray,
        temperature: float,
        rng: np.random.Generator,
        top_k: int | None = 40,
        top_p: float | None = 0.85,
    ) -> int:
        """Nucleus (top-p) and top-k temperature-scaled sampling."""
        if temperature <= 0.05:
            return int(np.argmax(probs))

        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]

        # Nucleus (top-p) filtering
        if top_p is not None and 0.0 < top_p < 1.0:
            cum_probs = np.cumsum(sorted_probs)
            cutoff_idx = int(np.searchsorted(cum_probs, top_p))
            cutoff_idx = max(1, min(cutoff_idx + 1, len(sorted_indices)))
            sorted_indices = sorted_indices[:cutoff_idx]
            sorted_probs = sorted_probs[:cutoff_idx]

        # Top-k filtering
        if top_k is not None and 0 < top_k < len(sorted_indices):
            sorted_indices = sorted_indices[:top_k]
            sorted_probs = sorted_probs[:top_k]

        # Temperature scaling
        log_p = np.log(np.maximum(sorted_probs, 1e-30)) / max(temperature, 1e-4)
        log_p -= log_p.max()
        scaled = np.exp(log_p)
        scaled /= scaled.sum()

        return int(rng.choice(sorted_indices, p=scaled))

    @staticmethod
    def _utf8_safe(data: bytes) -> bytes:
        """Strip incomplete UTF-8 sequences from the tail of data."""
        for trim in range(len(data) + 1):
            candidate: bytes = data[: len(data) - trim] if trim else data
            try:
                candidate.decode("utf-8")
                return candidate
            except UnicodeDecodeError:
                continue
        return b""


# Alias for compatibility with model.py
GenerationEngine = TextGenerator
