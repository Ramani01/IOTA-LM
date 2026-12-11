"""Byte-level N-gram Language Model Baseline with Laplace smoothing."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional
import numpy as np


class NgramBaseline:
    """Byte-level N-gram baseline model with Laplace smoothing.

    Parameters
    ----------
    order:
        Context order (n - 1). For example, order=3 means 4-gram (3 context bytes -> 1 target byte).
    alpha:
        Laplace smoothing parameter.
    """

    def __init__(self, order: int = 4, alpha: float = 1.0) -> None:
        self.order: int = order
        self.alpha: float = float(alpha)
        # Context bytes -> frequency count array of length 256
        self.counts: Dict[bytes, np.ndarray] = {}
        self.totals: Dict[bytes, int] = {}
        self._context_buffer: bytearray = bytearray()
        self._frozen: bool = False
        self._bytes_processed: int = 0
        self._initialized: bool = False

    def initialize(self, config: Dict[str, Any]) -> None:
        """Initialise model from configuration dictionary."""
        self.order = int(config.get("ngram_order", config.get("max_context", self.order)))
        self.alpha = float(config.get("laplace_alpha", config.get("alpha", self.alpha)))
        self.counts = {}
        self.totals = {}
        self._context_buffer = bytearray()
        self._frozen = False
        self._bytes_processed = 0
        self._initialized = True

    def reset_context(self) -> None:
        """Clear context buffer without altering learned counts."""
        self._context_buffer.clear()

    def freeze(self) -> None:
        """Freeze model: disable count updates during evaluation."""
        self._frozen = True

    def unfreeze(self) -> None:
        """Unfreeze model: re-enable learning."""
        self._frozen = False

    def observe(self, byte: int) -> None:
        """Feed one observed byte into context buffer."""
        if not (0 <= byte <= 255):
            raise ValueError(f"Byte out of bounds: {byte}")
        self._context_buffer.append(byte)
        if len(self._context_buffer) > self.order:
            self._context_buffer = self._context_buffer[-self.order:]
        self._bytes_processed += 1

    def predict(self, context: Optional[bytes] = None) -> np.ndarray:
        """Compute next-byte probability distribution over 256 byte values.

        Uses back-off down to lower-order contexts if higher-order has no history.
        """
        ctx = bytes(self._context_buffer) if context is None else context

        # Try longest context down to empty context (unigram)
        for length in range(min(len(ctx), self.order), -1, -1):
            sub_ctx = ctx[-length:] if length > 0 else b""
            if sub_ctx in self.counts:
                c = self.counts[sub_ctx]
                tot = self.totals[sub_ctx]
                dist = (c + self.alpha) / (tot + 256.0 * self.alpha)
                dist = np.maximum(dist, 1e-12)
                return dist / dist.sum()

        # Fallback to uniform distribution
        return np.full(256, 1.0 / 256.0, dtype=np.float64)

    def update(self, target: int, trace: Optional[Dict[str, Any]] = None) -> None:
        """Record count of observed target byte for current context suffixes."""
        if self._frozen:
            return

        ctx = bytes(self._context_buffer)
        for length in range(0, min(len(ctx), self.order) + 1):
            sub_ctx = ctx[-length:] if length > 0 else b""
            if sub_ctx not in self.counts:
                self.counts[sub_ctx] = np.zeros(256, dtype=np.uint32)
                self.totals[sub_ctx] = 0
            self.counts[sub_ctx][target] += 1
            self.totals[sub_ctx] += 1

    def train_on_byte(self, byte: int) -> float:
        """Predict before observing, score loss, then update."""
        pred = self.predict()
        prob = max(float(pred[byte]), 1e-12)
        loss = -math.log2(prob)
        if not self._frozen:
            self.update(byte)
        self.observe(byte)
        return loss

    def generate(
        self,
        prompt: bytes,
        budget: int = 200,
        seed: int = 42,
        temperature: float = 1.0,
    ) -> bytes:
        """Generate bytes conditioned on prompt."""
        rng = np.random.default_rng(seed)
        self.reset_context()
        for b in prompt:
            self.observe(b)

        generated = bytearray(prompt)
        for _ in range(budget):
            probs = self.predict()
            if temperature != 1.0:
                log_probs = np.log(probs + 1e-30) / max(temperature, 1e-4)
                log_probs -= log_probs.max()
                probs = np.exp(log_probs)
                probs /= probs.sum()

            next_b = int(rng.choice(256, p=probs))
            generated.append(next_b)
            self.observe(next_b)

        return bytes(generated)

    def save(self, path: str) -> None:
        """Save N-gram counts to a JSON file."""
        data = {
            "order": self.order,
            "alpha": self.alpha,
            "counts": {ctx.hex(): arr.tolist() for ctx, arr in self.counts.items()},
            "totals": {ctx.hex(): tot for ctx, tot in self.totals.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path: str) -> None:
        """Load N-gram counts from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.order = data["order"]
        self.alpha = data["alpha"]
        self.counts = {bytes.fromhex(k): np.array(v, dtype=np.uint32) for k, v in data["counts"].items()}
        self.totals = {bytes.fromhex(k): v for k, v in data["totals"].items()}

