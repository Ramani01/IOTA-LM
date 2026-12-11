"""PPM-C (Prediction by Partial Matching, Method C) Baseline."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional
import numpy as np


class PPMNode:
    """Trie node holding character counts and children for PPM."""

    def __init__(self) -> None:
        self.counts: Dict[int, int] = {}
        self.total: int = 0
        self.children: Dict[int, PPMNode] = {}

    def to_dict(self) -> Dict[str, Any]:
        """Serialise subtree to dictionary."""
        return {
            "counts": {str(k): v for k, v in self.counts.items()},
            "total": self.total,
            "children": {str(k): v.to_dict() for k, v in self.children.items()},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> PPMNode:
        """Deserialise subtree from dictionary."""
        node = cls()
        node.counts = {int(k): v for k, v in d.get("counts", {}).items()}
        node.total = d.get("total", 0)
        node.children = {int(k): cls.from_dict(v) for k, v in d.get("children", {}).items()}
        return node


class PPMBaseline:
    """PPM-C (Prediction by Partial Matching) baseline byte model.

    Parameters
    ----------
    max_order:
        Maximum context order for PPM trie (e.g. 4 or 5).
    """

    def __init__(self, max_order: int = 4) -> None:
        self.max_order: int = max_order
        self.root: PPMNode = PPMNode()
        self._context_buffer: bytearray = bytearray()
        self._frozen: bool = False
        self._bytes_processed: int = 0
        self._initialized: bool = False

    def initialize(self, config: Dict[str, Any]) -> None:
        """Initialise PPM from configuration dictionary."""
        self.max_order = int(config.get("ppm_order", config.get("max_context", self.max_order)))
        self.root = PPMNode()
        self._context_buffer = bytearray()
        self._frozen = False
        self._bytes_processed = 0
        self._initialized = True

    def reset_context(self) -> None:
        """Clear the transient context buffer."""
        self._context_buffer.clear()

    def freeze(self) -> None:
        """Freeze model: no learning during evaluation."""
        self._frozen = True

    def unfreeze(self) -> None:
        """Unfreeze model: re-enable learning."""
        self._frozen = False

    def observe(self, byte: int) -> None:
        """Feed observed byte into context buffer."""
        if not (0 <= byte <= 255):
            raise ValueError(f"Byte out of bounds: {byte}")
        self._context_buffer.append(byte)
        if len(self._context_buffer) > self.max_order:
            self._context_buffer = self._context_buffer[-self.max_order:]
        self._bytes_processed += 1

    def _find_node(self, context: bytes) -> Optional[PPMNode]:
        """Walk trie from root to find node matching context."""
        curr = self.root
        for b in context:
            if b not in curr.children:
                return None
            curr = curr.children[b]
        return curr

    def predict(self, context: Optional[bytes] = None) -> np.ndarray:
        """Compute PPM-C predictive distribution over 256 bytes."""
        ctx = bytes(self._context_buffer) if context is None else context

        probs = np.zeros(256, dtype=np.float64)
        weight_remaining = 1.0

        # Back-off from longest context down to order 0
        for length in range(min(len(ctx), self.max_order), -1, -1):
            sub_ctx = ctx[-length:] if length > 0 else b""
            node = self._find_node(sub_ctx)

            if node is not None and node.total > 0:
                r = len(node.counts)  # distinct symbols
                n = node.total
                denom = n + r

                # Probability of seen symbols in this context
                for sym, cnt in node.counts.items():
                    # Only assign if not already assigned at higher order
                    if probs[sym] == 0.0:
                        probs[sym] = weight_remaining * (cnt / denom)

                # Escape probability to lower order
                escape_prob = r / denom
                weight_remaining *= escape_prob

            if weight_remaining < 1e-8:
                break

        # Distribute remaining escape weight uniformly over unpredicted bytes
        unassigned_mask = probs == 0.0
        num_unassigned = int(np.sum(unassigned_mask))
        if num_unassigned > 0 and weight_remaining > 0.0:
            probs[unassigned_mask] = weight_remaining / num_unassigned

        probs = np.maximum(probs, 1e-12)
        return probs / probs.sum()

    def update(self, target: int, trace: Optional[Dict[str, Any]] = None) -> None:
        """Insert target byte after all suffixes of current context."""
        if self._frozen:
            return

        ctx = bytes(self._context_buffer)
        for length in range(0, min(len(ctx), self.max_order) + 1):
            sub_ctx = ctx[-length:] if length > 0 else b""
            # Walk and insert nodes
            curr = self.root
            for b in sub_ctx:
                if b not in curr.children:
                    curr.children[b] = PPMNode()
                curr = curr.children[b]

            curr.counts[target] = curr.counts.get(target, 0) + 1
            curr.total += 1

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
        """Save PPM model to JSON."""
        data = {
            "max_order": self.max_order,
            "root": self.root.to_dict(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path: str) -> None:
        """Load PPM model from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.max_order = data["max_order"]
        self.root = PPMNode.from_dict(data["root"])

