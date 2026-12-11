"""Minimal CPU-first Byte-level Recurrent Baseline in pure NumPy."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional
import numpy as np


class RecurrentBaseline:
    """Byte-level Recurrent Neural Network baseline (pure NumPy on CPU).

    Parameters
    ----------
    hidden_dim:
        Hidden state dimension.
    """

    def __init__(self, hidden_dim: int = 64, lr: float = 0.05) -> None:
        self.hidden_dim = hidden_dim
        self.lr = lr
        self._initialized = False
        self._frozen = False
        self.reset_context()

    def initialize(self, config: Dict[str, Any]) -> None:
        """Initialize weights deterministically."""
        rng = np.random.default_rng(config.get("seed", 42))
        self.hidden_dim = int(config.get("hidden_dim", self.hidden_dim))
        self.lr = float(config.get("learning_rate", self.lr))

        # Weights: input to hidden, hidden to hidden, hidden to output
        self.W_xh = rng.normal(0.0, 0.1, (256, self.hidden_dim))
        self.W_hh = rng.normal(0.0, 0.1, (self.hidden_dim, self.hidden_dim))
        self.b_h = np.zeros(self.hidden_dim)

        self.W_hy = rng.normal(0.0, 0.1, (self.hidden_dim, 256))
        self.b_y = np.zeros(256)

        self.h = np.zeros(self.hidden_dim)
        self._last_byte = 0
        self._frozen = False
        self._initialized = True

    def reset_context(self) -> None:
        """Reset hidden state."""
        self.h = np.zeros(self.hidden_dim)
        self._last_byte = 0

    def freeze(self) -> None:
        """Disable parameter updates."""
        self._frozen = True

    def unfreeze(self) -> None:
        """Enable parameter updates."""
        self._frozen = False

    def predict(self, context: Optional[bytes] = None) -> np.ndarray:
        """Compute softmax distribution over 256 bytes from current hidden state."""
        if not self._initialized:
            self.initialize({})

        logits = np.dot(self.h, self.W_hy) + self.b_y
        logits -= logits.max()
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum()
        probs = np.maximum(probs, 1e-12)
        return probs / probs.sum()

    def observe(self, byte: int) -> None:
        """Transition hidden state with observed byte."""
        if not (0 <= byte <= 255):
            raise ValueError(f"Byte out of range: {byte}")

        x = np.zeros(256)
        x[byte] = 1.0

        # Recurrent transition: h = tanh(x W_xh + h W_hh + b_h)
        self.h = np.tanh(np.dot(x, self.W_xh) + np.dot(self.h, self.W_hh) + self.b_h)
        self._last_byte = byte

    def update(self, target: int, trace: Optional[Dict[str, Any]] = None) -> None:
        """Online single-step gradient update (REINFORCE / cross-entropy gradient)."""
        if self._frozen or not self._initialized:
            return

        probs = self.predict()
        # Gradient of cross-entropy w.r.t. logits: p - y
        d_logits = probs.copy()
        d_logits[target] -= 1.0

        # Update output layer
        dW_hy = np.outer(self.h, d_logits)
        db_y = d_logits

        self.W_hy -= self.lr * np.clip(dW_hy, -1.0, 1.0)
        self.b_y -= self.lr * np.clip(db_y, -1.0, 1.0)

    def train_on_byte(self, byte: int) -> float:
        """Predict before observing, compute loss, update, and transition."""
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
        """Autoregressively generate bytes."""
        rng = np.random.default_rng(seed)
        self.reset_context()
        for b in prompt:
            self.observe(b)

        generated = bytearray(prompt)
        for _ in range(budget):
            probs = self.predict()
            if temperature != 1.0:
                log_p = np.log(probs + 1e-30) / max(temperature, 1e-4)
                log_p -= log_p.max()
                probs = np.exp(log_p)
                probs /= probs.sum()

            next_b = int(rng.choice(256, p=probs))
            generated.append(next_b)
            self.observe(next_b)

        return bytes(generated)

    def save(self, path: str) -> None:
        """Save weights to JSON."""
        data = {
            "hidden_dim": self.hidden_dim,
            "W_xh": self.W_xh.tolist(),
            "W_hh": self.W_hh.tolist(),
            "b_h": self.b_h.tolist(),
            "W_hy": self.W_hy.tolist(),
            "b_y": self.b_y.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path: str) -> None:
        """Load weights from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.hidden_dim = data["hidden_dim"]
        self.W_xh = np.array(data["W_xh"])
        self.W_hh = np.array(data["W_hh"])
        self.b_h = np.array(data["b_h"])
        self.W_hy = np.array(data["W_hy"])
        self.b_y = np.array(data["b_y"])
        self.reset_context()
        self._initialized = True

