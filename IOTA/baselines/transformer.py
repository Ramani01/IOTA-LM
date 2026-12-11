"""Minimal CPU-first Byte-level Causal Transformer Baseline in pure NumPy."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional
import numpy as np


class TransformerBaseline:
    """Byte-level Causal Transformer baseline (pure NumPy on CPU).

    Parameters
    ----------
    d_model:
        Embedding and hidden dimension.
    max_context:
        Maximum context window length.
    """

    def __init__(self, d_model: int = 32, max_context: int = 16, lr: float = 0.05) -> None:
        self.d_model = d_model
        self.max_context = max_context
        self.lr = lr
        self._context_buffer = bytearray()
        self._initialized = False
        self._frozen = False

    def initialize(self, config: Dict[str, Any]) -> None:
        """Initialize weights deterministically."""
        rng = np.random.default_rng(config.get("seed", 42))
        self.d_model = int(config.get("d_model", self.d_model))
        self.max_context = int(config.get("max_context", self.max_context))
        self.lr = float(config.get("learning_rate", self.lr))

        # Token & position embeddings
        self.W_emb = rng.normal(0.0, 0.1, (256, self.d_model))
        self.W_pos = rng.normal(0.0, 0.1, (self.max_context, self.d_model))

        # Attention projections
        self.W_q = rng.normal(0.0, 0.1, (self.d_model, self.d_model))
        self.W_k = rng.normal(0.0, 0.1, (self.d_model, self.d_model))
        self.W_v = rng.normal(0.0, 0.1, (self.d_model, self.d_model))

        # Output projection to logits
        self.W_out = rng.normal(0.0, 0.1, (self.d_model, 256))
        self.b_out = np.zeros(256)

        self._context_buffer = bytearray()
        self._frozen = False
        self._initialized = True

    def reset_context(self) -> None:
        """Clear context buffer."""
        self._context_buffer.clear()

    def freeze(self) -> None:
        """Disable parameter updates."""
        self._frozen = True

    def unfreeze(self) -> None:
        """Enable parameter updates."""
        self._frozen = False

    def observe(self, byte: int) -> None:
        """Append observed byte to context window."""
        self._context_buffer.append(byte)
        if len(self._context_buffer) > self.max_context:
            self._context_buffer = self._context_buffer[-self.max_context:]

    def predict(self, context: Optional[bytes] = None) -> np.ndarray:
        """Compute next-byte distribution from causal self-attention."""
        if not self._initialized:
            self.initialize({})

        ctx = bytes(self._context_buffer) if context is None else context
        if len(ctx) == 0:
            return np.full(256, 1.0 / 256.0)

        # Truncate context to max_context
        seq = ctx[-self.max_context:]
        T = len(seq)

        # 1. Embeddings
        x = self.W_emb[list(seq)] + self.W_pos[:T]  # (T, d_model)

        # 2. Q, K, V
        Q = np.dot(x, self.W_q)  # (T, d_model)
        K = np.dot(x, self.W_k)
        V = np.dot(x, self.W_v)

        # 3. Scaled dot-product causal attention
        scores = np.dot(Q, K.T) / math.sqrt(self.d_model)  # (T, T)
        causal_mask = np.triu(np.full((T, T), -1e9), k=1)
        scores += causal_mask

        # Softmax over keys
        scores -= scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn /= attn.sum(axis=-1, keepdims=True)

        # Attention output at last position
        out = np.dot(attn[-1:], V)[0]  # (d_model,)

        # Logits projection
        logits = np.dot(out, self.W_out) + self.b_out
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        probs = np.maximum(probs, 1e-12)
        return probs / probs.sum()

    def update(self, target: int, trace: Optional[Dict[str, Any]] = None) -> None:
        """Single-step output projection gradient update."""
        if self._frozen or not self._initialized or len(self._context_buffer) == 0:
            return

        probs = self.predict()
        d_logits = probs.copy()
        d_logits[target] -= 1.0

        ctx = bytes(self._context_buffer)[-self.max_context:]
        T = len(ctx)
        x = self.W_emb[list(ctx)] + self.W_pos[:T]
        Q = np.dot(x, self.W_q)
        K = np.dot(x, self.W_k)
        V = np.dot(x, self.W_v)
        scores = np.dot(Q, K.T) / math.sqrt(self.d_model)
        scores += np.triu(np.full((T, T), -1e9), k=1)
        scores -= scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn /= attn.sum(axis=-1, keepdims=True)
        out = np.dot(attn[-1:], V)[0]

        # Gradient update on W_out
        dW_out = np.outer(out, d_logits)
        self.W_out -= self.lr * np.clip(dW_out, -1.0, 1.0)
        self.b_out -= self.lr * np.clip(d_logits, -1.0, 1.0)

    def train_on_byte(self, byte: int) -> float:
        """Predict before observing, compute loss, update, and observe."""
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
            "d_model": self.d_model,
            "max_context": self.max_context,
            "W_emb": self.W_emb.tolist(),
            "W_pos": self.W_pos.tolist(),
            "W_q": self.W_q.tolist(),
            "W_k": self.W_k.tolist(),
            "W_v": self.W_v.tolist(),
            "W_out": self.W_out.tolist(),
            "b_out": self.b_out.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path: str) -> None:
        """Load weights from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.d_model = data["d_model"]
        self.max_context = data["max_context"]
        self.W_emb = np.array(data["W_emb"])
        self.W_pos = np.array(data["W_pos"])
        self.W_q = np.array(data["W_q"])
        self.W_k = np.array(data["W_k"])
        self.W_v = np.array(data["W_v"])
        self.W_out = np.array(data["W_out"])
        self.b_out = np.array(data["b_out"])
        self.reset_context()
        self._initialized = True

