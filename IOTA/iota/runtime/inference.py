"""Production inference engine reading immutable approved checkpoints for IOTA-ALS."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterator, Optional
import numpy as np

from iota.model import IOTAModel


class ProductionInferenceEngine:
    """Provides thread-safe inference from approved checkpoints decoupled from background training."""

    def __init__(self, approved_checkpoint_path: str = "checkpoints/approved/latest_approved.json") -> None:
        self.checkpoint_path = approved_checkpoint_path
        self.model: Optional[IOTAModel] = None
        self._last_loaded_mtime: float = 0.0

        if os.path.exists(self.checkpoint_path):
            self.reload_if_updated()

    def reload_if_updated(self) -> bool:
        """Check if approved checkpoint was updated on disk and reload atomically."""
        if not os.path.exists(self.checkpoint_path):
            return False

        mtime = os.path.getmtime(self.checkpoint_path)
        if mtime > self._last_loaded_mtime or self.model is None:
            new_model = IOTAModel()
            new_model.load(self.checkpoint_path)
            new_model.freeze()  # Inference engine is strictly frozen
            self.model = new_model
            self._last_loaded_mtime = mtime
            return True
        return False

    def generate(
        self,
        prompt: str,
        max_bytes: int = 150,
        temperature: float = 0.7,
        seed: int = 42,
        top_k: int = 40,
    ) -> Dict[str, Any]:
        """Generate text continuation from prompt."""
        self.reload_if_updated()
        if self.model is None:
            return {"text": "", "error": "No approved model checkpoint loaded."}

        prompt_bytes = prompt.encode("utf-8")
        t0 = time.perf_counter()

        gen_bytes = self.model.generate(
            prompt=prompt_bytes,
            budget=max_bytes,
            seed=seed,
            temperature=temperature,
            top_k=top_k,
        )
        elapsed = time.perf_counter() - t0
        text = gen_bytes.decode("utf-8", errors="replace").strip()

        return {
            "text": text,
            "bytes_generated": len(gen_bytes),
            "elapsed_seconds": elapsed,
            "throughput_bytes_per_sec": len(gen_bytes) / max(elapsed, 1e-4),
        }

    def stream_generate(
        self,
        prompt: str,
        max_bytes: int = 150,
        temperature: float = 0.7,
        seed: int = 42,
        top_k: int = 40,
    ) -> Iterator[str]:
        """Stream generated UTF-8 text chunks."""
        self.reload_if_updated()
        if self.model is None:
            yield "[Error: No model loaded]"
            return

        rng = np.random.default_rng(seed)
        self.model.reset_context()

        for b in prompt.encode("utf-8"):
            self.model.observe(b)

        generated_bytes = bytearray()
        decoder_buffer = bytearray()

        for _ in range(max_bytes):
            probs = self.model.predict()
            if np.max(probs) - np.min(probs) < 1e-5:
                break

            if temperature <= 0.1:
                next_b = int(np.argmax(probs))
            else:
                k = min(max(1, top_k), 256)
                top_indices = np.argpartition(probs, -k)[-k:]
                top_probs = probs[top_indices]
                log_p = np.log(top_probs + 1e-30) / max(temperature, 1e-4)
                log_p -= log_p.max()
                scaled_p = np.exp(log_p)
                scaled_p /= scaled_p.sum()
                next_b = int(rng.choice(top_indices, p=scaled_p))

            generated_bytes.append(next_b)
            decoder_buffer.append(next_b)
            self.model.observe(next_b)

            # Try to decode valid UTF-8
            try:
                chunk = decoder_buffer.decode("utf-8")
                decoder_buffer.clear()
                yield chunk
            except UnicodeDecodeError:
                # Incomplete multibyte UTF-8 sequence, keep in buffer
                if len(decoder_buffer) > 4:
                    chunk = decoder_buffer.decode("utf-8", errors="replace")
                    decoder_buffer.clear()
                    yield chunk

            if next_b in (0, ord("\n")):
                break

