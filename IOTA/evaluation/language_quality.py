"""Language quality evaluation: bits-per-byte, cross-entropy, and model comparison."""

from __future__ import annotations

import math
from typing import Any, Dict, List
import numpy as np


class LanguageQuality:
    """Evaluates language models in frozen inference mode."""

    def evaluate(self, model, data: bytes) -> Dict[str, Any]:
        """Compute bits-per-byte, total NLL, and perplexity over *data* (frozen)."""
        model.freeze()
        model.reset_context()

        total_loss = 0.0
        n_bytes = len(data)

        for b in data:
            pred = model.predict()
            prob = max(float(pred[b]), 1e-12)
            total_loss += -math.log2(prob)
            model.observe(b)

        model.unfreeze()
        bpb = (total_loss / n_bytes) if n_bytes > 0 else 0.0

        return {
            "total_bytes": n_bytes,
            "total_nll_bits": total_loss,
            "bits_per_byte": bpb,
            "perplexity": 2.0 ** bpb if bpb < 30 else float("inf"),
        }

    def compare_models(self, models: Dict[str, Any], data: bytes) -> Dict[str, Any]:
        """Evaluate and compare multiple models on the exact same byte stream."""
        results: Dict[str, Any] = {}
        for name, model in models.items():
            results[name] = self.evaluate(model, data)
        return results

    def format_comparison_table(self, comparison: Dict[str, Any]) -> str:
        """Format comparison results as a clean Markdown table."""
        lines = [
            "| Model | Total Bytes | Bits/Byte (BPB) | Perplexity |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for name, metrics in comparison.items():
            bpb = metrics["bits_per_byte"]
            ppl = metrics["perplexity"]
            n = metrics["total_bytes"]
            lines.append(f"| **{name}** | {n:,} | {bpb:.3f} | {ppl:.2f} |")
        return "\n".join(lines)

