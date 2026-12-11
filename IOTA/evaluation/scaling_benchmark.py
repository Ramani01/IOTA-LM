"""Scaling benchmark: evaluate model performance across dataset sizes and compute bounds."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List


class ScalingBenchmark:
    """Executes controlled scaling experiments across data volume and model budgets."""

    def run(
        self,
        model_factory: Callable[[], Any],
        data_sizes: List[int],
        corpus: bytes,
        val_data: bytes,
    ) -> List[Dict[str, Any]]:
        """Run training at each slice in data_sizes and evaluate on held-out val_data."""
        results: List[Dict[str, Any]] = []

        for size in data_sizes:
            slice_data = corpus[:size]
            model = model_factory()

            start_t = time.perf_counter()
            for b in slice_data:
                model.train_on_byte(b)
            train_t = time.perf_counter() - start_t

            # Frozen evaluation on validation set
            model.freeze()
            model.reset_context()

            val_loss = 0.0
            for b in val_data:
                pred = model.predict()
                prob = max(float(pred[b]), 1e-12)
                val_loss += -float(__import__("math").log2(prob))
                model.observe(b)

            val_bpb = (val_loss / len(val_data)) if len(val_data) > 0 else 0.0

            results.append({
                "training_bytes": len(slice_data),
                "train_time_sec": train_t,
                "val_bpb": val_bpb,
                "throughput_bytes_per_sec": (len(slice_data) / train_t) if train_t > 0 else 0.0,
            })

        return results

