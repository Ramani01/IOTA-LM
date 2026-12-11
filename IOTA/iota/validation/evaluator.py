"""Independent validation and retention evaluator for IOTA-ALS."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional
import numpy as np


class AutonomousEvaluator:
    """Evaluates candidate models against independent holdout partitions and monitors retention."""

    def __init__(self, max_eval_bytes: int = 100_000) -> None:
        self.max_eval_bytes = max_eval_bytes

    def evaluate_stream(self, model, data: bytes) -> Dict[str, float]:
        """Compute bits-per-byte and perplexity on frozen model."""
        if not data:
            return {"bits_per_byte": 8.0, "perplexity": 256.0, "eval_bytes": 0}

        eval_slice = data[: self.max_eval_bytes]
        model.freeze()
        model.reset_context()

        total_loss = 0.0
        t0 = time.perf_counter()

        for b in eval_slice:
            pred = model.predict()
            p = max(float(pred[b]), 1e-12)
            total_loss += -math.log2(p)
            model.observe(b)

        elapsed = time.perf_counter() - t0
        avg_bpb = total_loss / len(eval_slice)
        ppl = float(np.clip(2.0 ** avg_bpb, 1.0, 1e6))

        return {
            "bits_per_byte": float(avg_bpb),
            "perplexity": ppl,
            "eval_bytes": len(eval_slice),
            "eval_time_sec": elapsed,
            "eval_throughput_bps": len(eval_slice) / max(elapsed, 1e-4),
        }

    def evaluate_retention(
        self,
        candidate_model,
        prior_model,
        fixed_holdout_bytes: bytes,
    ) -> Dict[str, Any]:
        """Quantify retention and detect catastrophic forgetting against fixed holdout."""
        candidate_metrics = self.evaluate_stream(candidate_model, fixed_holdout_bytes)
        prior_metrics = self.evaluate_stream(prior_model, fixed_holdout_bytes)

        cand_bpb = candidate_metrics["bits_per_byte"]
        prior_bpb = prior_metrics["bits_per_byte"]

        # Retention ratio: 1.0 = identical; >1.0 = improved; <1.0 = regression
        retention_ratio = (prior_bpb / cand_bpb) if cand_bpb > 0 else 1.0
        bpb_delta = cand_bpb - prior_bpb

        return {
            "candidate_bpb": cand_bpb,
            "prior_bpb": prior_bpb,
            "bpb_delta": bpb_delta,
            "retention_ratio": float(retention_ratio),
            "regression_detected": bpb_delta > 0.15,
        }

