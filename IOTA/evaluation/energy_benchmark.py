"""Energy and throughput benchmark: execution timing, operation accounting, and energy proxies."""

from __future__ import annotations

import time
from typing import Any, Dict


class EnergyBenchmark:
    """Evaluates throughput, wall-clock time, and energy proxies."""

    def measure(self, model, data: bytes) -> Dict[str, Any]:
        """Measure inference throughput and proxy metrics over *data*."""
        model.freeze()
        model.reset_context()

        start = time.perf_counter()
        n = len(data)

        for b in data:
            _ = model.predict()
            model.observe(b)

        elapsed = time.perf_counter() - start
        model.unfreeze()

        throughput = (n / elapsed) if elapsed > 0 else 0.0

        return {
            "bytes_evaluated": n,
            "elapsed_seconds": elapsed,
            "throughput_bytes_per_sec": throughput,
            "seconds_per_byte": (elapsed / n) if n > 0 else 0.0,
            "energy_note": "Hardware MSR/RAPL energy counter requires elevated privileges; runtime and operation counts serve as reproducible proxies.",
        }

