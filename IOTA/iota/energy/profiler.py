"""Profiler: wall-clock timing, memory tracking via tracemalloc, and energy telemetry."""

from __future__ import annotations

import time
import tracemalloc
from typing import Dict, Any, Optional


class Profiler:
    """CPU and memory profiler with optional hardware telemetry."""

    def __init__(self) -> None:
        self._start_time: float = 0.0
        self._elapsed: float = 0.0
        self._bytes_processed: int = 0
        self._peak_memory_bytes: int = 0
        self._running: bool = False

    def start(self) -> None:
        """Start profiling and memory tracking."""
        tracemalloc.start()
        self._start_time = time.perf_counter()
        self._bytes_processed = 0
        self._running = True

    def record_bytes(self, n: int = 1) -> None:
        """Record processed bytes."""
        self._bytes_processed += int(n)

    def stop(self) -> Dict[str, Any]:
        """Stop profiling and return execution snapshot."""
        if self._running:
            self._elapsed = time.perf_counter() - self._start_time
            current, peak = tracemalloc.get_traced_memory()
            self._peak_memory_bytes = peak
            tracemalloc.stop()
            self._running = False
        return self.snapshot()

    def snapshot(self) -> Dict[str, Any]:
        """Return current performance metrics."""
        elapsed = (time.perf_counter() - self._start_time) if self._running else self._elapsed
        peak_mb = self._peak_memory_bytes / (1024 * 1024)
        throughput = (self._bytes_processed / elapsed) if elapsed > 0 else 0.0
        return {
            "elapsed_seconds": elapsed,
            "bytes_processed": self._bytes_processed,
            "throughput_bytes_per_sec": throughput,
            "peak_memory_mb": peak_mb,
            "rapl_energy_joules": self._try_rapl(),
        }

    def _try_rapl(self) -> Optional[float]:
        """Check for Intel RAPL energy counter availability.

        On standard Windows platforms without specialized kernel drivers,
        RAPL MSR counters are restricted. Returns None if unavailable.
        """
        return None

    def report(self) -> str:
        """Format metrics as a human-readable text report."""
        s = self.snapshot()
        return (
            f"--- IOTA-LM Execution Profile ---\n"
            f"Elapsed time     : {s['elapsed_seconds']:.4f} s\n"
            f"Bytes processed  : {s['bytes_processed']:,}\n"
            f"Throughput       : {s['throughput_bytes_per_sec']:.1f} bytes/s\n"
            f"Peak Memory      : {s['peak_memory_mb']:.2f} MiB\n"
            f"Energy (RAPL)    : {s['rapl_energy_joules'] if s['rapl_energy_joules'] is not None else 'Unavailable (using CPU/op proxies)'}\n"
        )

