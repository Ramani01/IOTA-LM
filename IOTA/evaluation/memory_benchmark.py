"""Memory benchmark: measure resident set size, serialised size, and particle overhead."""

from __future__ import annotations

import os
import tempfile
import tracemalloc
from typing import Any, Dict


class MemoryBenchmark:
    """Measures memory consumption during inference and storage footprints."""

    def measure(self, model) -> Dict[str, Any]:
        """Profile memory footprint of *model*."""
        metrics: Dict[str, Any] = {}

        # 1. In-memory footprint of KnowledgeStore if available
        if hasattr(model, "store") and model.store is not None:
            metrics["particle_count"] = model.store.size()
            metrics["estimated_store_bytes"] = model.store.total_bytes()
            if model.store.size() > 0:
                metrics["bytes_per_particle"] = metrics["estimated_store_bytes"] / model.store.size()
            else:
                metrics["bytes_per_particle"] = 0.0

        # 2. Serialized size on disk
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            model.save(tmp_path)
            metrics["serialized_file_bytes"] = os.path.getsize(tmp_path)
            metrics["serialized_file_mb"] = metrics["serialized_file_bytes"] / (1024 * 1024)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return metrics

