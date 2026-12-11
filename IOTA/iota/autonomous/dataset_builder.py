"""Causal dataset construction and partition management for IOTA-ALS."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class AutonomousDatasetBuilder:
    """Assembles causal training streams from filtered documents with auditable manifests."""

    DOC_BOUNDARY = b"\n\n\x00\n\n"

    def __init__(
        self,
        base_dir: str = "data",
        train_frac: float = 0.80,
        val_frac: float = 0.10,
        test_frac: float = 0.10,
        seed: int = 42,
    ) -> None:
        self.base_dir = base_dir
        self.train_frac = train_frac
        self.val_frac = val_frac
        self.test_frac = test_frac
        self.seed = seed

        self.manifest_path = os.path.join(base_dir, "manifests", "dataset_manifest.jsonl")
        os.makedirs(os.path.join(base_dir, "manifests"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "training"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "validation"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "testing"), exist_ok=True)

    def split_documents(
        self, documents: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split documents deterministically by document group."""
        if not documents:
            return [], [], []

        rng = np.random.default_rng(self.seed)
        shuffled = list(documents)
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_train = max(1, int(n * self.train_frac))
        n_val = max(1, int(n * self.val_frac)) if (n > 2 and self.val_frac > 0) else 0

        train_docs = shuffled[:n_train]
        val_docs = shuffled[n_train : n_train + n_val]
        test_docs = shuffled[n_train + n_val :] if (n_train + n_val < n) else list(val_docs)

        return train_docs, val_docs, test_docs

    def build_stream(self, docs: List[Dict[str, Any]]) -> bytes:
        """Concatenate documents into causal byte stream with explicit end-of-document boundaries."""
        stream = bytearray()
        for doc in docs:
            text = doc.get("text", "")
            if text:
                stream.extend(text.encode("utf-8"))
                stream.extend(self.DOC_BOUNDARY)
        return bytes(stream)

    def save_partition(self, docs: List[Dict[str, Any]], split_name: str) -> str:
        """Write partition stream and manifest records."""
        stream = self.build_stream(docs)
        out_path = os.path.join(self.base_dir, split_name, f"{split_name}_stream.bin")
        with open(out_path, "wb") as f:
            f.write(stream)

        # Append to manifest
        with open(self.manifest_path, "a", encoding="utf-8") as mf:
            for doc in docs:
                record = {
                    "doc_id": doc.get("doc_id"),
                    "source_url": doc.get("url"),
                    "sha256": doc.get("sha256"),
                    "license": doc.get("license"),
                    "category": doc.get("category"),
                    "split": split_name,
                    "size_bytes": len(doc.get("text", "").encode("utf-8")),
                    "timestamp": time.time(),
                }
                mf.write(json.dumps(record) + "\n")

        return out_path

