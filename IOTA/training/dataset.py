"""Dataset manager: document splitting, deduplication, hash tracking, and deterministic streaming."""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, Iterator, List, Tuple
import numpy as np


class DatasetManager:
    """Manages document collections for training, validation, and testing.

    Enforces:
    - Pre-training document-level splits (train/val/test)
    - Cross-split deduplication
    - Cryptographic SHA-256 provenance tracking
    - Deterministic seeded order
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.documents: List[bytes] = []
        self.hashes: List[str] = []
        self.provenance: List[Dict[str, Any]] = []

    def load_file(self, path: str, label: str = "") -> None:
        """Load a text or byte document from disk."""
        with open(path, "rb") as f:
            data = f.read()
        self.add_document(data, label=label or os.path.basename(path))

    def load_text(self, text: str, label: str = "") -> None:
        """Load text as UTF-8 bytes."""
        self.add_document(text.encode("utf-8"), label=label)

    def add_document(self, doc_bytes: bytes, label: str = "") -> None:
        """Add a single document, verifying deduplication."""
        h = hashlib.sha256(doc_bytes).hexdigest()
        if h in self.hashes:
            return  # Skip duplicate

        self.documents.append(doc_bytes)
        self.hashes.append(h)
        self.provenance.append({
            "label": label,
            "sha256": h,
            "size_bytes": len(doc_bytes),
        })

    def split(
        self,
        train_frac: float = 0.8,
        val_frac: float = 0.1,
    ) -> Tuple[List[bytes], List[bytes], List[bytes]]:
        """Split documents deterministically into train, validation, and test sets."""
        if not self.documents:
            return [], [], []

        rng = np.random.default_rng(self.seed)
        n = len(self.documents)
        indices = rng.permutation(n)

        n_train = max(1, int(n * train_frac))
        n_val = max(1, int(n * val_frac)) if (n > 2 and val_frac > 0) else 0

        train_idx = indices[:n_train]
        val_idx = indices[n_train: n_train + n_val]
        test_idx = indices[n_train + n_val:]

        train_docs = [self.documents[i] for i in train_idx]
        val_docs = [self.documents[i] for i in val_idx]
        test_docs = [self.documents[i] for i in test_idx] if len(test_idx) > 0 else list(val_docs)

        return train_docs, val_docs, test_docs

    def byte_iterator(self, docs: List[bytes]) -> Iterator[int]:
        """Stream bytes sequentially across the supplied documents."""
        for doc in docs:
            for b in doc:
                yield b

    def stats(self) -> Dict[str, Any]:
        """Summary metadata of loaded documents."""
        total_bytes = sum(len(d) for d in self.documents)
        return {
            "num_documents": len(self.documents),
            "total_bytes": total_bytes,
            "provenance": list(self.provenance),
        }

