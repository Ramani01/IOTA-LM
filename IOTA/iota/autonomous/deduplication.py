"""Deduplication engine: exact hash and MinHash near-duplicate detection for IOTA-ALS."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np


class DeduplicationEngine:
    """Detects and suppresses exact and near-duplicate documents across splits."""

    def __init__(self, num_perm: int = 64, sim_threshold: float = 0.80) -> None:
        self.num_perm = num_perm
        self.sim_threshold = sim_threshold
        self.exact_hashes: Set[str] = set()
        self.minhash_signatures: List[Tuple[str, np.ndarray]] = []
        self._perm_a = np.arange(self.num_perm, dtype=np.uint64) * np.uint64(10007) + np.uint64(1)
        self._perm_b = np.arange(self.num_perm, dtype=np.uint64) * np.uint64(2654435761)

    def compute_sha256(self, content: bytes | str) -> str:
        """Compute SHA-256 cryptographic hash of text or bytes."""
        if isinstance(content, str):
            content = content.encode("utf-8")
        return hashlib.sha256(content).hexdigest()

    def is_exact_duplicate(self, text: str) -> bool:
        """Check if identical content was previously ingested."""
        h = self.compute_sha256(text)
        if h in self.exact_hashes:
            return True
        return False

    def _get_shingles(self, text: str, k: int = 2) -> Set[str]:
        """Produce k-word shingles."""
        words = re.findall(r"\w+", text.lower())
        if len(words) < k:
            return set(words)
        return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}

    def compute_minhash(self, text: str) -> np.ndarray:
        """Compute vectorized 64-element MinHash signature for text."""
        shingles = self._get_shingles(text)
        if not shingles:
            return np.zeros(self.num_perm, dtype=np.uint32)

        h0 = np.array(
            [int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) for s in shingles],
            dtype=np.uint64,
        )[:, None]
        hashes = (h0 * self._perm_a[None, :] + self._perm_b[None, :]) & np.uint64(0xFFFFFFFF)
        return hashes.min(axis=0).astype(np.uint32)

    def is_near_duplicate(
        self, text: str, doc_id: str = "", sig: Optional[np.ndarray] = None
    ) -> Tuple[bool, float, Optional[str]]:
        """Check if document has Jaccard similarity above threshold against known documents."""
        if sig is None:
            sig = self.compute_minhash(text)

        for other_id, other_sig in self.minhash_signatures:
            match_count = int(np.sum(sig == other_sig))
            sim = match_count / self.num_perm
            if sim >= self.sim_threshold:
                return True, sim, other_id

        return False, 0.0, None

    def register_document(self, text: str, doc_id: str) -> bool:
        """Register document if unique. Returns False if duplicate."""
        h = self.compute_sha256(text)
        if h in self.exact_hashes:
            return False

        sig = self.compute_minhash(text)
        is_near, _sim, _other_id = self.is_near_duplicate(text, doc_id, sig=sig)
        if is_near:
            return False

        self.exact_hashes.add(h)
        self.minhash_signatures.append((doc_id, sig))
        return True

    def save_state(self, path: str) -> None:
        """Persist deduplication hashes and MinHash signatures to JSON."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "exact_hashes": sorted(self.exact_hashes),
            "minhash_signatures": [
                [doc_id, sig.tolist()] for doc_id, sig in self.minhash_signatures[-1000:]
            ],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))

    def load_state(self, path: str) -> None:
        """Load persisted deduplication state from JSON if present."""
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.exact_hashes = set(payload.get("exact_hashes", []))
            self.minhash_signatures = [
                (doc_id, np.array(sig_list, dtype=np.uint32))
                for doc_id, sig_list in payload.get("minhash_signatures", [])
            ]
        except Exception:
            pass
        return True
