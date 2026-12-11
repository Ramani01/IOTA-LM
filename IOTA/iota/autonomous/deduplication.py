"""Deduplication engine: exact hash and MinHash near-duplicate detection for IOTA-ALS."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Set, Tuple
import numpy as np


class DeduplicationEngine:
    """Detects and suppresses exact and near-duplicate documents across splits."""

    def __init__(self, num_perm: int = 64, sim_threshold: float = 0.80) -> None:
        self.num_perm = num_perm
        self.sim_threshold = sim_threshold
        self.exact_hashes: Set[str] = set()
        self.minhash_signatures: List[Tuple[str, np.ndarray]] = []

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
        """Compute 64-element MinHash signature for text using FNV-1a permutations."""
        shingles = self._get_shingles(text)
        if not shingles:
            return np.zeros(self.num_perm, dtype=np.uint32)

        sig = np.full(self.num_perm, 0xFFFFFFFF, dtype=np.uint32)
        for s in shingles:
            h0 = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)
            for i in range(self.num_perm):
                # Permutation hash
                hi = (h0 * (i * 10007 + 1) + (i * 2654435761)) & 0xFFFFFFFF
                if hi < sig[i]:
                    sig[i] = hi

        return sig

    def is_near_duplicate(self, text: str, doc_id: str = "") -> Tuple[bool, float, Optional[str]]:
        """Check if document has Jaccard similarity above threshold against known documents."""
        sig = self.compute_minhash(text)

        for other_id, other_sig in self.minhash_signatures:
            match_count = int(np.sum(sig == other_sig))
            sim = match_count / self.num_perm
            if sim >= self.sim_threshold:
                return True, sim, other_id

        return False, 0.0, None

    def register_document(self, text: str, doc_id: str) -> bool:
        """Register document if unique. Returns False if duplicate."""
        if self.is_exact_duplicate(text):
            return False

        is_near, sim, other_id = self.is_near_duplicate(text, doc_id)
        if is_near:
            return False

        h = self.compute_sha256(text)
        self.exact_hashes.add(h)
        self.minhash_signatures.append((doc_id, self.compute_minhash(text)))
        return True
