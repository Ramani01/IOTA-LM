"""Trust, license verification, and cryptographic provenance tracking for IOTA-ALS."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional


class TrustManager:
    """Verifies licenses, permissions, and cryptographic data integrity."""

    PERMITTED_LICENSES = {
        "CC0",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "Public Domain",
        "Public Domain (US)",
        "PSF-2.0",
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
    }

    def __init__(self, quarantine_dir: str = "data/quarantine") -> None:
        self.quarantine_dir = quarantine_dir
        self.provenance_records: List[Dict[str, Any]] = []

    def is_license_permitted(self, license_name: str) -> bool:
        """Check if license is within explicit permitted open knowledge sets."""
        if not license_name:
            return False
        clean = license_name.strip()
        for permitted in self.PERMITTED_LICENSES:
            if permitted.lower() in clean.lower():
                return True
        return False

    def compute_sha256(self, content: bytes) -> str:
        """Return cryptographic SHA-256 hex digest of raw content."""
        return hashlib.sha256(content).hexdigest()

    def record_provenance(
        self,
        doc_id: str,
        source_url: str,
        content_hash: str,
        license_str: str,
        category: str,
        size_bytes: int,
    ) -> Dict[str, Any]:
        """Record auditable provenance record for an ingested artifact."""
        entry = {
            "doc_id": doc_id,
            "source_url": source_url,
            "sha256": content_hash,
            "license": license_str,
            "category": category,
            "size_bytes": size_bytes,
            "timestamp": time.time(),
            "verified": self.is_license_permitted(license_str),
        }
        self.provenance_records.append(entry)
        return entry

