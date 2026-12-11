"""Discovery engine and source registry manager for IOTA-ALS."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import urllib.parse
try:
    import yaml
except ImportError:
    yaml = None

try:
    import tomllib
except ImportError:
    tomllib = None

from iota.autonomous.trust import TrustManager


@dataclass
class DiscoveredDocument:
    """Represents a discovered candidate document for autonomous learning."""

    doc_id: str
    url: str
    source_id: str
    domain: str
    license: str
    category: str
    discovered_at: float
    status: str = "queued"  # queued, acquired, extracted, filtered, learned, rejected
    priority_score: float = 0.5
    raw_content: Optional[bytes] = None
    clean_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class SourceRegistry:
    """Manages permitted knowledge sources, licensing policies, and rate limits."""

    def __init__(self, sources_path: Optional[str] = None) -> None:
        self.sources: Dict[str, Dict[str, Any]] = {}
        self.trust_manager = TrustManager()
        self.discovered_queue: List[DiscoveredDocument] = []
        self.stats: Dict[str, int] = {
            "sources_registered": 0,
            "documents_discovered": 0,
            "documents_approved": 0,
            "documents_quarantined": 0,
        }

        if sources_path and os.path.exists(sources_path):
            self.load_sources(sources_path)

    def load_sources(self, path: str) -> None:
        """Load sources from a YAML, JSON, or TOML configuration file with zero-dependency fallback."""
        if not os.path.exists(path):
            return

        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        data: Dict[str, Any] = {}
        if yaml is not None:
            data = yaml.safe_load(content) or {}
        elif tomllib is not None and (path.endswith(".toml") or "sources =" in content):
            data = tomllib.loads(content)
        elif path.endswith(".json"):
            data = json.loads(content)
        else:
            # Simple line-by-line YAML parser fallback for zero external dependency environments
            data = {"sources": []}
            curr: Dict[str, Any] = {}
            for line in content.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("- id:") or line.startswith("id:"):
                    if curr:
                        data["sources"].append(curr)
                        curr = {}
                    val = line.split(":", 1)[1].strip().strip('"').strip("'")
                    curr["id"] = val
                elif ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip().lstrip("- ")
                    v = v.strip().strip('"').strip("'")
                    if v.lower() == "true":
                        curr[k] = True
                    elif v.lower() == "false":
                        curr[k] = False
                    else:
                        try:
                            curr[k] = float(v) if "." in v else int(v)
                        except ValueError:
                            curr[k] = v
            if curr:
                data["sources"].append(curr)

        for item in data.get("sources", []):
            self.register_source(item)

    def register_source(self, source_info: Dict[str, Any]) -> bool:
        """Register a source if permissions and licenses are valid."""
        sid = source_info.get("id")
        if not sid:
            return False

        lic = source_info.get("license", "")
        if not self.trust_manager.is_license_permitted(lic):
            # Unknown or restricted rights result in quarantine
            self.stats["documents_quarantined"] += 1
            return False

        self.sources[sid] = source_info
        self.stats["sources_registered"] = len(self.sources)
        return True

    def validate_url_permission(self, url: str) -> Tuple[bool, Optional[str]]:
        """Verify URL belongs to an approved domain with verified permissions."""
        parsed = urllib.parse.urlparse(url)
        domain = parsed.netloc.lower()

        for sid, src in self.sources.items():
            src_domain = src.get("domain", "").lower()
            if domain == src_domain or domain.endswith("." + src_domain):
                if src.get("permitted", False):
                    return True, sid

        return False, None

    def enqueue_document(
        self,
        url: str,
        doc_id: Optional[str] = None,
        category: str = "general",
    ) -> Optional[DiscoveredDocument]:
        """Enqueue document for ingestion if permitted."""
        allowed, sid = self.validate_url_permission(url)
        if not allowed or not sid:
            self.stats["documents_quarantined"] += 1
            return None

        src = self.sources[sid]
        parsed = urllib.parse.urlparse(url)
        doc = DiscoveredDocument(
            doc_id=doc_id or f"doc_{len(self.discovered_queue) + 1:06d}",
            url=url,
            source_id=sid,
            domain=parsed.netloc,
            license=src.get("license", "Unknown"),
            category=category or src.get("category", "general"),
            discovered_at=os.path.getmtime(url) if os.path.exists(url) else 0.0,
        )
        self.discovered_queue.append(doc)
        self.stats["documents_discovered"] += 1
        return doc

    def get_queue(self) -> List[DiscoveredDocument]:
        """Return currently queued (unprocessed) documents sorted by priority."""
        queued = [d for d in self.discovered_queue if d.status == "queued"]
        return sorted(queued, key=lambda d: d.priority_score, reverse=True)

    def enqueue_dynamic_feeds(self, count_per_feed: int = 3) -> int:
        """Enqueue fresh requests for dynamic/random real-time endpoints (e.g. random summaries)."""
        added = 0
        for sid, src in self.sources.items():
            if not src.get("permitted", False):
                continue
            base_url = src.get("base_url", "")
            if not base_url:
                continue
            is_dynamic = src.get("dynamic", False) or "/random" in base_url
            if is_dynamic:
                for i in range(count_per_feed):
                    uid = f"{sid}_{int(time.time() * 1000)}_{i}_{len(self.discovered_queue)}"
                    if self.enqueue_document(base_url, doc_id=uid, category=src.get("category", "general")):
                        added += 1
        return added
