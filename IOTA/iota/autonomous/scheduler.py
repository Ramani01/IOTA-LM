"""Autonomous learning scheduler and background execution loop for IOTA-ALS."""

from __future__ import annotations

import os
import shutil
import time
from typing import Any, Dict, List, Optional

from iota.model import IOTAModel
from iota.autonomous.discovery import SourceRegistry, DiscoveredDocument
from iota.autonomous.crawler import PoliteCrawler
from iota.autonomous.extractor import SafeExtractor
from iota.autonomous.filtering import PrivacySafetyFilter
from iota.autonomous.deduplication import DeduplicationEngine
from iota.autonomous.curiosity import CuriosityScorer
from iota.autonomous.dataset_builder import AutonomousDatasetBuilder
from iota.validation.evaluator import AutonomousEvaluator
from iota.validation.promotion import PromotionManager


class AutonomousScheduler:
    """Orchestrates autonomous acquisition, causal training, validation, and promotion cycles."""

    def __init__(
        self,
        config_path: str = "configs/autonomous.yaml",
        sources_path: str = "configs/sources.yaml",
    ) -> None:
        self.config_path = config_path
        self.sources_path = sources_path

        # Subsystems
        self.registry = SourceRegistry(sources_path if os.path.exists(sources_path) else None)
        self.crawler = PoliteCrawler()
        self.extractor = SafeExtractor()
        self.filter = PrivacySafetyFilter()
        self.dedup = DeduplicationEngine()
        self.curiosity = CuriosityScorer()
        self.dataset_builder = AutonomousDatasetBuilder()
        self.evaluator = AutonomousEvaluator()
        self.promoter = PromotionManager()

        # State
        self.is_running = False
        self.is_paused = False
        self.cycle_count = 0
        self.latest_cycle_metrics: Dict[str, Any] = {}
        self.dedup_state_path = os.path.join(self.promoter.approved_dir, "dedup_state.json")
        self.dedup.load_state(self.dedup_state_path)

    def run_single_cycle(
        self,
        base_checkpoint: Optional[str] = None,
        max_docs_per_cycle: int = 5,
        max_cycle_time_sec: float = 600.0,
    ) -> Dict[str, Any]:
        """Execute one complete discovery -> acquire -> extract -> filter -> train -> validate -> promote cycle."""
        t_cycle_start = time.perf_counter()
        self.cycle_count += 1
        cycle_id = f"cycle_{self.cycle_count:04d}"

        metrics: Dict[str, Any] = {
            "cycle_id": cycle_id,
            "status": "started",
            "docs_discovered": 0,
            "docs_acquired": 0,
            "docs_accepted": 0,
            "bytes_trained": 0,
            "promoted": False,
        }

        # 1. Discover and select documents from queue (refill dynamic feeds if low)
        queue = self.registry.get_queue()
        if len(queue) < max_docs_per_cycle:
            self.registry.enqueue_dynamic_feeds(count_per_feed=max(2, max_docs_per_cycle))
            queue = self.registry.get_queue()
        metrics["docs_discovered"] = len(queue)

        # Pre-load model once for curiosity scoring, baseline retention, and training
        candidate_model = IOTAModel()
        init_ckpt = base_checkpoint or self.promoter.latest_approved_link
        has_prior = os.path.exists(init_ckpt)
        if has_prior:
            candidate_model.load(init_ckpt)
            if hasattr(candidate_model, "store") and hasattr(candidate_model.store, "max_particles"):
                candidate_model.store.max_particles = max(
                    candidate_model.store.max_particles,
                    len(candidate_model.store.particles) + 32768,
                    131072,
                )
        else:
            candidate_model.initialize({"max_particles": 131072, "max_context": 32, "budget_per_byte": 64})
        candidate_model.freeze()

        accepted_docs = []
        for doc in queue[:max_docs_per_cycle]:
            if time.perf_counter() - t_cycle_start >= max_cycle_time_sec:
                break

            # 2. Acquire (or load from local cache if testing)
            if doc.url.startswith("file://") or os.path.exists(doc.url):
                with open(doc.url.replace("file://", ""), "rb") as f:
                    raw_bytes = f.read()
                fetch_meta = {"status_code": 200, "content_type": "text/plain"}
            else:
                try:
                    raw_bytes, fetch_meta = self.crawler.fetch_url(doc.url)
                except Exception as e:
                    doc.status = f"fetch_error: {e}"
                    continue

            metrics["docs_acquired"] += 1

            # 3. Extract text (and discover same-domain HTML links)
            ctype = fetch_meta.get("content_type", "text/plain")
            clean_text, ext_meta = self.extractor.extract(
                raw_bytes,
                content_type=ctype,
                url=doc.url,
            )
            if "html" in ctype.lower():
                for link in self.extractor.extract_links(raw_bytes, doc.url, max_links=5):
                    self.registry.enqueue_document(link, category=doc.category)

            # 4. Filter PII & evaluate quality
            passed, filtered_text, filter_meta = self.filter.filter_and_clean(clean_text)
            if not passed:
                doc.status = f"rejected: {filter_meta.get('reason')}"
                continue

            # 5. Deduplicate
            if not self.dedup.register_document(filtered_text, doc.doc_id):
                doc.status = "duplicate_rejected"
                continue

            # Bound text length per document for responsive CPU learning cycles
            if len(filtered_text) > 10000:
                filtered_text = filtered_text[:10000]

            # 6. Score priority with curiosity (true novelty + predictive uncertainty)
            p_scores = self.curiosity.compute_priority(
                filtered_text,
                model=candidate_model,
                category=doc.category,
            )
            doc.priority_score = p_scores["priority_q"]
            doc.clean_text = filtered_text
            doc.status = "accepted"

            accepted_docs.append({
                "doc_id": doc.doc_id,
                "url": doc.url,
                "sha256": self.dedup.compute_sha256(filtered_text),
                "license": doc.license,
                "category": doc.category,
                "text": filtered_text,
                "priority": p_scores["priority_q"],
            })
            metrics["docs_accepted"] += 1

        if not accepted_docs:
            metrics["status"] = "no_new_accepted_data"
            metrics["elapsed_sec"] = time.perf_counter() - t_cycle_start
            self.latest_cycle_metrics = metrics
            return metrics

        # Order by curiosity priority descending before building partitions
        accepted_docs.sort(key=lambda d: d["priority"], reverse=True)

        # 7. Build Causal Training & Validation Partitions
        train_docs, val_docs, test_docs = self.dataset_builder.split_documents(accepted_docs)
        train_stream = self.dataset_builder.build_stream(train_docs)[:25000]
        val_stream = self.dataset_builder.build_stream(val_docs)[:5000]
        if not val_stream and len(train_stream) > 200:
            split_idx = int(len(train_stream) * 0.85)
            val_stream = train_stream[split_idx:]
            train_stream = train_stream[:split_idx]

        # 8. Measure Pre-Update Baseline (candidate_model already loaded)
        prior_bpb: Optional[float] = None
        if has_prior and val_stream:
            prior_bpb = self.evaluator.evaluate_stream(candidate_model, val_stream)["bits_per_byte"]

        candidate_model.unfreeze()
        candidate_model.reset_context()

        # Learn on causal real-time byte stream
        total_train_loss = 0.0
        bytes_trained = 0
        for b in train_stream:
            loss = candidate_model.train_on_byte(b)
            total_train_loss += loss
            bytes_trained += 1

        metrics["bytes_trained"] = bytes_trained
        metrics["avg_train_bpb"] = (total_train_loss / bytes_trained) if bytes_trained > 0 else 0.0

        # 9. Independent Validation & Retention Evaluation
        val_results = self.evaluator.evaluate_stream(candidate_model, val_stream)
        metrics["validation_bpb"] = val_results["bits_per_byte"]

        retention_results = None
        if prior_bpb is not None and val_stream:
            cand_bpb = val_results["bits_per_byte"]
            retention_ratio = (prior_bpb / cand_bpb) if cand_bpb > 0 else 1.0
            bpb_delta = cand_bpb - prior_bpb
            retention_results = {
                "candidate_bpb": cand_bpb,
                "prior_bpb": prior_bpb,
                "bpb_delta": bpb_delta,
                "retention_ratio": float(retention_ratio),
                "regression_detected": bpb_delta > 0.15,
            }
            metrics["prior_validation_bpb"] = prior_bpb
            metrics["retention_ratio"] = retention_results["retention_ratio"]

        # Save candidate snapshot
        candidate_ckpt = os.path.join(
            self.promoter.candidate_dir, f"candidate_{cycle_id}.json"
        )
        candidate_model.save(candidate_ckpt)

        # 10. Promotion Decision
        promoted, reason = self.promoter.promote_candidate(
            candidate_ckpt, val_results, retention_results
        )
        if promoted:
            self.dedup.save_state(self.dedup_state_path)
        metrics["promoted"] = promoted
        metrics["promotion_reason"] = reason
        metrics["status"] = "success" if promoted else "candidate_rejected"
        metrics["elapsed_sec"] = time.perf_counter() - t_cycle_start

        self.latest_cycle_metrics = metrics
        return metrics
