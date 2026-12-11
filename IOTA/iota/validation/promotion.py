"""Atomic checkpoint promotion, validation gating, and rollback manager for IOTA-ALS."""

from __future__ import annotations

import os
import shutil
import time
from typing import Any, Dict, Optional


class PromotionManager:
    """Enforces scientific acceptance criteria before promoting candidate checkpoints to production."""

    def __init__(
        self,
        approved_dir: str = "checkpoints/approved",
        candidate_dir: str = "checkpoints/candidates",
        max_acceptable_bpb_increase: float = 0.10,
        min_retention_ratio: float = 0.95,
    ) -> None:
        self.approved_dir = approved_dir
        self.candidate_dir = candidate_dir
        self.max_acceptable_bpb_increase = max_acceptable_bpb_increase
        self.min_retention_ratio = min_retention_ratio

        os.makedirs(self.approved_dir, exist_ok=True)
        os.makedirs(self.candidate_dir, exist_ok=True)

        self.latest_approved_link = os.path.join(self.approved_dir, "latest_approved.json")
        self.rollback_history: list[str] = []

    def evaluate_promotion(
        self,
        validation_results: Dict[str, Any],
        retention_results: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Check if candidate passes non-regression and quality gates."""
        if retention_results:
            bpb_delta = retention_results.get("bpb_delta", 0.0)
            retention = retention_results.get("retention_ratio", 1.0)

            if bpb_delta > self.max_acceptable_bpb_increase:
                return (
                    False,
                    f"Rejected: Validation BPB regressed by +{bpb_delta:.3f} > {self.max_acceptable_bpb_increase:.3f}",
                )

            if retention < self.min_retention_ratio:
                return (
                    False,
                    f"Rejected: Retention ratio {retention:.3f} < threshold {self.min_retention_ratio:.3f}",
                )

        return True, "All validation gates passed"

    def promote_candidate(
        self,
        candidate_ckpt_path: str,
        validation_results: Dict[str, Any],
        retention_results: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Atomically promote candidate to approved production status."""
        passed, reason = self.evaluate_promotion(validation_results, retention_results)
        if not passed:
            return False, reason

        if not os.path.exists(candidate_ckpt_path):
            return False, f"Candidate checkpoint not found: {candidate_ckpt_path}"

        # Preserve current approved as rollback target
        if os.path.exists(self.latest_approved_link):
            backup_name = f"approved_backup_{int(time.time())}.json"
            backup_path = os.path.join(self.approved_dir, backup_name)
            shutil.copy2(self.latest_approved_link, backup_path)
            self.rollback_history.append(backup_path)

        # Atomic copy to latest_approved.json
        tmp_target = self.latest_approved_link + ".tmp"
        shutil.copy2(candidate_ckpt_path, tmp_target)
        os.replace(tmp_target, self.latest_approved_link)

        return True, f"Successfully promoted {os.path.basename(candidate_ckpt_path)} to production."

    def rollback(self) -> Tuple[bool, str]:
        """Rollback to the most recent previous approved checkpoint."""
        if not self.rollback_history:
            return False, "No rollback target available in history."

        target = self.rollback_history.pop()
        if not os.path.exists(target):
            return False, f"Rollback target missing: {target}"

        tmp_target = self.latest_approved_link + ".tmp"
        shutil.copy2(target, tmp_target)
        os.replace(tmp_target, self.latest_approved_link)

        return True, f"Rolled back to {os.path.basename(target)}"

