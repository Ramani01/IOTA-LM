"""Cost model: J = L + lambda * O + mu * A + nu * M."""

from __future__ import annotations

from typing import Dict, Any


class CostModel:
    """Computes the energy-surrogate cost objective J.

    J = L + lambda_ops * O + mu_access * A + nu_storage * M

    Parameters
    ----------
    lambda_ops:
        Weight penalty per computation operation.
    mu_access:
        Weight penalty per memory read/write access.
    nu_storage:
        Weight penalty per byte of persistent storage.
    """

    def __init__(
        self,
        lambda_ops: float = 0.001,
        mu_access: float = 0.001,
        nu_storage: float = 0.0001,
    ) -> None:
        self.lambda_ops = float(lambda_ops)
        self.mu_access = float(mu_access)
        self.nu_storage = float(nu_storage)
        self._total_loss: float = 0.0
        self._total_ops: int = 0
        self._total_accesses: int = 0
        self._total_storage_bytes: int = 0
        self._steps: int = 0

    def record_step(
        self,
        loss_bits: float,
        ops: int = 1,
        accesses: int = 1,
        storage_bytes: int = 0,
    ) -> None:
        """Record resource consumption for one prediction/learning step."""
        self._total_loss += float(loss_bits)
        self._total_ops += int(ops)
        self._total_accesses += int(accesses)
        self._total_storage_bytes = max(self._total_storage_bytes, int(storage_bytes))
        self._steps += 1

    def compute_cost(self) -> float:
        """Compute the aggregate surrogate objective J."""
        if self._steps == 0:
            return 0.0
        avg_loss = self._total_loss / self._steps
        avg_ops = self._total_ops / self._steps
        avg_acc = self._total_accesses / self._steps
        storage_kb = self._total_storage_bytes / 1024.0
        return (
            avg_loss
            + self.lambda_ops * avg_ops
            + self.mu_access * avg_acc
            + self.nu_storage * storage_kb
        )

    def summary(self) -> Dict[str, Any]:
        """Return summary dictionary of all tracked metrics."""
        return {
            "steps": self._steps,
            "avg_loss_bpb": self._total_loss / max(self._steps, 1),
            "avg_ops_per_step": self._total_ops / max(self._steps, 1),
            "avg_accesses_per_step": self._total_accesses / max(self._steps, 1),
            "peak_storage_bytes": self._total_storage_bytes,
            "cost_objective_j": self.compute_cost(),
        }

    def reset(self) -> None:
        """Reset all accumulators."""
        self._total_loss = 0.0
        self._total_ops = 0
        self._total_accesses = 0
        self._total_storage_bytes = 0
        self._steps = 0

