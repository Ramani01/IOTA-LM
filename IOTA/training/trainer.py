"""Trainer: streaming training loop, restartable checkpoints, and validation."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional
import numpy as np


class Trainer:
    """Manages streaming training of IOTA models with resource bounds and validation.

    Parameters
    ----------
    time_limit:
        Maximum allowed training duration in seconds (watchdog limit).
    checkpoint_interval:
        Interval in bytes between automated checkpoint saves.
    log_interval:
        Interval in bytes between console progress logs.
    """

    def __init__(
        self,
        time_limit: int = 600,
        checkpoint_interval: int = 5000,
        log_interval: int = 1000,
    ) -> None:
        self.time_limit = int(time_limit)
        self.checkpoint_interval = int(checkpoint_interval)
        self.log_interval = int(log_interval)

    def train(
        self,
        model,
        train_docs: List[bytes],
        val_docs: Optional[List[bytes]] = None,
        checkpoint_dir: str = "checkpoints/",
        checkpoint_prefix: str = "iota_checkpoint",
    ) -> Dict[str, Any]:
        """Execute streaming training over train_docs.

        Predicts each byte before observing, scores cross-entropy, updates model,
        and periodically validates and saves checkpoints.
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        start_time = time.perf_counter()

        total_bytes = 0
        total_loss = 0.0
        losses: List[float] = []
        checkpoints_saved: List[str] = []

        print(f"Starting training: {len(train_docs)} documents, time limit = {self.time_limit}s")

        model.unfreeze()
        model.reset_context()

        for doc_idx, doc in enumerate(train_docs):
            for byte in doc:
                # Check watchdog time limit
                elapsed = time.perf_counter() - start_time
                if elapsed >= self.time_limit:
                    print(f"Time limit reached ({self.time_limit}s). Terminating safely.")
                    break

                # Predict-before-observe protocol
                loss = model.train_on_byte(byte)
                total_loss += loss
                total_bytes += 1
                losses.append(loss)

                # Periodic logging
                if total_bytes % self.log_interval == 0:
                    recent = losses[-self.log_interval:]
                    avg_recent_bpb = float(np.mean(recent))
                    throughput = total_bytes / elapsed
                    print(
                        f"Step {total_bytes:,} | "
                        f"Loss: {avg_recent_bpb:.3f} bits/byte | "
                        f"Throughput: {throughput:.1f} bytes/s | "
                        f"Elapsed: {elapsed:.1f}s"
                    )

                # Periodic checkpointing
                if total_bytes % self.checkpoint_interval == 0:
                    ckpt_path = os.path.join(checkpoint_dir, f"{checkpoint_prefix}_step_{total_bytes}.json")
                    model.save(ckpt_path)
                    checkpoints_saved.append(ckpt_path)
                    print(f"Saved checkpoint: {ckpt_path}")

            # Re-check time limit after doc
            if time.perf_counter() - start_time >= self.time_limit:
                break

        total_time = time.perf_counter() - start_time
        avg_train_bpb = (total_loss / total_bytes) if total_bytes > 0 else 0.0

        # Run validation if provided
        val_results: Dict[str, Any] = {}
        if val_docs:
            print("Running frozen validation...")
            val_results = self.validate(model, val_docs)
            print(f"Validation loss: {val_results.get('avg_bpb', 0.0):.3f} bits/byte")

        # Save final checkpoint
        final_ckpt = os.path.join(checkpoint_dir, f"{checkpoint_prefix}_final.json")
        model.save(final_ckpt)
        checkpoints_saved.append(final_ckpt)

        return {
            "total_bytes_trained": total_bytes,
            "total_time_seconds": total_time,
            "throughput_bytes_per_sec": (total_bytes / total_time) if total_time > 0 else 0.0,
            "avg_train_bpb": avg_train_bpb,
            "validation": val_results,
            "checkpoints": checkpoints_saved,
        }

    def validate(self, model, val_docs: List[bytes]) -> Dict[str, Any]:
        """Run strictly frozen evaluation over validation documents.

        No learning, parameter updates, or structural changes take place.
        """
        model.freeze()
        model.reset_context()

        val_loss = 0.0
        val_bytes = 0
        doc_bpbs: List[float] = []

        for doc in val_docs:
            doc_loss = 0.0
            model.reset_context()
            for byte in doc:
                pred = model.predict()
                prob = max(float(pred[byte]), 1e-12)
                loss = -np.log2(prob)
                doc_loss += loss
                model.observe(byte)

            val_loss += doc_loss
            val_bytes += len(doc)
            if len(doc) > 0:
                doc_bpbs.append(doc_loss / len(doc))

        model.unfreeze()
        avg_bpb = (val_loss / val_bytes) if val_bytes > 0 else 0.0

        return {
            "val_bytes": val_bytes,
            "avg_bpb": avg_bpb,
            "min_doc_bpb": float(min(doc_bpbs)) if doc_bpbs else 0.0,
            "max_doc_bpb": float(max(doc_bpbs)) if doc_bpbs else 0.0,
            "perplexity_proxy": float(2.0 ** avg_bpb) if avg_bpb < 30 else float("inf"),
        }

