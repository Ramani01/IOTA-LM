"""Context and Compositional Reasoning Evaluation Suite for Phase 5.

Evaluates delayed recall, variable binding, nested structures, and symbolic logic
using strict procedural train/test generation.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple
import numpy as np


class ReasoningEvaluator:
    """Evaluates learned contextual and compositional reasoning."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def generate_delayed_recall_task(
        self, num_samples: int = 20, delay_bytes: int = 30
    ) -> List[Tuple[bytes, bytes]]:
        """Generate delayed key-value recall pairs.

        Format: b"SET key=XYZ; [noise bytes]; GET key=" -> target: b"XYZ\n"
        """
        samples = []
        chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        noise_words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]

        for _ in range(num_samples):
            key = "".join(self.rng.choices(chars, k=3))
            val = "".join(self.rng.choices(chars, k=4))

            # Generate noise
            noise = " "
            while len(noise) < delay_bytes:
                noise += self.rng.choice(noise_words) + " "
            noise = noise[:delay_bytes]

            prompt = f"SET {key}={val};{noise};GET {key}=".encode("utf-8")
            target = f"{val}\n".encode("utf-8")
            samples.append((prompt, target))

        return samples

    def generate_variable_binding_task(self, num_samples: int = 20) -> List[Tuple[bytes, bytes]]:
        """Generate simple arithmetic variable binding tasks.

        Format: b"x = 4; y = 7; x + y = " -> target: b"11\n"
        """
        samples = []
        vars_pool = ["a", "b", "c", "x", "y", "z"]

        for _ in range(num_samples):
            v1, v2 = self.rng.sample(vars_pool, 2)
            n1 = self.rng.randint(1, 9)
            n2 = self.rng.randint(1, 9)
            ans = n1 + n2

            prompt = f"{v1} = {n1}; {v2} = {n2}; {v1} + {v2} = ".encode("utf-8")
            target = f"{ans}\n".encode("utf-8")
            samples.append((prompt, target))

        return samples

    def evaluate_task(self, model, task_samples: List[Tuple[bytes, bytes]]) -> Dict[str, Any]:
        """Evaluate model on task samples using cross-entropy on target bytes.

        Measures:
        - Exact string match accuracy via greedy generation
        - Average bits per byte on target sequence conditioned on prompt
        """
        model.freeze()

        exact_matches = 0
        total_target_bytes = 0
        total_target_loss = 0.0

        for prompt, target in task_samples:
            # 1. Condition model on prompt
            model.reset_context()
            for b in prompt:
                model.observe(b)

            # 2. Score target bytes conditioned on prompt
            for b in target:
                pred = model.predict()
                prob = max(float(pred[b]), 1e-12)
                total_target_loss += -math.log2(prob)
                model.observe(b)
                total_target_bytes += 1

            # 3. Greedy generation test for exact match
            model.reset_context()
            for b in prompt:
                model.observe(b)

            generated = bytearray()
            for _ in range(len(target)):
                pred = model.predict()
                next_b = int(np.argmax(pred))
                generated.append(next_b)
                model.observe(next_b)

            if bytes(generated) == target:
                exact_matches += 1

        model.unfreeze()

        avg_bpb = (total_target_loss / total_target_bytes) if total_target_bytes > 0 else 0.0
        accuracy = (exact_matches / len(task_samples)) if task_samples else 0.0

        return {
            "num_samples": len(task_samples),
            "exact_match_accuracy": accuracy,
            "target_bits_per_byte": avg_bpb,
            "target_perplexity": 2.0 ** avg_bpb if avg_bpb < 30 else float("inf"),
        }

