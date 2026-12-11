"""Instruction Tuning and Assistant Adaptation for Phase 8.

Implements masked conditioning on instructions and supervised local learning
on assistant responses using standard conversational delimiters.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class InstructionTrainer:
    """Manages instruction-response adaptation for IOTA models.

    Delimiters:
      Prompt prefix: b"<|im_start|>user\n"
      Prompt suffix: b"<|im_end|>\n<|im_start|>assistant\n"
      Response suffix: b"<|im_end|>\n"
    """

    USER_START = b"\nUser: "
    ASSISTANT_START = b"\nAssistant: "
    ASSISTANT_END = b"\n"

    def __init__(self, learning_rate: float = 0.1) -> None:
        self.learning_rate = learning_rate

    def format_pair(self, instruction: str, response: str) -> Tuple[bytes, bytes]:
        """Serialize instruction-response pair into prompt bytes and target response bytes."""
        clean_inst = instruction.strip()
        clean_resp = response.strip()
        prompt = self.USER_START + clean_inst.encode("utf-8") + self.ASSISTANT_START
        target = clean_resp.encode("utf-8") + self.ASSISTANT_END
        return prompt, target

    def train_conversation(
        self,
        model,
        instruction_pairs: List[Tuple[str, str]],
        epochs: int = 3,
        checkpoint_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Train model exclusively on assistant response bytes conditioned on user instructions.

        Protocol:
        1. Prompt bytes: Observe only (transient context update, no loss or weight changes).
        2. Response bytes: Full predict-before-observe with local utility and count updates.
        """
        model.unfreeze()
        if hasattr(model, "store") and hasattr(model.store, "max_particles"):
            model.store.max_particles = max(model.store.max_particles, len(model.store.particles) + 25000)
        total_response_bytes = 0
        total_response_loss = 0.0
        start_time = time.perf_counter()

        formatted_pairs = [self.format_pair(inst, resp) for inst, resp in instruction_pairs]

        for epoch in range(epochs):
            for prompt, target in formatted_pairs:
                # 1. Condition on prompt (observe only, no learning)
                model.reset_context()
                for b in prompt:
                    model.observe(b)

                # 2. Learn on response bytes (predict-before-observe)
                for b in target:
                    loss = model.train_on_byte(b)
                    total_response_loss += loss
                    total_response_bytes += 1

        if hasattr(model, "store") and hasattr(model.store, "particles"):
            for p in model.store.particles.values():
                if b"Assistant:" in p.context or b"User:" in p.context:
                    p.utility = max(p.utility, 100.0)
                    p.access_count += 50

        elapsed = time.perf_counter() - start_time
        avg_bpb = (total_response_loss / total_response_bytes) if total_response_bytes > 0 else 0.0

        if checkpoint_path:
            model.save(checkpoint_path)

        return {
            "num_instructions": len(instruction_pairs),
            "epochs": epochs,
            "response_bytes_trained": total_response_bytes,
            "avg_response_bpb": avg_bpb,
            "elapsed_seconds": elapsed,
            "throughput_bytes_per_sec": (total_response_bytes / elapsed) if elapsed > 0 else 0.0,
        }

    def evaluate_instructions(
        self,
        model,
        eval_pairs: List[Tuple[str, str]],
    ) -> Dict[str, Any]:
        """Evaluate model on held-out instructions in frozen mode."""
        model.freeze()
        total_bytes = 0
        total_loss = 0.0
        exact_matches = 0

        for inst, resp in eval_pairs:
            prompt, target = self.format_pair(inst, resp)

            # Condition on prompt
            model.reset_context()
            for b in prompt:
                model.observe(b)

            # Score response bytes
            for b in target:
                pred = model.predict()
                prob = max(float(pred[b]), 1e-12)
                total_loss += -math.log2(prob)
                model.observe(b)
                total_bytes += 1

            # Test generation
            model.reset_context()
            for b in prompt:
                model.observe(b)

            gen = bytearray()
            for _ in range(len(target)):
                pred = model.predict()
                next_b = int(np.argmax(pred))
                gen.append(next_b)
                model.observe(next_b)
                if gen.endswith(self.ASSISTANT_END):
                    break

            if bytes(gen) == target:
                exact_matches += 1

        model.unfreeze()
        avg_bpb = (total_loss / total_bytes) if total_bytes > 0 else 0.0

        return {
            "eval_samples": len(eval_pairs),
            "response_bpb": avg_bpb,
            "exact_match_ratio": (exact_matches / len(eval_pairs)) if eval_pairs else 0.0,
        }


def _find_file(path: str) -> str:
    if not path or os.path.exists(path):
        return path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "..", path),
        os.path.join(script_dir, path),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return path


def main(argv=None, args=None) -> int:
    import argparse
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from iota.model import IOTAModel

    if args is None:
        parser = argparse.ArgumentParser(description="IOTA-LM Instruction Tuning and Assistant Adaptation.")
        parser.add_argument(
            "--checkpoint",
            default="checkpoints/approved/latest_approved.json",
            help="Base checkpoint to adapt.",
        )
        parser.add_argument(
            "--data",
            default="data/instructions.jsonl",
            help="Path to JSONL instructions file.",
        )
        parser.add_argument(
            "--output",
            default=None,
            help="Path to save instruction-tuned checkpoint (defaults to overwriting input or base_instruct.json).",
        )
        parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
        parser.add_argument("--lr", type=float, default=0.1, help="Learning rate.")
        raw_args = list(sys.argv[1:]) if argv is None else list(argv)
        if raw_args and raw_args[0] == "instruct":
            raw_args = raw_args[1:]
        args = parser.parse_args(raw_args)

    if not hasattr(args, "lr"):
        args.lr = 0.1

    ckpt_path = _find_file(args.checkpoint)
    data_path = _find_file(args.data)
    out_path = args.output or ckpt_path

    if not os.path.exists(ckpt_path):
        print(f"Error: Base checkpoint not found at {ckpt_path}")
        return 1
    if not os.path.exists(data_path):
        print(f"Error: Instructions file not found at {data_path}")
        return 1

    print("=========================================================================")
    print("             IOTA-LM INSTRUCTION ADAPTATION & TUNING                     ")
    print("=========================================================================")
    print(f"Input Checkpoint  : {ckpt_path}")
    print(f"Instructions File : {data_path}")
    print(f"Epochs            : {args.epochs}")
    print(f"Output Checkpoint : {out_path}")
    print("=========================================================================\n")

    # 1. Load model
    print("Loading base model...")
    model = IOTAModel()
    model.load(ckpt_path)
    print(f"Loaded model with {len(model.store.particles)} particles.")

    # 2. Load instructions
    pairs = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                pairs.append((item["instruction"], item["response"]))
    print(f"Loaded {len(pairs)} instruction pairs from {data_path}.")

    # 3. Train
    trainer = InstructionTrainer(learning_rate=args.lr)
    print("Training conversational instruction representations...")
    res = trainer.train_conversation(
        model=model,
        instruction_pairs=pairs,
        epochs=args.epochs,
        checkpoint_path=out_path,
    )

    print("\n--- Instruction Tuning Completed ---")
    print(f"Pairs Trained         : {res['num_instructions']}")
    print(f"Epochs                : {res['epochs']}")
    print(f"Response Loss (BPB)   : {res['avg_response_bpb']:.3f} bits/byte")
    print(f"Throughput            : {res['throughput_bytes_per_sec']:.1f} bytes/sec")
    print(f"Saved Checkpoint to   : {out_path}\n")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

