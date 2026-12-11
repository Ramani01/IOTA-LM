#!/usr/bin/env python3
"""IOTA-LM Text Generation Script.

Usage:
    py -3.13 generate.py --checkpoint checkpoints/nano_final.json --prompt "Information" --max-bytes 100
"""

from __future__ import annotations

import argparse
import os
import sys

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from iota.model import IOTAModel


def _find_file(path: str) -> str:
    if not path:
        return path
    if os.path.exists(path):
        return path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(script_dir, path)
    if os.path.exists(cand):
        return cand
    if path.startswith("IOTA/") or path.startswith("IOTA\\"):
        sub = path[5:]
        if os.path.exists(sub):
            return sub
        cand = os.path.join(script_dir, sub)
        if os.path.exists(cand):
            return cand
    cand = os.path.join(script_dir, "IOTA", path)
    if os.path.exists(cand):
        return cand
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate text from a trained IOTA-LM checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file.")
    parser.add_argument("--prompt", default="Information", help="Input prompt string.")
    parser.add_argument("--max-bytes", type=int, default=150, help="Maximum bytes to generate.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--seed", type=int, default=42, help="Random number generator seed.")
    args = parser.parse_args()

    args.checkpoint = _find_file(args.checkpoint)

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        return 1


    model = IOTAModel()
    model.load(args.checkpoint)

    prompt_bytes = args.prompt.encode("utf-8")
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Generating continuation for prompt: {args.prompt!r}")
    print(f"Temperature: {args.temperature}, Max bytes: {args.max_bytes}, Seed: {args.seed}\n")

    # Generate
    generated_bytes = model.generate(
        prompt=prompt_bytes,
        budget=args.max_bytes,
        seed=args.seed,
        temperature=args.temperature,
    )

    # Safe decoding
    text = generated_bytes.decode("utf-8", errors="replace")

    print("--- Output ---")
    print(text)
    print("--------------")

    return 0


if __name__ == "__main__":
    sys.exit(main())

