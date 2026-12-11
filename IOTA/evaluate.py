#!/usr/bin/env python3
"""IOTA-LM Evaluation Script.

Usage:
    py -3.13 evaluate.py --checkpoint checkpoints/nano_final.json --data data/tiny_corpus.txt
"""

from __future__ import annotations

import argparse
import os
import sys

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from iota.model import IOTAModel
from evaluation.language_quality import LanguageQuality
from evaluation.memory_benchmark import MemoryBenchmark
from evaluation.energy_benchmark import EnergyBenchmark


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
    parser = argparse.ArgumentParser(description="Evaluate a trained IOTA-LM checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file.")
    parser.add_argument("--data", default="data/tiny_corpus.txt", help="Path to evaluation test data.")
    args = parser.parse_args()

    args.checkpoint = _find_file(args.checkpoint)
    args.data = _find_file(args.data)

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        return 1
    if not os.path.exists(args.data):
        print(f"Error: Data file not found: {args.data}")
        return 1


    with open(args.data, "rb") as f:
        data = f.read()

    print(f"Loading checkpoint: {args.checkpoint}")
    model = IOTAModel()
    # Initialize with default base configuration then load checkpoint
    model.initialize({"max_particles": 65536, "max_context": 8, "budget_per_byte": 32})
    model.load(args.checkpoint)

    print(f"Evaluating on {len(data):,} bytes (strictly frozen)...")

    # 1. Language quality evaluation
    lq = LanguageQuality()
    lq_metrics = lq.evaluate(model, data)

    # 2. Memory benchmark
    mb = MemoryBenchmark()
    mem_metrics = mb.measure(model)

    # 3. Energy / throughput benchmark
    eb = EnergyBenchmark()
    energy_metrics = eb.measure(model, data)

    print("\n=======================================================")
    print("                IOTA-LM EVALUATION REPORT              ")
    print("=======================================================")
    print(f"Checkpoint Path       : {args.checkpoint}")
    print(f"Test Data Size        : {len(data):,} bytes")
    print(f"Bits Per Byte (BPB)   : {lq_metrics['bits_per_byte']:.3f} bits/byte")
    print(f"Perplexity Proxy      : {lq_metrics['perplexity']:.2f}")
    print(f"Total NLL             : {lq_metrics['total_nll_bits']:.1f} bits")
    print("-------------------------------------------------------")
    print(f"Particles in Store    : {mem_metrics.get('particle_count', 0):,}")
    print(f"Store Memory Estimate : {mem_metrics.get('estimated_store_bytes', 0) / 1024:.1f} KiB")
    print(f"Checkpoint File Size  : {mem_metrics.get('serialized_file_bytes', 0) / 1024:.1f} KiB")
    print("-------------------------------------------------------")
    print(f"Inference Throughput  : {energy_metrics['throughput_bytes_per_sec']:.1f} bytes/sec")
    print(f"Latency Per Byte      : {energy_metrics['seconds_per_byte'] * 1000:.3f} ms/byte")
    print("=======================================================\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())

