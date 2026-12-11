#!/usr/bin/env python3
"""IOTA-LM Benchmark Suite: Rigorous comparison against classical baselines.

Usage:
    py -3.13 benchmark.py --data data/tiny_corpus.txt
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from iota.model import IOTAModel
from baselines.ngram import NgramBaseline
from baselines.ppm import PPMBaseline
from baselines.recurrent import RecurrentBaseline
from baselines.transformer import TransformerBaseline

from training.dataset import DatasetManager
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
    parser = argparse.ArgumentParser(description="Run benchmark comparing IOTA-LM against N-gram and PPM baselines.")
    parser.add_argument("--data", default="data/tiny_corpus.txt", help="Path to corpus text.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    args = parser.parse_args()

    args.data = _find_file(args.data)

    if not os.path.exists(args.data):
        print(f"Error: Data file not found: {args.data}")
        return 1


    # Load and split dataset
    dataset = DatasetManager(seed=args.seed)
    dataset.load_file(args.data)
    train_docs, val_docs, test_docs = dataset.split(train_frac=0.8, val_frac=0.2)

    train_bytes = b"".join(train_docs)
    val_bytes = b"".join(val_docs)
    if not val_bytes:
        val_bytes = train_bytes[:len(train_bytes) // 3]

    print("=========================================================================")
    print("                    IOTA-LM BENCHMARK EVALUATION                         ")
    print("=========================================================================")
    print(f"Dataset             : {args.data}")
    print(f"Training bytes      : {len(train_bytes):,}")
    print(f"Validation bytes    : {len(val_bytes):,}")
    print("=========================================================================\n")

    models = {
        "N-gram (Order 3)": NgramBaseline(order=3),
        "PPM-C (Order 3)": PPMBaseline(max_order=3),
        "Recurrent (RNN)": RecurrentBaseline(hidden_dim=32),
        "Transformer (Causal)": TransformerBaseline(d_model=32, max_context=16),
        "IOTA-LM (Nano)": IOTAModel(),
    }

    # Initialize models
    models["N-gram (Order 3)"].initialize({"ngram_order": 3, "laplace_alpha": 1.0})
    models["PPM-C (Order 3)"].initialize({"ppm_order": 3})
    models["Recurrent (RNN)"].initialize({"hidden_dim": 32, "learning_rate": 0.05})
    models["Transformer (Causal)"].initialize({"d_model": 32, "max_context": 16, "learning_rate": 0.05})
    models["IOTA-LM (Nano)"].initialize({
        "max_particles": 4096,
        "max_context": 8,
        "max_relationships": 16,
        "budget_per_byte": 32,
    })


    results = {}
    lq = LanguageQuality()
    mb = MemoryBenchmark()
    eb = EnergyBenchmark()

    for name, model in models.items():
        print(f"--- Training {name} ---")
        model.unfreeze()
        model.reset_context()

        t0 = time.perf_counter()
        for b in train_bytes:
            model.train_on_byte(b)
        train_time = time.perf_counter() - t0
        train_speed = (len(train_bytes) / train_time) if train_time > 0 else 0.0

        print(f"  Training finished in {train_time:.3f} s ({train_speed:.1f} bytes/s)")

        # Frozen evaluation on validation set
        eval_metrics = lq.evaluate(model, val_bytes)
        energy_metrics = eb.measure(model, val_bytes)
        mem_metrics = mb.measure(model)

        results[name] = {
            "train_time_sec": train_time,
            "train_speed": train_speed,
            "val_bpb": eval_metrics["bits_per_byte"],
            "val_perplexity": eval_metrics["perplexity"],
            "eval_speed": energy_metrics["throughput_bytes_per_sec"],
            "size_kb": mem_metrics.get("serialized_file_bytes", 0) / 1024.0,
        }

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'Model':<22} | {'Val BPB':<9} | {'Perplexity':<10} | {'Train (B/s)':<11} | {'Eval (B/s)':<10} | {'Size (KiB)':<10}")
    print("-" * 80)
    # Add theoretical uniform baseline for comparison
    print(f"{'Uniform Baseline':<22} | {8.000:<9.3f} | {256.00:<10.2f} | {'N/A':<11} | {'N/A':<10} | {'0.0':<10}")

    for name, res in results.items():
        print(
            f"{name:<22} | "
            f"{res['val_bpb']:<9.3f} | "
            f"{res['val_perplexity']:<10.2f} | "
            f"{res['train_speed']:<11.1f} | "
            f"{res['eval_speed']:<10.1f} | "
            f"{res['size_kb']:<10.1f}"
        )
    print("=" * 80 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())

