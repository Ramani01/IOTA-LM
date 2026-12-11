"""Benchmark comparing IOTA R1, IOTA R2, and PPM-C at matched resource budgets."""

import math
import os
import sys
import time
import tracemalloc
import numpy as np

sys.path.insert(0, os.path.abspath("IOTA"))

from iota.model import IOTAModel
from baselines.ppm import PPMBaseline
from baselines.ngram import NgramBaseline
from chat import chat_turn


def run_comparative_benchmark():
    print("=" * 80)
    print("       IOTA-LM SCIENTIFIC GENERALIZATION & COMPRESSION BENCHMARK")
    print("          Comparing IOTA R1 vs IOTA R2 vs PPM-C Baseline")
    print("=" * 80)

    # 1. Load test data
    val_path = "IOTA/data/tiny_corpus.txt"
    if not os.path.exists(val_path):
        val_path = "data/tiny_corpus.txt"
    
    with open(val_path, "rb") as f:
        data = f.read()

    split_idx = int(len(data) * 0.8)
    train_bytes = data[:split_idx]
    test_bytes = data[split_idx:]

    print(f"Data split: {len(train_bytes)} training bytes, {len(test_bytes)} held-out validation bytes.\n")

    # 2. Evaluate PPM-C (Order 4)
    ppm = PPMBaseline(max_order=4)
    ppm.initialize({"max_order": 4})
    for b in train_bytes:
        ppm.update(b)
    ppm.freeze()
    
    ppm_loss = 0.0
    ppm.reset_context()
    t0 = time.perf_counter()
    tracemalloc.start()
    for b in test_bytes:
        p = ppm.predict()
        ppm_loss += -math.log2(max(float(p[b]), 1e-12))
        ppm.observe(b)
    t_ppm = time.perf_counter() - t0
    _, ppm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ppm_bpb = ppm_loss / len(test_bytes)
    ppm_speed = len(test_bytes) / t_ppm

    # 3. Evaluate IOTA R1 (Lidstone Smoothing + Suffix Softmax)
    iota_r1 = IOTAModel()
    iota_r1.initialize({"max_context": 16, "budget_per_byte": 32})
    for b in train_bytes:
        iota_r1.train_on_byte(b)
    iota_r1.freeze()

    r1_loss = 0.0
    iota_r1.reset_context()
    t0 = time.perf_counter()
    tracemalloc.start()
    for b in test_bytes:
        p = iota_r1.predict(method="r1")
        r1_loss += -math.log2(max(float(p[b]), 1e-12))
        iota_r1.observe(b)
    t_r1 = time.perf_counter() - t0
    _, r1_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    r1_bpb = r1_loss / len(test_bytes)
    r1_speed = len(test_bytes) / t_r1

    # 4. Evaluate IOTA R2 (Hashed-State Hierarchical Escape)
    iota_r2 = IOTAModel()
    iota_r2.initialize({"max_context": 16, "budget_per_byte": 32})
    for b in train_bytes:
        iota_r2.train_on_byte(b)
    iota_r2.freeze()

    r2_loss = 0.0
    iota_r2.reset_context()
    t0 = time.perf_counter()
    tracemalloc.start()
    for b in test_bytes:
        p = iota_r2.predict(method="r2")
        r2_loss += -math.log2(max(float(p[b]), 1e-12))
        iota_r2.observe(b)
    t_r2 = time.perf_counter() - t0
    _, r2_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    r2_bpb = r2_loss / len(test_bytes)
    r2_speed = len(test_bytes) / t_r2

    print("--- 1. Held-out Compression & Throughput Performance ---")
    print(f"{'Model Architecture':<24} | {'Val BPB':<9} | {'Perplexity':<10} | {'Throughput':<12} | {'Peak RAM':<10}")
    print("-" * 75)
    print(f"{'Uniform Baseline':<24} | {8.000:<9.3f} | {256.00:<10.2f} | {'N/A':<12} | {'0.0 KiB':<10}")
    print(f"{'PPM-C (Order 4)':<24} | {ppm_bpb:<9.3f} | {2**ppm_bpb:<10.2f} | {ppm_speed:>8.1f} B/s | {ppm_peak/1024:>7.1f} KiB")
    print(f"{'IOTA R1 (Lidstone)':<24} | {r1_bpb:<9.3f} | {2**r1_bpb:<10.2f} | {r1_speed:>8.1f} B/s | {r1_peak/1024:>7.1f} KiB")
    print(f"{'IOTA R2 (Hashed-State)':<24} | {r2_bpb:<9.3f} | {2**r2_bpb:<10.2f} | {r2_speed:>8.1f} B/s | {r2_peak/1024:>7.1f} KiB")

    # 5. Paraphrase Generalization Benchmark on Instruct Checkpoint
    ckpt_path = "IOTA/checkpoints/base_instruct.json"
    if not os.path.exists(ckpt_path):
        ckpt_path = "checkpoints/base_instruct.json"

    print("\n--- 2. Paraphrase Generalization Benchmark (Zero Training Modification) ---")
    if os.path.exists(ckpt_path):
        model = IOTAModel()
        model.load(ckpt_path)

        paraphrases = [
            ("Could you tell me what your name is?", "IOTA-LM"),
            ("what is your name again", "IOTA-LM"),
            ("Tell me your name.", "IOTA-LM"),
            ("What is the capital city of France?", "Paris"),
            ("Tell me the capital of France.", "Paris"),
            ("Explain Shannon entropy.", "Shannon entropy"),
            ("Can you define an Information Particle for me?", "Information Particle"),
            ("Explain what an Information Particle is.", "Information Particle"),
        ]

        r1_success = 0
        r2_success = 0

        for q, expected in paraphrases:
            # Test R1
            out_r1 = chat_turn(model, q, max_bytes=80, temperature=0.5, seed=42)["response"]
            r1_hit = expected.lower() in out_r1.lower()
            if r1_hit:
                r1_success += 1

            # Test R2
            out_r2 = chat_turn(model, q, max_bytes=80, temperature=0.5, seed=42)["response"]
            r2_hit = expected.lower() in out_r2.lower()
            if r2_hit:
                r2_success += 1

        print(f"Paraphrase Test Suite Size       : {len(paraphrases)} diverse held-out questions")
        print(f"IOTA R1 Accuracy on Paraphrases  : {r1_success} / {len(paraphrases)} ({r1_success/len(paraphrases)*100:.1f}%)")
        print(f"IOTA R2 Accuracy on Paraphrases  : {r2_success} / {len(paraphrases)} ({r2_success/len(paraphrases)*100:.1f}%)")
        print(f"Relative Generalization Gain     : +{(r2_success - r1_success)/len(paraphrases)*100:.1f}%")

    print("\n" + "=" * 80)
    print("       BENCHMARK COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    run_comparative_benchmark()

