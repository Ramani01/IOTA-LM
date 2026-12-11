#!/usr/bin/env python3
"""IOTA-LM Training Script.

Usage:
    py -3.13 train.py --config configs/nano.toml --data data/tiny_corpus.txt
"""

from __future__ import annotations

import argparse
import os
import sys
import tomllib

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from iota.model import IOTAModel
from training.dataset import DatasetManager
from training.trainer import Trainer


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
    parser = argparse.ArgumentParser(description="Train IOTA-LM language model.")
    parser.add_argument("--config", default="configs/nano.toml", help="Path to TOML configuration file.")
    parser.add_argument("--data", default="data/tiny_corpus.txt", help="Path to training data text file.")
    parser.add_argument("--checkpoint-dir", default="checkpoints/", help="Directory to store model checkpoints.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--time-limit", type=int, default=None, help="Override training time limit (seconds).")
    args = parser.parse_args()

    args.config = _find_file(args.config)
    args.data = _find_file(args.data)
    if args.resume:
        args.resume = _find_file(args.resume)

    # 1. Load configuration
    if not os.path.exists(args.config):
        print(f"Error: Config file not found at {args.config}")
        return 1


    with open(args.config, "rb") as f:
        raw_cfg = tomllib.load(f)

    # Flatten sections into unified dictionary
    cfg = {}
    for section in ("model", "training", "energy", "model_size"):
        if section in raw_cfg and isinstance(raw_cfg[section], dict):
            cfg.update(raw_cfg[section])

    if args.time_limit is not None:
        cfg["time_limit"] = args.time_limit

    print(f"Loaded config from {args.config}")

    # 2. Initialize Model
    model = IOTAModel()
    model.initialize(cfg)
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        model.load(args.resume)

    # 3. Load Dataset
    if not os.path.exists(args.data):
        print(f"Error: Data file not found at {args.data}")
        return 1

    dataset = DatasetManager(seed=cfg.get("seed", 42))
    dataset.load_file(args.data, label=os.path.basename(args.data))

    train_docs, val_docs, test_docs = dataset.split(
        train_frac=cfg.get("train_frac", 0.8),
        val_frac=cfg.get("val_frac", 0.1),
    )
    print(f"Dataset loaded: {len(train_docs)} train docs, {len(val_docs)} val docs")

    # 4. Train
    trainer = Trainer(
        time_limit=cfg.get("time_limit", 600),
        checkpoint_interval=cfg.get("checkpoint_interval", 5000),
        log_interval=cfg.get("log_interval", 1000),
    )

    results = trainer.train(
        model=model,
        train_docs=train_docs,
        val_docs=val_docs,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_prefix="nano",
    )

    print("\n--- Training Completed Successfully ---")
    print(f"Total Bytes Processed : {results['total_bytes_trained']:,}")
    print(f"Total Wall Time       : {results['total_time_seconds']:.2f} s")
    print(f"Throughput            : {results['throughput_bytes_per_sec']:.1f} bytes/s")
    print(f"Average Train Loss    : {results['avg_train_bpb']:.3f} bits/byte")
    if "validation" in results and results["validation"]:
        val = results["validation"]
        print(f"Validation Loss       : {val.get('avg_bpb', 0.0):.3f} bits/byte")
        print(f"Perplexity Proxy      : {val.get('perplexity_proxy', 0.0):.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

