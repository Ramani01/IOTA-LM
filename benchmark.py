#!/usr/bin/env python3
"""IOTA-LM Benchmark Entrypoint."""
import os
import sys

iota_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IOTA")
os.chdir(iota_dir)
sys.path.insert(0, iota_dir)

import benchmark

if __name__ == "__main__":
    sys.exit(benchmark.main())

