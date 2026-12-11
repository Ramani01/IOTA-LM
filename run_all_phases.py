#!/usr/bin/env python3
"""IOTA-LM Master Phase Runner Entrypoint."""
import os
import sys

iota_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IOTA")
os.chdir(iota_dir)
sys.path.insert(0, iota_dir)

import run_all_phases

if __name__ == "__main__":
    sys.exit(run_all_phases.run_all_phases())

