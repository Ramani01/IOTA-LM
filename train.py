#!/usr/bin/env python3
"""IOTA-LM Training Entrypoint."""
import os
import sys

# Ensure working directory is set to IOTA directory
iota_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IOTA")
os.chdir(iota_dir)
sys.path.insert(0, iota_dir)

import train

if __name__ == "__main__":
    sys.exit(train.main())

