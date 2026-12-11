# IOTA-LM: Information-Oriented Transformation Architecture Language Model

IOTA-LM is a standalone, CPU-first language model architecture operating on raw UTF-8 bytes without pre-trained tokenizers, artificial neurons, or global backpropagation.

## Architecture Highlights
- **Information Particle (IP)**: Discrete 5-tuple $I_i = (K_i, S_i, R_i, U_i, H_i)$ representing localized pattern contexts.
- **Relational Memory Graph**: Directed, bounded co-activation edges between particles.
- **Local Learning Law**: Delta-utility updates balancing predictive benefit against operation and memory costs.
- **Adaptive Computation**: Dynamic budgeting and early-exit entropy stopping.
- **Strictly Causal**: Predict-before-observe protocol at every step.

## Directory Structure
```
IOTA/
├── iota/
│   ├── core/         # Particle, transformation, interaction, computation
│   ├── memory/       # Storage, relationships, consolidation
│   ├── language/     # ByteStream, pattern discovery, prediction, generation
│   ├── learning/     # Local learning, credit assignment, utility
│   └── energy/       # Cost model, operation counter, profiler
├── baselines/        # N-gram, PPM-C, Recurrent (RNN), and Causal Transformer baselines
├── training/         # Streaming dataset manager and trainer
├── evaluation/       # Bits-per-byte, memory, throughput, scaling benchmarks
├── configs/          # TOML configurations (nano, micro, prototype)
├── data/             # Training corpora
├── checkpoints/      # Model checkpoints (JSON with SHA-256 integrity)
├── research/         # Prior art, mathematical foundation, architecture spec, complexity analysis, hypotheses, experiment log

└── tests/            # Pytest test suite
```

## Quick Start Commands

### 1. Run Unit Tests
```bash
py -3.13 -m pytest tests/ -v
```

### 2. Train Model
```bash
py -3.13 train.py --config configs/nano.toml --data data/tiny_corpus.txt
```

### 3. Evaluate Checkpoint
```bash
py -3.13 evaluate.py --checkpoint checkpoints/nano_final.json --data data/tiny_corpus.txt
```

### 4. Generate Text
```bash
py -3.13 generate.py --checkpoint checkpoints/nano_final.json --prompt "Information" --max-bytes 100
```

### 5. Run Baseline Benchmarks
```bash
py -3.13 benchmark.py --data data/tiny_corpus.txt
```

