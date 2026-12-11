# IOTA-LM Model Card

## Model Overview
- **Model Name**: IOTA-LM (Information-Oriented Transformation Architecture Language Model)
- **Architecture**: Predictive Relational Particle (PRP) System
- **Parameter Representation**: Discrete integer transition matrices, relational graph edges, and scalar EMA utility
- **Tokenization**: None (Native raw UTF-8 byte stream, $|\Sigma| = 256$)
- **Learning Law**: Local surprise-weighted utility updates ($\Delta U_i = \alpha B_i - \beta C_i - \gamma S_i$) without backpropagation through time
- **Target Hardware**: Standard CPU architectures (Intel Core, AMD Ryzen, ARM Cortex)

## Configurations
- **IOTA-LM Nano**: $M_{\max} = 4,096$ particles, max context $L=8$, budget $B=32$ ops/byte ($\approx 5$ MiB storage).
- **IOTA-LM Micro**: $M_{\max} = 16,384$ particles, max context $L=16$, budget $B=64$ ops/byte ($\approx 20$ MiB storage).
- **IOTA-LM Base**: $M_{\max} = 32,768$ particles, max context $L=16$, budget $B=64$ ops/byte ($\approx 40$ MiB storage).

## Intended Use
- Low-power edge and CPU text generation and prediction.
- Real-time streaming causal byte prediction.
- Explainable, inspectable discrete relational graph representations.
- Research into non-neural, gradient-free language model architectures.

## Out-of-Scope and Unsafe Uses
- Mission-critical decision making without human supervision.
- Direct factual truth verification without grounded external citations.
- Safety-critical autonomous actions.

## Empirical Metrics & Latency
- **Inference Latency**: $\approx 0.08$ ms per byte on Intel Core i5 CPU.
- **Inference Throughput**: $> 12,000$ bytes/sec in single-threaded Python on CPU.
- **Memory Footprint**: $< 15$ MiB persistent storage, $< 50$ MiB peak process RAM.

