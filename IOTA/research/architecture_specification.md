# IOTA Architecture Specification

## 1. Architectural Architecture Overview

The Information-Oriented Transformation Architecture (IOTA) is a layerless, event-driven, local learning language model system designed specifically for CPU efficiency.

### System Diagram

```
                 Incoming Stream / Prompt (UTF-8 Bytes)
                                  │
                                  ▼
                        ┌──────────────────┐
                        │    ByteStream    │  (Rolling Context Window)
                        └─────────┬────────┘
                                  │
                                  ▼
                     ┌────────────────────────┐
                     │  TransformationEngine  │
                     └────────────┬───────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         ▼                        ▼                        ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  KnowledgeStore  │    │PatternDiscovery  │    │ComputationBudget │
│ (Hash Particles) │    │(Variable-length) │    │ (Adaptive Stop)  │
└────────┬─────────┘    └─────────┬────────┘    └─────────┬────────┘
         │                        │                       │
         └────────────────────────┼───────────────────────┘
                                  │
                                  ▼
                       ┌──────────────────────┐
                       │   PredictionEngine   │  (Blends Particles & Patterns)
                       └──────────┬───────────┘
                                  │
                                  ▼
                    P(x_{t+1} | Context) ∈ Δ²⁵⁶
                                  │
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
       (Generation Decoding)              (Predict-before-observe)
         [TextGenerator]                   LocalLearningLaw: δU_i
```

---

## 2. Component Specifications

### 2.1 InformationParticle (`iota.core.particle`)
- Holds context representation as raw bytes.
- Maintains 256-element integer transition counts with Laplace smoothing.
- Keeps bounded directed relationship edges (up to 16) with co-activated particles.
- Tracks scalar predictive utility via exponential moving average.

### 2.2 KnowledgeStore (`iota.memory.storage`)
- Hash table keyed by 32-bit FNV-1a hash of context byte strings.
- Provides $O(1)$ expected lookup, creation, and eviction.
- Enforces strict capacity limit $M_{\max}$ (default 4,096 for Nano, 16,384 for Micro).

### 2.3 ConsolidationEngine (`iota.memory.consolidation`)
- Executes periodic pruning passes every $K$ training steps (default 2,000 bytes).
- Prunes particles with utility below threshold $\theta_{\min} = 0.01$.
- Merges particles displaying cosine count similarity $> 0.95$.

### 2.4 PredictionEngine (`iota.language.prediction`)
- Evaluates active particles with softmax weighting over utility.
- Merges variable-length pattern distributions from `PatternDiscovery`.
- Guarantees strict probability normalization $\sum_{b=0}^{255} P(b) = 1.0$ and positive support $P(b) \ge 10^{-10}$.

### 2.5 LocalLearningLaw (`iota.learning.local_learning`)
- Calculates local credit assignment without backpropagation:
  $$\Delta U_i = \alpha \cdot B_i - \beta \cdot C_i - \gamma \cdot S_i$$
- Predictive benefit $B_i$: bits of cross-entropy improvement over uniform baseline.
- Computational penalty $C_i$: normalized operations executed.
- Storage penalty $S_i$: memory footprint.

---

## 3. Algorithmic Pseudocode

### Autoregressive Next-Byte Prediction & Learning
```python
def train_step(byte_t):
    # 1. Predict next symbol distribution conditioned on current context
    context = byte_stream.get_context()
    active_particles = transformation_engine.activate(context)
    P_next = prediction_engine.predict(active_particles, context)
    
    # 2. Score cross-entropy loss on observed byte
    loss = -log2(max(P_next[byte_t], 1e-12))
    
    # 3. Observe byte into context stream and update particle state
    byte_stream.feed(byte_t)
    transformation_engine.transform(active_particles, byte_t, budget)
    
    # 4. Local learning: update particle utilities
    learning_law.update(active_particles, target=byte_t, prediction=P_next)
    
    # 5. Periodic consolidation
    if step % consolidation_interval == 0:
        consolidation_engine.consolidate(knowledge_store)
        
    return loss
```

