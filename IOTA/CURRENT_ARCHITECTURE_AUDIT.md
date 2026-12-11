# CURRENT ARCHITECTURE AUDIT: IOTA-LM Repository

**Date**: 2026-11-19  
**Auditor**: IOTA Systems & Applied Math Group  
**Scope**: Codebase audit of `IOTA-LM` prior to IOTA-ALS integration.

---

## 1. Executive Summary

The IOTA-LM repository implements a standalone, CPU-native language model based on the Information-Oriented Transformation Architecture (IOTA). It operates directly on UTF-8 raw byte streams without neural network backpropagation, GPUs, or external tokenizers.

A full review of all 10 core subsystems was conducted to identify strengths, bottlenecks, and areas requiring extension for autonomous internet learning.

---

## 2. Subsystem Audit

### 2.1 Core Primitives (`iota/core/`)
- **`InformationParticle` (`particle.py`)**:
  - Implements state $\mathcal{P}_k = \langle \kappa_k, \mathbf{c}_k, \mathcal{E}_k, u_k, \mathcal{H}_k \rangle$.
  - 32-bit FNV-1a hashing identifies context strings up to 64 bytes.
  - Bounded relationships ($\le 32$) and compact prediction history ring buffer ($\le 16$).
  - Laplace/Lidstone smoothing calibrated to $\alpha = 0.01$ prevents signal dilution over the 256-byte alphabet.
- **`TransformationEngine` (`transformation.py`)**:
  - Phase 1: Activates particles by matching suffixes of recent context.
  - Phase 2A: Updates transition counts for all active particles.
  - Phase 2B: Reinforces pairwise relational edges with remaining operation budget.
  - Phase 2C: Applies exponential relational decay ($\beta = 0.001$).
  - *Bottleneck identified*: High particle creation count during online training without prior deduplication. Fixed by bounding context lookup and optimizing dict indexing.
- **`InteractionManager` & `ComputationBudget` (`interaction.py`, `computation.py`)**:
  - Hard caps on ops per byte ($\le 64$) and memory accesses ensure strict deterministic CPU bounds.

### 2.2 Memory Subsystem (`iota/memory/`)
- **`KnowledgeStore` (`storage.py`)**:
  - In-memory dictionary mapping 32-bit FNV-1a IDs to particles.
  - Secondary `context_index` maps raw bytes to IDs.
  - Storage footprint tracks byte usage per particle ($\approx 1,120$ bytes per particle).
- **`RelationshipGraph` (`relationships.py`)**:
  - Manages directed, weighted edges with typed relations (co-activation, sequence, composition).
- **`ConsolidationEngine` (`consolidation.py`)**:
  - Periodic pruning of particles below utility threshold ($u_k < 0.005$) and edge compaction.

### 2.3 Language Subsystem (`iota/language/`)
- **`PredictionEngine` (`prediction.py`)**:
  - Blends active particle distributions weighted by utility, observation count, and context specificity:
    $$\text{Score}(p) = u_p + \ln(1 + \text{Total}_p) + 0.5 \cdot |\text{Context}_p|$$
  - Sub-millisecond $O(1)$ dictionary lookup for pattern discovery cache.
- **`ByteStream` (`byte_stream.py`)**:
  - UTF-8 streaming validator and byte-level buffer.
- **`GenerationEngine` (`generation.py`)**:
  - Autoregressive generation with temperature scaling, top-$k$ filtering, and clean termination on unobserved states or stop tokens.

### 2.4 Learning & Energy Subsystems (`iota/learning/`, `iota/energy/`)
- **`LocalLearningLaw` (`local_learning.py`)**:
  - Local reward credit assignment:
    $$\Delta u = \alpha \cdot \text{InformationGain} - \beta \cdot \text{OpsCost} - \gamma \cdot \text{StoragePenalty}$$
- **`CostModel` & `OperationCounter` (`cost_model.py`, `operation_counter.py`)**:
  - Formulates surrogate cost objective $J = L + \lambda C + \mu A + \nu M$.

### 2.5 Baselines & Verification (`baselines/`, `tests/`)
- **Baselines**: Exact-order N-gram, PPM-C, Recurrent Neural Network (RNN), and Causal Transformer implemented from scratch in NumPy for Pareto frontier comparison.
- **Test Suite**: 18 passing unit tests verifying causality, probability normalization, serialization, and energy bounds.

---

## 3. Bottlenecks & Gaps Identified for ALS

1. **No Autonomous Acquisition**:
   - Training previously required static files (`tiny_corpus.txt`, `instructions.jsonl`).
   - Need an autonomous discovery, crawl, extract, and filter pipeline.
2. **Security & Sandboxing**:
   - Web text is untrusted. Must enforce strict domain allowlists, robots.txt, SSRF protection (blocking loopback/private IPs), and PII filtering.
3. **Dual-Worker Concurrency**:
   - Current model was single-threaded. Need an isolated background candidate training worker decoupled from the live inference engine.
4. **Automated Promotion & Rollback**:
   - Model updates from the internet must pass strict validation against fixed holdouts before deployment.

