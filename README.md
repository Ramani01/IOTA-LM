# IOTA-LM & IOTA-ALS

**Information-Oriented Transformation Architecture Language Model (`IOTA-LM`) & Autonomous Learning System (`IOTA-ALS`)**

> A standalone, CPU-first, backpropagation-free, byte-level language model and autonomous real-time learning engine operating directly on raw UTF-8 streams.

---

## Overview

Modern neural language models rely on fixed subword tokenizers, dense matrix multiplications, GPUs, and global backpropagation over static pre-training datasets. **IOTA-LM** explores a fundamentally different paradigm:

- **Zero Backpropagation & Zero Neural Layers:** Knowledge is stored in discrete, event-driven **Information Particles** rather than opaque floating-point weight matrices.
- **Zero Fixed Tokenizers:** Operates directly on raw **UTF-8 byte streams** (`0–255`), handling arbitrary text, code, punctuation, and multilingual UTF-8 characters natively.
- **CPU-First & Bounded Memory:** Designed to run on ordinary CPUs with minimal memory overhead (`~0.03–0.04 MiB` peak temporary RAM during inference).
- **Continual Real-Time Learning (`IOTA-ALS`):** Continuously discovers, fetches, sanitizes, validates, and learns from live open-knowledge sources on the web without overwriting existing knowledge or requiring manual instruction datasets.

---

## 1. How IOTA-LM Works Internally

### 1.1 Information Particles ($I_i$)
Every context pattern observed by the model is represented by an **Information Particle** (`IOTA/iota/core/particle.py`), formalized as a 5-tuple:
$$I_i = (K_i, S_i, R_i, U_i, H_i)$$

| Component | Symbol | Implementation | Role |
| :--- | :---: | :--- | :--- |
| **Identity Key** | $K_i$ | 32-bit FNV-1a hash of $1\text{–}64$ byte UTF-8 suffix | Fast $O(1)$ lookup in `KnowledgeStore` |
| **State Counts** | $S_i$ | 256-bin `uint32` next-byte frequency vector (`counts_sparse` on disk) | Empirical transition statistics (~86% smaller JSON checkpoints) |
| **Relational Edges** | $R_i$ | Bounded directed list (`MAX_RELATIONSHIPS = 32`) | Tracks co-activated context particles with decay & reinforcement |
| **Utility Score** | $U_i$ | Exponential moving average (`LocalLearningLaw`) | Balances predictive information gain against compute & storage cost |
| **History Ring** | $H_i$ | Bounded deque (`MAX_HISTORY = 16`) | Stores recent `(predicted_prob, actual_byte)` outcomes |

### 1.2 Modified Kneser-Ney R2 Hierarchical Escape (`PredictionEngine`)
At each byte step, `TransformationEngine.activate()` retrieves matching suffix particles from longest to shortest context. `PredictionEngine.predict_r2()` (`IOTA/iota/language/prediction.py`) computes the next-byte distribution over up to **16 hierarchical context levels** using **count-adaptive Modified Kneser-Ney discounting**:

$$P_{\text{R2}}(b \mid c_k) = \frac{\max(C_{c_k}(b) - D(C_{c_k}(b)), 0)}{n_k} + \lambda(c_k)\, P_{\text{R2}}(b \mid c_{k-1})$$

- **Adaptive Discounts:** $D(1) = 0.50$, $D(2) = 0.75$, $D(c \ge 3) = 0.85$.
- **Exact Probability Conservation:** $\lambda(c_k) = \frac{D_1 n_1 + D_2 n_2 + D_{3+} n_{3+}}{n_k}$ (calibrated via Good-Turing count-of-counts $N_1\dots N_4$), guaranteeing $\sum_{b=0}^{255} P_{\text{R2}}(b \mid c_k) = 1.0$ without artificial renormalization.
- **1-Hop Relational Blending & PatternDiscovery Bridge:** Incorporates strong directed neighbor particles (`particle.relationships`) and recurring `PatternDiscovery` sequences into the R2 distribution.
- **Topic-Anchored Conditioning & Word-Boundary Priming:** In `chat.py`, non-instruction real-time models use word-boundary-enforced longest-match topic priming (`context_match_bytes`) so queries stay anchored to the user's topic and avoid mid-word false matches or unconditioned hallucinations.
- **Incremental UTF-8 & SSE Streaming:** `chat_turn_stream()` and `/v1/chat/completions` (`stream: true`) yield decoded UTF-8 codepoints in real time.

### 1.3 Causal Learning & Frozen UTF-8 Inference
1. **Strict Predict-Before-Observe Training (`IOTAModel.train_on_byte`):**
   - `predict()` computes $P(b_{\text{next}})$ from past context only.
   - Cross-entropy loss $-\log_2 P(b_{\text{actual}})$ is measured.
   - `observe(b)` updates the sliding context buffer and registers/accesses suffix particles.
   - `update(b)` applies local EMA utility updates (`LocalLearningLaw`) and count/relationship transformations (`TransformationEngine.transform`), running `ConsolidationEngine.consolidate()` periodically to respect capacity bounds.
2. **Frozen Inference (`model.freeze()`):**
   - Generation locks `KnowledgeStore` against new particle allocations, keeping temporary inference RAM bounded at **~0.03–0.04 MiB**.
3. **UTF-8 Finite State Machine (`UTF8FSM`):**
   - Masks invalid continuation/leading bytes at every step before sampling (`top-k`, `top-p`, temperature scaling), guaranteeing valid UTF-8 output without `errors="ignore"` or ASCII-only fallback.

---

## 2. Comparison: IOTA-LM vs Traditional Architectures

| Feature | Transformer LLM | Standard N-gram / PPM-C | **IOTA-LM (R2)** |
| :--- | :--- | :--- | :--- |
| **Training Method** | Global Backpropagation | Static Frequency Counting | **Local Predict-Before-Observe + Utility Law** |
| **Tokenization** | Fixed BPE / SentencePiece | Raw Bytes | **Raw UTF-8 Bytes (with FSM validation)** |
| **Hardware Target** | GPU / TPU | CPU | **CPU-First** |
| **Continual Updates** | Risk of Catastrophic Forgetting | Static Table | **Validation-Gated Autonomous Updates (`IOTA-ALS`)** |
| **Inference RAM** | Hundreds of MB – GB | KB | **~0.03–0.04 MiB temporary inference RAM** |

---

## 3. Real-Time Autonomous Learning System (`IOTA-ALS`)

`IOTA-ALS` (`IOTA/iota/autonomous/`) enables safe, unattended learning from live internet sources:

```text
SourceRegistry (IOTA/configs/sources.yaml)
   │  • Enforces permitted licenses & domain allowlists
   │  • Prioritizes live dynamic REST endpoints (Wikimedia / Wikipedia summaries)
   ▼
PoliteCrawler (IOTA/iota/autonomous/crawler.py)
   │  • SSRF defense: blocks private, loopback, link-local, & metadata IPs
   │  • Per-domain rate limiting & daily download quota enforcement
   ▼
SafeExtractor (IOTA/iota/autonomous/extractor.py)
   │  • Extracts clean text from HTML, JSON/REST APIs, Markdown, & XML
   │  • Strips scripts, nav boilerplate, HTML tags, & raw URLs
   ▼
PrivacySafetyFilter & DeduplicationEngine
   │  • Redacts PII, rejects low-signal text, & deduplicates via SHA-256
   ▼
CuriosityScorer & AutonomousDatasetBuilder
   │  • Prioritizes high-novelty documents & splits causal train/val byte streams
   ▼
IOTAModel.train_on_byte() ──► AutonomousEvaluator
   │                             • Measures validation BPB & retention vs prior checkpoint
   ▼
PromotionManager (IOTA/iota/validation/promotion.py)
   └── Atomically promotes to checkpoints/approved/latest_approved.json (or rolls back)
```

---

## 4. Benchmark Results (Pure CPU)

Evaluated on held-out validation bytes (`IOTA/tests/benchmark_r1_r2_ppm.py`):

| Model Architecture | Smoothing / Method | Val BPB | Perplexity | Peak Inference RAM |
| :--- | :--- | :---: | :---: | :---: |
| Uniform Baseline | Pure Entropy | 8.000 | 256.00 | 0.0 KiB |
| PPM-C (Order 4) | Escape Smoothing | 4.879 | 29.43 | 8.1 KiB |
| IOTA R1 | Lidstone Blend | 3.912 | 15.05 | 23.8 KiB |
| **IOTA R2 (Current)** | **Modified Kneser-Ney + Sparse + Relationships** | **3.623** | **12.32** | **28.1 KiB** |

- **Automated Test Suite (`pytest IOTA/tests -v`):** **20 / 20** tests passing (probability axioms, sparse & `.json.gz` serialization, bounded inference memory, heap consolidation, vectorized & persistent deduplication, `robots.txt`/link extraction, SSE UTF-8 streaming, and paraphrase generalization).
- **Training Throughput:** **1,801.9 bytes/sec** on CPU ($O(1)$ storage tracking, zero-alloc local learning, and C-level dict index lookups).

---

## 5. Quick Start, CLI & HTTP API

### 5.1 Installation
```bash
pip install -r IOTA/requirements.txt
```

### 5.2 Automated Tests, Benchmarks & Diagnostics
```bash
# Run full pytest regression suite (14 tests)
pytest IOTA/tests -v

# Compare IOTA R1 vs Modified Kneser-Ney R2 vs PPM-C
python IOTA/tests/benchmark_r1_r2_ppm.py

# Run 20-point system & probability diagnostics
python IOTA/tests/diagnose_root_cause.py
```

### 5.3 Real-Time Autonomous Learning (`IOTA-ALS`)
```bash
# Run a single real-time learning cycle from live Wikipedia/open feeds
python cli.py learn --once

# Run continuous real-time learning cycles
python cli.py learn --continuous --cycles 5 --max-docs 5 --interval 2.0

# Inspect approved & candidate checkpoints, or rollback
python cli.py checkpoints list
python cli.py checkpoints rollback
```

### 5.4 Corpus Training & Interactive Chat
```bash
# Train from a local text file
python train.py --config IOTA/configs/nano.toml --data IOTA/data/tiny_corpus.txt

# Run the complete multi-phase training & evaluation pipeline
python run_all_phases.py

# Interactive chat with the real-time learned model
python chat.py --checkpoint checkpoints/approved/latest_approved.json

# Single-shot query
python chat.py --checkpoint checkpoints/approved/latest_approved.json --prompt "what is photosynthesis" --temperature 0.3
```

### 5.5 System Commands & Local HTTP API
```bash
python cli.py doctor          # Verify environment & subsystem health
python cli.py status          # Show active approved model size & rollback depth
python cli.py sources list    # List configured open-knowledge sources
python cli.py serve --host 127.0.0.1 --port 8080   # Start local HTTP API server
```

---

## 6. Configuration Files

- `IOTA/configs/nano.toml`, `micro.toml`, `base.toml`, `prototype.toml`: Model capacity (`max_particles`, `max_context`), compute budget (`budget_per_byte`), learning rate, and consolidation intervals.
- `IOTA/configs/autonomous.yaml`: Download quotas, request timeouts, curiosity weights ($\alpha, \beta, \gamma, \delta$), CPU/RAM limits, and non-regression acceptance thresholds (`max_acceptable_bpb_increase`, `min_retention_ratio`).
- `IOTA/configs/sources.yaml`: Permitted open-knowledge sources, license metadata (`CC-BY-SA-4.0`, `PSF-2.0`, `Public Domain`), rate limits, and dynamic feed flags.

---

## 7. Complete Codebase Reference

| Path | Description |
| :--- | :--- |
| `cli.py`, `IOTA/iota/cli.py` | CLI entrypoint (`init`, `doctor`, `sources`, `discover`, `learn`, `status`, `checkpoints`, `instruct`, `chat`, `serve`) |
| `chat.py`, `IOTA/chat.py` | Interactive & single-shot UTF-8 FSM chat engine with word-boundary topic priming and `tracemalloc` profiling |
| `train.py`, `evaluate.py`, `generate.py`, `benchmark.py` | Root entrypoints for training, BPB evaluation, generation, and baseline benchmarking |
| `run_all_phases.py` | End-to-end multi-phase training, baseline comparison, and evaluation runner |
| `IOTA/iota/model.py` | `IOTAModel` unifying context buffer, `TransformationEngine`, `PredictionEngine`, `LocalLearningLaw`, and `ConsolidationEngine` |
| `IOTA/iota/core/` | `InformationParticle`, `TransformationEngine`, `InteractionManager`, `ComputationBudget` |
| `IOTA/iota/language/` | `PredictionEngine` (R1 & Modified KN R2), `GenerationEngine`, `UTF8FSM`, `ByteStream`, `PatternDiscovery` |
| `IOTA/iota/memory/` | `KnowledgeStore` (FNV-1a indexed), `ConsolidationEngine` (utility-based pruning), `Relationships` |
| `IOTA/iota/learning/` | `LocalLearningLaw` (EMA delta-utility), `CreditAssignment`, `UtilityTracker` |
| `IOTA/iota/autonomous/` | `AutonomousScheduler`, `SourceRegistry`, `PoliteCrawler`, `SafeExtractor`, `PrivacySafetyFilter`, `DeduplicationEngine`, `CuriosityScorer`, `AutonomousDatasetBuilder` |
| `IOTA/iota/validation/` | `AutonomousEvaluator` (BPB & retention ratio), `PromotionManager` (atomic promotion & rollback) |
| `IOTA/iota/energy/` | `CostModel`, `OperationCounter`, `Profiler` |
| `IOTA/iota/api/server.py` | Local HTTP API server for status and inference |
| `IOTA/baselines/` | `NgramBaseline`, `PPMBaseline` (PPM-C), `RecurrentBaseline`, `TransformerBaseline` |
| `IOTA/research/` | Mathematical foundation, architecture specification, prior art, complexity analysis, hypotheses, experiment logs |
| `IOTA/tests/` | Automated pytest suite, R2 generalization tests, benchmarks, and root-cause diagnostics |

---

## 8. Further Development & Roadmap

1. **Multi-Byte Subword Particle Merging (BPE-Free Composition):**
   - Dynamically merge high-utility adjacent byte particles into composite phrase particles to capture longer semantic structures without external tokenizers.
2. **Hierarchical Graph Clustering for Long-Range Discourse:**
   - Leverage directed relational edges ($R_i$) to extend coherence beyond the 32-byte suffix window to multi-sentence and paragraph-level reasoning.
3. **Native C / Rust / Cython Acceleration:**
   - Compile the `predict_r2()` sparse lookup and `TransformationEngine.activate()` hot paths into a native extension to scale CPU throughput from ~1–2 KB/s to **>50 KB/s**.
4. **Expanded Real-Time Knowledge Connectors:**
   - Add RSS/Atom scientific preprint feeds (arXiv abstracts), Wikipedia category/link traversal, and structured documentation crawlers with adaptive `robots.txt` parsing.
5. **Distributed / Federated Particle Merging:**
   - Merge sparse `InformationParticle` count vectors additively across independent IOTA nodes without sharing raw training documents.
6. **Continuous Background Daemon & Live Telemetry Dashboard:**
   - Add a persistent background scheduler service paired with a live web dashboard in `iota/api/server.py` to monitor BPB trends, particle growth, and promotion history in real time.

---

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for full terms.
