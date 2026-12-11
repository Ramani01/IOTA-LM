# IOTA-LM & IOTA-ALS

**Information-Oriented Transformation Architecture Language Model (`IOTA-LM`) & Autonomous Learning System (`IOTA-ALS`)**

IOTA-LM is a standalone, CPU-first, backpropagation-free language model operating directly on raw UTF-8 byte streams without pre-trained tokenizers, neural matrix multiplications, or GPU requirements. Paired with **IOTA-ALS**, it continuously discovers, acquires, filters, validates, and learns from real-time open web knowledge while enforcing strict safety, privacy, and non-regression gates.

---

## 1. Core Architecture & Mathematical Foundation

### 1.1 Information Particles ($I_i$)
Instead of dense weight matrices, IOTA-LM stores knowledge in discrete **Information Particles** (`IOTA/iota/core/particle.py`), each defined as a 5-tuple:
$$I_i = (K_i, S_i, R_i, U_i, H_i)$$
- **$K_i$ (Context Key & Identity):** A variable-length UTF-8 byte suffix ($1$ to $64$ bytes) indexed via 32-bit FNV-1a hashing in `KnowledgeStore`.
- **$S_i$ (State Counts):** A 256-bin next-byte frequency vector (`uint32`) serialized sparsely (`counts_sparse`) for ~86% smaller checkpoints.
- **$R_i$ (Relational Edges):** Directed, bounded co-activation edges (`MAX_RELATIONSHIPS = 32`) linking co-occurring context particles.
- **$U_i$ (Utility Score):** An exponential moving average (EMA) tracking predictive benefit minus computation/storage cost.
- **$H_i$ (Prediction History):** A bounded ring buffer (`MAX_HISTORY = 16`) recording recent `(predicted_probability, actual_byte)` outcomes.

### 1.2 Modified Kneser-Ney R2 Hierarchical Escape (`PredictionEngine`)
At inference and training time (`IOTA/iota/language/prediction.py`), `predict_r2()` builds a hierarchical backoff chain over up to **16 active context levels** using **count-adaptive Modified Kneser-Ney discounting**:
$$P_{\text{R2}}(b \mid c_k) = \frac{\max(C_{c_k}(b) - D(C_{c_k}(b)), 0)}{n_k} + \lambda(c_k)\, P_{\text{R2}}(b \mid c_{k-1})$$
where:
- $D(1) = 0.50$, $D(2) = 0.75$, $D(c \ge 3) = 0.85$
- $\lambda(c_k) = \frac{0.50\, n_1 + 0.75\, n_2 + 0.85\, n_{3+}}{n_k}$ preserves exact probability normalization ($\sum_{b=0}^{255} P_{\text{R2}}(b \mid c_k) = 1.0$).
- **Topic-Anchored Conditioning & Word-Boundary Priming:** For real-time knowledge queries (`chat.py`), longest-match word-boundary priming prevents mid-word false matches and keeps generation anchored to the query topic.

### 1.3 Strict Causal Protocol & Bounded Inference
- **Predict-Before-Observe:** Every training byte is predicted *before* its target is observed and counts/utilities are updated (`IOTAModel.train_on_byte`).
- **Frozen Inference (`model.freeze()`):** Generation never mutates `KnowledgeStore` or instantiates spurious particles, keeping temporary peak inference RAM at **~0.03–0.04 MiB**.
- **UTF-8 Finite State Machine (`UTF8FSM`):** Masks invalid continuation/leading bytes at every step so output is always valid UTF-8 without `errors="ignore"` or ASCII-only restrictions.

---

## 2. Real-Time Autonomous Learning System (`IOTA-ALS`)

`IOTA-ALS` (`IOTA/iota/autonomous/`) continuously learns from live open-knowledge sources without manual instruction datasets:

```text
SourceRegistry (sources.yaml)
   │  (Prioritizes dynamic REST feeds: Wikimedia & Wikipedia summaries)
   ▼
PoliteCrawler (crawler.py)
   │  (SSRF IP subnet blocks, DNS check, per-domain rate limit, daily quota)
   ▼
SafeExtractor (extractor.py)
   │  (Clean HTML/JSON/Markdown/XML extraction; strips tags & URLs)
   ▼
PrivacySafetyFilter (filtering.py) & DeduplicationEngine (deduplication.py)
   │  (PII redaction, quality checks, SHA-256 deduplication)
   ▼
CuriosityScorer (curiosity.py) & AutonomousDatasetBuilder (dataset_builder.py)
   │  (Novelty/uncertainty scoring + causal train/val stream split)
   ▼
IOTAModel.train_on_byte() ──► AutonomousEvaluator (evaluator.py)
   │                             (Measures candidate BPB & retention vs prior model)
   ▼
PromotionManager (promotion.py)
   └── Atomically promotes to checkpoints/approved/latest_approved.json (or rejects/rolls back)
```

---

## 3. Benchmark Results (Pure CPU)

Evaluated on held-out validation bytes (`IOTA/tests/benchmark_r1_r2_ppm.py`):

| Model Architecture | Smoothing / Method | Val BPB | Perplexity | Peak Inference RAM |
| :--- | :--- | :---: | :---: | :---: |
| Uniform Baseline | Pure Entropy | 8.000 | 256.00 | 0.0 KiB |
| PPM-C (Order 4) | Escape Smoothing | 4.879 | 29.43 | 8.1 KiB |
| IOTA R1 | Lidstone Blend | 3.912 | 15.05 | 23.8 KiB |
| **IOTA R2 (Current)** | **Modified Kneser-Ney + Sparse** | **3.692** | **12.92** | **19.1 KiB** |

- **Automated Regression Suite (`pytest IOTA/tests -v`):** **14 / 14** tests passing (probability axioms, serialization round-trip, bounded memory, temperature sweep, paraphrase generalization).

---

## 4. Quick Start & Usage

### 4.1 Installation
```bash
pip install -r IOTA/requirements.txt
```

### 4.2 Run Automated Tests & Diagnostics
```bash
# Run all 14 unit, UTF-8, memory, and generalization tests
pytest IOTA/tests -v

# Run R1 vs Modified Kneser-Ney R2 vs PPM-C benchmark
python IOTA/tests/benchmark_r1_r2_ppm.py

# Run 20-point system & probability diagnostics
python IOTA/tests/diagnose_root_cause.py
```

### 4.3 Train with Real-Time Data (Autonomous Learning)
```bash
# Run a single real-time learning cycle from live Wikipedia/open feeds
python cli.py learn --once

# Run continuous real-time learning cycles (e.g., 5 cycles, 5 live docs per cycle)
python cli.py learn --continuous --cycles 5 --max-docs 5

# Inspect approved & candidate checkpoints
python cli.py checkpoints list
```

### 4.4 Train from Local Corpus or Full Multi-Phase Pipeline
```bash
# Train a nano/micro/base model on a local text file
python train.py --config IOTA/configs/nano.toml --data IOTA/data/tiny_corpus.txt

# Execute the complete multi-phase training & baseline pipeline
python run_all_phases.py
```

### 4.5 Interactive Chat & Generation
```bash
# Interactive chat with the real-time autonomously learned model
python chat.py --checkpoint checkpoints/approved/latest_approved.json

# Single-shot query
python chat.py --checkpoint checkpoints/approved/latest_approved.json --prompt "what is photosynthesis" --temperature 0.3

# Optional: instruction-adapted assistant checkpoint
python chat.py --checkpoint checkpoints/base_instruct.json
```

### 4.6 CLI & Local HTTP API Server
```bash
python cli.py doctor          # Verify system health, storage, and dependencies
python cli.py status          # Show active approved model size and rollback depth
python cli.py sources list    # List permitted open-knowledge sources
python cli.py serve           # Start local HTTP API server (127.0.0.1:8080)
```

---

## 5. Complete Codebase Reference

| Path | Purpose |
| :--- | :--- |
| `cli.py`, `IOTA/iota/cli.py` | Root & package CLI (`init`, `doctor`, `sources`, `discover`, `learn`, `status`, `checkpoints`, `instruct`, `chat`, `serve`) |
| `chat.py`, `IOTA/chat.py` | UTF-8 FSM-constrained chat engine with word-boundary topic priming and `tracemalloc` profiling |
| `train.py`, `evaluate.py`, `generate.py`, `benchmark.py` | Root entrypoints for training, BPB evaluation, raw generation, and baseline comparison |
| `run_all_phases.py` | End-to-end 10-phase research & model build pipeline |
| `IOTA/iota/model.py` | `IOTAModel` orchestrating context buffer, `TransformationEngine`, `PredictionEngine`, `LocalLearningLaw`, and `ConsolidationEngine` |
| `IOTA/iota/core/` | `InformationParticle`, `TransformationEngine`, `InteractionManager`, `ComputationBudget` |
| `IOTA/iota/language/` | `PredictionEngine` (R1 & Modified KN R2), `GenerationEngine`, `UTF8FSM`, `ByteStream`, `PatternDiscovery` |
| `IOTA/iota/memory/` | `KnowledgeStore` (FNV-1a indexed), `ConsolidationEngine` (utility-based pruning), `Relationships` |
| `IOTA/iota/learning/` | `LocalLearningLaw` (EMA delta-utility), `CreditAssignment`, `UtilityTracker` |
| `IOTA/iota/autonomous/` | `AutonomousScheduler`, `SourceRegistry`, `PoliteCrawler`, `SafeExtractor`, `PrivacySafetyFilter`, `DeduplicationEngine`, `CuriosityScorer`, `AutonomousDatasetBuilder` |
| `IOTA/iota/validation/` | `AutonomousEvaluator` (BPB & retention ratio), `PromotionManager` (atomic promotion & rollback) |
| `IOTA/iota/energy/` | `CostModel`, `OperationCounter`, `Profiler` |
| `IOTA/iota/api/server.py` | Local HTTP API server for status and inference |
| `IOTA/baselines/` | `NgramBaseline`, `PPMBaseline` (PPM-C), `RecurrentBaseline`, `TransformerBaseline` |
| `IOTA/configs/` | `nano.toml`, `micro.toml`, `base.toml`, `prototype.toml`, `model.yaml`, `autonomous.yaml`, `sources.yaml` |
| `IOTA/research/` | Mathematical foundation, architecture spec, prior art, complexity analysis, hypotheses, experiment logs |

---

## 6. Further Development & Roadmap

Planned engineering and research milestones to advance IOTA-LM and IOTA-ALS:

1. **Multi-Byte Subword Particle Merging (BPE-Free Composition):**
   - Automatically merge high-utility adjacent byte particles into composite phrase particles to capture longer semantic structures without fixed external tokenizers.
2. **Hierarchical Graph Clustering for Long-Range Discourse:**
   - Extend context modeling beyond the 32-byte suffix window using directed relational edges ($R_i$) for multi-sentence and paragraph-level coherence.
3. **Native C / Rust / Cython Acceleration:**
   - Compile the hot `predict_r2()` sparse lookup and `TransformationEngine.activate()` loops into a native extension to scale CPU throughput from ~1–2 KB/s to **>50 KB/s**.
4. **Expanded Real-Time Knowledge Connectors:**
   - Add RSS/Atom scientific preprints (arXiv abstracts), Wikipedia category/link traversal, and structured technical documentation crawlers with adaptive `robots.txt` parsing.
5. **Distributed / Federated Particle Merging:**
   - Enable additive merging of `InformationParticle` count vectors across independent IOTA nodes without sharing raw training documents.
6. **Continuous Background Daemon & Web UI:**
   - Add a lightweight background scheduler service (`cli.py learn --continuous`) paired with a live dashboard in `iota/api/server.py` to monitor BPB trends, particle growth, and promotion history in real time.

---

## License

See [LICENSE](LICENSE) for details.
