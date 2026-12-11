# AUTONOMOUS LEARNING PLAN: IOTA-ALS

**System**: IOTA-ALS (Autonomous Learning System)  
**Objective**: Self-directed acquisition, filtering, causal learning, validation, and zero-shot deployment on CPU.

---

## 1. End-to-End Pipeline Overview

```
[Permitted Internet Sources]
          │ (DNS check, SSRF block, Robots.txt, Rate Limit)
          ▼
[IOTA Crawler] ──> [Safe Extractor] ──> [Filter & PII Redactor]
                                                │
[Deduplication (Exact & MinHash)] <─────────────┘
          │
          ▼
[Curiosity & Priority Scoring Q(d)]
          │
          ▼
[Causal Dataset Builder] (Train / Val / Test split)
          │
          ▼
[Background Worker: IOTA Learning & Consolidation] ──> [Candidate Checkpoint]
                                                              │
[Validation Gate: Perplexity, Retention, Catastrophic Forgetting]
                                                              │
                       ┌──────────────────────────────────────┴──────────────────────────────────────┐
                       ▼                                                                             ▼
               [PASS: Promote]                                                               [FAIL: Rollback]
          Atomic swap to Live Inference                                                   Preserve prior state
```

---

## 2. Mathematical Priority Function (Curiosity Engine)

For any discovered document $d$:
$$Q(d) = \frac{\alpha N(d) + \beta U(d) + \gamma R(d) + \delta T(d)}{\epsilon + C(d)}$$

Where:
- $N(d)$: **Novelty** $\in [0, 1]$ computed via Jaccard distance against existing particle contexts.
- $U(d)$: **Predictive Uncertainty** $\in [0, 1]$ computed as mean model cross-entropy loss over bounded sample prefixes.
- $R(d)$: **Educational / Structural Relevance** $\in [0, 1]$ (presence of code, prose structure, syntax).
- $T(d)$: **Source Trust** $\in [0, 1]$ from verified registries (Wikimedia, OpenStax, Python Docs).
- $C(d)$: **Resource Cost** (byte length and estimated transformation time).

---

## 3. Subsystem Breakdown

1. **`iota/autonomous/discovery.py`**:
   - Manages `configs/sources.yaml` registry of permitted domains, licenses (CC-BY, CC-SA, Public Domain), and rate limits.
2. **`iota/autonomous/crawler.py`**:
   - Rate-limited HTTP client with strict SSRF defense: DNS resolution check blocking loopbacks (`127.0.0.0/8`), link-local (`169.254.0.0/16`), and private RFC 1918 subnets (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`).
   - Respects `robots.txt`, daily quota limits ($\le 10$ MB/day), and per-document caps ($\le 2$ MB).
3. **`iota/autonomous/extractor.py`**:
   - Safely parses Plain Text, HTML, JSON, Markdown, and XML without external entity expansion.
   - Strips boilerplate, ads, scripts, navigation headers.
4. **`iota/autonomous/filtering.py`**:
   - Removes private personal information (PII: emails, phone numbers, secret keys, passwords).
   - Enforces length, language, and information density thresholds.
5. **`iota/autonomous/deduplication.py`**:
   - Exact document hash deduplication + paragraph MinHash to eliminate duplicate training.
6. **`iota/autonomous/dataset_builder.py`**:
   - Builds causal byte streams with document separators and splits data into Train, Validation, and Test partitions.
7. **`iota/autonomous/scheduler.py`**:
   - Coordinates background learning cycles with CPU and thermal limits, pausing during user chat inference.
8. **`iota/validation/` & `iota/runtime/`**:
   - Atomic candidate verification, evaluation against fixed holdouts, zero-downtime model promotion and rollback.
9. **`iota/cli.py` & `iota/api/`**:
   - Unified command line interface and local REST API (`/v1/generate`, `/v1/chat/completions`, `/v1/learning/*`).

