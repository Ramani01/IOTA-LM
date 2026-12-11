# IOTA Mathematical Foundation: Predictive Relational Particle (PRP) System

## 1. Executive Summary and Problem Statement

The Information-Oriented Transformation Architecture (IOTA) addresses the fundamental problem of maximizing useful predictive language intelligence per unit of energy on standard CPU architectures. Conventional neural language models rely on global backpropagation, continuous matrix multiplications $O(d^2)$ or $O(N \cdot d)$, and extensive floating-point activation caches. 

IOTA introduces a discrete, layerless, localized computational paradigm: the **Predictive Relational Particle (PRP)** system. Under this framework, learned knowledge is maintained as an evolving graph of discrete Information Particles, each representing a localized pattern context equipped with empirical transition frequencies, directed relational affinities, and predictive utility metrics.

---

## 2. Formal Specification of the Information Particle

An Information Particle $I_i$ is defined as the 5-tuple:
$$I_i = (K_i, S_i, R_i, U_i, H_i)$$

### 2.1 State Components and Exact Bit Layout

1. **Identity Key ($K_i \in \mathbb{N}_{\le 2^{32}-1}$)**:
   - Type: `uint32`
   - Deterministic 32-bit FNV-1a hash of the native conditioning byte sequence context $c_i \in \Sigma^{\le L}$ ($L \le 8$, $\Sigma = \{0, \dots, 255\}$):
     $$\text{hash}(c_i) = \left( \text{offset\_basis} \oplus b_1 \right) \cdot \text{prime} \dots \pmod{2^{32}}$$
   - Size: 4 bytes.

2. **Local State ($S_i$)**:
   - `context`: Native byte sequence $c_i \in \{0, \dots, 255\}^k$, $1 \le k \le 8$ (1 to 8 bytes).
   - `counts`: Array of 256 unsigned integer transition frequencies:
     $$S_i.\text{counts}[b] \in \mathbb{N}_{\le 2^{32}-1}, \quad \forall b \in \{0, \dots, 255\}$$
     (256 $\times$ 4 bytes = 1,024 bytes).
   - `total`: Cumulative observation count $N_i = \sum_{b=0}^{255} S_i.\text{counts}[b]$ (`uint32`, 4 bytes).
   - `access_count`: Total activation count (`uint32`, 4 bytes).
   - `created_at`: Training step timestamp (`uint32`, 4 bytes).

3. **Relational Bounded Neighborhood ($R_i$)**:
   - Directed weighted edges to temporally and contextually co-active particles:
     $$R_i = \left\{ (j, w_{ij}, \tau_{ij}) \mid j \in \mathbb{N}_{< 2^{32}}, \, w_{ij} \in [0.0, 1.0], \, \tau_{ij} \in \{0, \dots, 255\} \right\}, \quad |R_i| \le R_{\max} = 16$$
   - Each edge: `target_id` (4 bytes), `weight` (4-byte float32), `type` (1 byte) = 9 bytes $\times$ 16 = 144 bytes.

4. **Predictive Utility Metric ($U_i \in \mathbb{R}$)**:
   - Type: `float32` (4 bytes).
   - Exponential moving average of predictive benefit minus operational costs:
     $$U_i(t+1) = (1 - \gamma) \cdot U_i(t) + \gamma \cdot \Delta U_i(t)$$

5. **Compact Empirical History ($H_i$)**:
   - Ring buffer of the last $H_{\max} = 8$ predictions:
     $$H_i = \left( (p_k, y_k) \right)_{k=1}^8, \quad p_k \in [0.0, 1.0] \text{ (float32)}, \, y_k \in \{0, \dots, 255\} \text{ (uint8)}$$
   - Size: 8 $\times$ 5 bytes = 40 bytes.

**Total Particle Memory Footprint**: Approximately 1,224 bytes in packed binary representation.

---

## 3. Fundamental Transformation Law

For each observed input symbol $x_t \in \Sigma$ under budget $B_t$, the transformation law $T$ proceeds through five phases:

### Phase 1: Bounded Suffix Activation
Let the recent observed context be $C_t = (x_{t-k}, \dots, x_{t-1})$. The activation operator queries matching particles for suffixes of length $k \in \{1, \dots, \min(L, |C_t|)\}$:
$$\mathcal{A}(C_t) = \{ I_i \mid I_i.\text{context} = C_t[-k:] \}, \quad |\mathcal{A}(C_t)| \le 16$$

### Phase 2: Local State Transformation
Each activated particle $I_i \in \mathcal{A}(C_t)$ updates its local counts and relationships:
$$S_i.\text{counts}[x_t] \leftarrow S_i.\text{counts}[x_t] + 1$$
$$S_i.\text{total} \leftarrow S_i.\text{total} + 1$$

For co-activated particles $I_i, I_j \in \mathcal{A}(C_t), i \ne j$:
$$w_{ij} \leftarrow w_{ij} + \alpha \cdot (1 - w_{ij}) \quad \text{[Hebbian Co-activation Reinforcement]}$$
$$w_{ij} \leftarrow w_{ij} \cdot (1 - \beta) \quad \text{[Background Decay]}$$

### Phase 3: Blended Next-Byte Predictive Distribution
Each particle computes a Laplace-smoothed predictive distribution:
$$P_i(b) = \frac{S_i.\text{counts}[b] + \alpha_{\text{smooth}}}{S_i.\text{total} + 256 \cdot \alpha_{\text{smooth}}}$$

Active predictions are blended using a temperature-scaled softmax over utilities:
$$\omega_i = \frac{\exp(U_i / T)}{\sum_{j \in \mathcal{A}} \exp(U_j / T)}$$
$$P_{\text{particle}}(b) = \sum_{i \in \mathcal{A}} \omega_i \cdot P_i(b)$$
$$P(b \mid C_t) = (1 - \lambda_{\text{pat}}) P_{\text{particle}}(b) + \lambda_{\text{pat}} P_{\text{pattern}}(b)$$

### Phase 4: Local Learning Law (Credit Assignment)
Utility update satisfies:
$$\Delta U_i = \alpha_B \cdot B_i - \beta_C \cdot C_i - \gamma_S \cdot S_i$$
where:
- **Predictive Benefit**: $B_i = \max\left(0, -\log_2(1/256) - (-\log_2 P_i(x_t))\right) = \max\left(0, 8.0 - \text{loss}_i\right)$
- **Computation Cost**: $C_i = \frac{\text{ops\_used}}{B_{\max}}$
- **Storage Cost**: $S_i = \frac{\text{bytes}(I_i)}{1024}$

### Phase 5: Consolidation and Eviction
When $|\mathcal{K}| > M_{\max}$, particles with lowest utility $U_i$ are evicted:
$$\text{Evict} = \arg\min_{i \in \mathcal{K}} U_i$$

---

## 4. Worked Numerical Example

Consider training on the 3-byte sequence `"Hel"` ($x_1=72, x_2=101, x_3=108$):

1. **Step 1: Input `H` (72)**:
   - Context: $\emptyset$ (empty).
   - Uniform prior: $P(72) = 1/256 = 0.00390625$.
   - Loss: $-\log_2(1/256) = 8.000$ bits.
   - Observation: Particle $I_1$ for context `b""` updates counts: $S_0.\text{counts}[72] = 1, S_0.\text{total} = 1$.
   - Particle $I_2$ for context `b"H"` created.

2. **Step 2: Input `e` (101)**:
   - Context: `b"H"`.
   - $I_2$ (`b"H"`) has $N=0$. With Laplace smoothing ($\alpha=1$):
     $$P_{I_2}(101) = \frac{0 + 1}{0 + 256} = \frac{1}{256} = 0.00390625 \implies \text{Loss} = 8.000 \text{ bits}$$
   - Observation: $I_2$ updates: $S_{I_2}.\text{counts}[101] = 1, S_{I_2}.\text{total} = 1$.
   - Particle $I_3$ for context `b"He"` created.

3. **Step 3: Subsequent prediction given `b"H"`**:
   - If `b"H"` is observed again:
     $$P_{I_2}(101) = \frac{1 + 1}{1 + 256} = \frac{2}{257} \approx 0.007782$$
   - Loss: $-\log_2(0.007782) \approx 7.006$ bits.
   - Benefit: $B = 8.000 - 7.006 = 0.994$ bits.
   - Cost: $C = 2/32 = 0.0625$.
   - Net $\Delta U = 1.0 \times 0.994 - 0.01 \times 0.0625 - 0.001 \times 1.2 = +0.992$.
   - Utility $U_{I_2}$ increases from 0.0 to $0.1 \times 0.992 = +0.0992$.

---

## 5. Formal Comparison with Candidate Primitives

| Candidate Primitive | Representation | Transformation | Learning Mechanism | Trade-off / Decision |
| :--- | :--- | :--- | :--- | :--- |
| **Candidate 1: Discrete Suffix Automaton** | Suffix DAG with transition counters | Exact state transition | Suffix link splitting | Memorizes exact substrings; poor generalization to novel contexts. |
| **Candidate 2: Hyperdimensional Vector Associator** | 10,000-bit sparse binary hypervectors | Circular convolution and bundling | Hebbian vector addition | High Hamming distance lookup cost on CPU; slower than integer hashing. |
| **Candidate 3: Predictive Relational Particle (PRP) [Selected]** | Bounded hash-indexed particles with relational edges | Multi-scale suffix activation & Hebbian co-activation | Local surprise-weighted EMA utility | **Selected**: Optimal cache locality, $O(1)$ lookup, adaptive pruning, superior empirical BPB per cycle. |

