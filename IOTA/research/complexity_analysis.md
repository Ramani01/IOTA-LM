# IOTA Complexity Analysis: Time, Space, Arithmetic, and Scaling Bounds

## 1. Notation and Dimensional Parameters

Let:
- $n$: Length of the input context sequence in bytes.
- $L$: Maximum context pattern length indexed by Information Particles ($L \le 8$ in Nano, $L \le 16$ in Micro).
- $M$: Total number of active particles in the `KnowledgeStore` ($M \le M_{\max} = 4,096$ in Nano).
- $R$: Maximum number of directed relational edges per particle ($R_{\max} = 16$).
- $K$: Maximum number of activated particles per input byte ($K \le 16$).
- $B$: Computational operation budget per byte ($B = 32$ in Nano).
- $|\Sigma|$: Alphabet size (fixed at 256 for raw UTF-8 bytes).

---

## 2. Per-Byte Inference Complexity

### 2.1 Suffix Activation Phase
- **Algorithm**: Suffix hash lookup for lengths $k \in \{L, L-1, \dots, 1\}$.
- **Hash Computation**: FNV-1a on byte slices of length $k \le L$.
  - Arithmetic operations: $2k$ (one XOR, one 32-bit multiplication per byte).
  - Worst-case time: $O(L^2)$ total operations.
  - Typical time: $O(L)$ with rolling hash or bounded $L \le 8$ (at most 16 integer operations).
- **Table Lookup**: Expected $O(1)$ per suffix length via hash map.
- **Candidate Return**: At most $K = 16$ matching particles.

### 2.2 Prediction Distribution Construction
- **Local Particle Distribution**:
  - Each active particle $I_i$ has counts vector $S_i.\text{counts} \in \mathbb{N}^{256}$ and scalar total $N_i$.
  - Laplace smoothing: $P_i(b) = \frac{S_i.\text{counts}[b] + \alpha}{N_i + 256\alpha}$.
  - Arithmetic per particle: 256 additions, 256 divisions $\implies 512$ FLOPs.
  - For $K$ active particles: $K \times 512$ FLOPs. With $K \le 16$, this is at most 8,192 operations.
- **Softmax Mixture Weighting**:
  - Max-subtraction over $K$ utility scalars: $K$ operations.
  - Exponentiation and summation: $K$ calls to `exp` + $K$ additions.
  - Normalization: $K$ divisions.
  - Blend: $\sum_{i=1}^K \omega_i P_i(b)$ requires $256 \times K$ multiply-adds.
  - Renormalization: 256 divisions.
- **Total Inference Time Complexity**:
  $$T_{\text{infer}} = O(L + K \cdot |\Sigma|)$$
  Since $L \le 8, K \le 16, |\Sigma| = 256$ are all constants independent of context length $n$:
  $$T_{\text{infer}} = O(1) \quad \text{per byte processed.}$$

---

## 3. Per-Byte Learning Complexity (Predict-Before-Observe)

### 3.1 Local State Transformation
- Counter increment: $S_i.\text{counts}[x_t] \leftarrow S_i.\text{counts}[x_t] + 1$ takes $O(1)$ operations per particle.
- For $K$ active particles: $O(K)$ updates.

### 3.2 Relational Edge Formation and Decay
- Pairwise co-activation check among $K$ active particles:
  - Directed pairs: $K \cdot (K - 1) \le 16 \times 15 = 240$ pairs.
  - Edge lookup and reinforcement bounded by budget $B$: $\min(K(K-1), B) \le 32$ operations.
  - Background edge decay: $O(R_{\max}) = O(16)$ operations per active particle.

### 3.3 Credit Assignment & Utility Update
- Benefit $B_i = \max\left(0, 8.0 - (-\log_2 P_i(x_t))\right)$: 1 logarithm, 1 subtraction per particle.
- Net utility update: $\Delta U_i = \alpha B_i - \beta C_i - \gamma S_i$: 3 multiply-adds per particle.
- Exponential moving average: $U_i \leftarrow (1-\gamma) U_i + \gamma \Delta U_i$: 2 operations.
- **Total Learning Time Complexity**:
  $$T_{\text{learn}} = O(K + \min(K^2, B) + K) = O(1) \quad \text{per byte.}$$

---

## 4. Space and Memory Complexity

### 4.1 Transient Working Memory (Inference State)
- Rolling context buffer: $L$ bytes ($L \le 8$).
- Active particle pointers: $K \le 16$ references.
- Temporary probability vector: 256 float64 values (2,048 bytes).
- **Total Transient Memory**: Bounded at $< 4$ KiB, strictly independent of context length $n$.

### 4.2 Persistent Model Knowledge Store
- Each Information Particle $I_i$ memory breakdown:
  - Identity key $K_i$: 4 bytes (`uint32`).
  - Context byte string $c_i$: $1 \dots 8$ bytes (average 5 bytes).
  - Frequency counters $S_i.\text{counts}$: $256 \times 4$ bytes = 1,024 bytes.
  - Total and metadata: $4 \times 3$ bytes = 12 bytes.
  - Relational edge list $R_i$: 16 tuples of $(4 + 4 + 1)$ bytes = 144 bytes.
  - Utility and history $U_i, H_i$: $4 + (8 \times 5)$ bytes = 44 bytes.
  - Total per particle: $\approx 1,230$ bytes.
- Knowledge store capacity:
  $$M \le M_{\max} \implies \text{Total Persistent Space} \le M_{\max} \times 1.23 \text{ KiB}$$
  - For **Nano** ($M_{\max} = 4,096$): $\approx 5.0$ MiB.
  - For **Micro** ($M_{\max} = 16,384$): $\approx 20.1$ MiB.
- **Total Space Complexity**: Strictly $O(M_{\max})$, bounded and constant over sequence processing.

---

## 5. Summary Table: IOTA vs. Alternative Architectures

| Architecture | Prefill Time (Length $n$) | Per-Token / Per-Byte Decode | Transient Cache Memory | Parameter / State Scaling |
| :--- | :---: | :---: | :---: | :---: |
| **Transformer (Dense Attention)** | $O(n^2 \cdot d)$ | $O(n \cdot d + d^2)$ | $O(n \cdot d \cdot \text{layers})$ | Fixed parameter matrix |
| **Recurrent Network (RNN/GRU)** | $O(n \cdot d^2)$ | $O(d^2)$ | $O(d \cdot \text{layers})$ | Fixed parameter matrix |
| **Selective SSM (Mamba)** | $O(n \cdot d)$ | $O(d \cdot s)$ | $O(d \cdot s)$ | Fixed parameter matrix |
| **Standard PPM-C Trie** | $O(n \cdot L)$ | $O(L)$ | $O(L)$ | Unbounded trie growth $O(n \cdot L)$ |
| **IOTA-LM (PRP System)** | **$O(n)$** | **$O(1)$** | **$O(1)$ ($<4$ KiB)** | **Bounded graph $O(M_{\max})$** |

### Key Guarantees:
1. **$O(1)$ Per-Byte Processing**: Execution time per byte does not grow with document length.
2. **Strictly Bounded Transient Memory**: Does not maintain an expanding KV-cache; memory working set remains under 256 MiB.
3. **Controlled Pruning**: Eviction guarantees persistent storage never exceeds the configured capacity limit.

