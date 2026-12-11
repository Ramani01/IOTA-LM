# IOTA Prior Art Review

**Status:** Research Proposal — no validated IOTA implementation exists yet.  
**Purpose:** G0 research gate — document exact mathematical distinctions before novelty claims.  
**Search scope:** Published academic literature through 2024; patents not exhaustively searched.

---

## 1. Uniform / Unigram Models

### (a) Exact Math

$$P(b) = \frac{1}{256} \quad \text{(uniform)}$$

$$P(b) = \frac{\text{count}(b) + \alpha}{\sum_{b'} (\text{count}(b') + \alpha)} \quad \text{(smoothed unigram, Laplace } \alpha=1\text{)}$$

Bits per byte (uniform): $-\log_2(1/256) = 8.0$ bpb (theoretical maximum).

### (b) Reference

Shannon, C. E. (1948). *A Mathematical Theory of Communication.* Bell System Technical Journal, 27(3), 379–423.

### (c) IOTA Distinction

Uniform/unigram carries **no context**. IOTA particles are keyed by context byte sequences (up to 8 bytes), so each particle encodes a *conditional* distribution $P(b \mid \text{context})$. Even the simplest active particle outperforms unigram on any structured byte stream. Unigram serves as the **floor baseline** (8.0 bpb) for hypothesis H1.

---

## 2. N-gram Models

### (a) Exact Math

Order-$n$ model with Laplace smoothing (additive-$\alpha$):

$$P(b \mid c_1, \ldots, c_{n-1}) = \frac{\text{count}(c_1,\ldots,c_{n-1},b) + \alpha}{\text{count}(c_1,\ldots,c_{n-1}) + 256\alpha}$$

Memory: $O(256^n)$ possible contexts. For $n=4$, up to $4.3 \times 10^9$ entries — in practice sparse.

### (b) Reference

Jelinek, F. (1990). Self-Organized Language Modeling for Speech Recognition. In *Readings in Speech Recognition*, 450–506. Morgan Kaufmann.

Kneser, R., & Ney, H. (1995). Improved backing-off for M-gram language modeling. *ICASSP*, 1, 181–184.

### (c) IOTA Distinction

N-gram order is **fixed** at construction time. IOTA particles are **dynamically created** per observed context, with no fixed order. The same particle store can simultaneously hold unigram particles (context=`b""`) and 8-byte context particles. Additionally, IOTA particles carry **utility scores** $U_i$ so a 4-gram particle that is rarely predictive is downweighted in the mixture, while a 1-gram particle that reliably predicts high-entropy regions gains weight. Standard n-grams mix via interpolation with fixed coefficients; IOTA uses data-driven EMA utility blending.

---

## 3. PPM (Prediction by Partial Matching)

### (a) Exact Math

Order-$k$ PPM uses escape mechanism to blend variable-order estimates:

$$P_{\text{PPM}}(b \mid c) = \lambda_k P_k(b \mid c) + (1-\lambda_k)[\lambda_{k-1} P_{k-1}(b \mid c') + \ldots]$$

where $\lambda_k = \frac{\text{count}(c)}{\text{count}(c) + q}$ and $q$ is an escape constant.
PPM-C: $q = \text{unique symbols seen in context } c$.

Cleary-Witten (PPM-A): $P_{\text{esc}} = \frac{1}{\text{count}(c)+1}$.

### (b) Reference

Cleary, J. G., & Witten, I. H. (1984). Data compression using adaptive coding and partial string matching. *IEEE Transactions on Communications*, 32(4), 396–402.

Moffat, A. (1990). Implementing the PPM data compression scheme. *IEEE Transactions on Communications*, 38(11), 1917–1921.

### (c) IOTA Distinction

PPM organizes contexts in a **suffix trie** (or suffix tree) with deterministic backing-off. IOTA has **no suffix link structure**; instead, particles are addressed by FNV hash of the context bytes and blended via **learned utility weights**. In PPM, all orders contribute through a fixed escape chain. In IOTA, low-utility particles contribute less mass regardless of their context length. Furthermore, PPM cannot encode **cross-context relationships** (e.g., "pattern X appearing at position $t$ predicts pattern Y at position $t+5$"). IOTA's $R_i$ relationship graph encodes such delayed co-activation patterns. This is the primary structural distinction: **relational co-activation weighting** is absent from PPM.

---

## 4. CTW (Context-Tree Weighting)

### (a) Exact Math

CTW defines a weighted probability at each node of a context tree of maximum depth $D$:

$$P_w^s(x) = \begin{cases} P_e^s(x) & \text{if } s \text{ is a leaf} \\ \frac{1}{2} P_e^s(x) + \frac{1}{2} P_w^{s0}(x^0) P_w^{s1}(x^1) & \text{otherwise} \end{cases}$$

where $P_e^s$ is the Krichevsky-Trofimov (KT) estimator:

$$P_e^s(b) = \frac{a_b + 1/2}{n + 256/2} \quad (a_b = \text{count of byte } b \text{ at node } s)$$

### (b) Reference

Willems, F., Shtarkov, Y., & Tjalkens, T. (1995). The context-tree weighting method: basic properties. *IEEE Transactions on Information Theory*, 41(3), 653–664.

### (c) IOTA Distinction

CTW computes a **provably optimal Bayesian mixture** over all context trees of depth $\leq D$ — a theoretical guarantee IOTA cannot match. However, CTW's tree is **static in topology** and uses a fixed KT estimator at each node. IOTA's particle store is **sparse and grows only for observed contexts**, using FNV hashing for O(1) expected lookup. More importantly, CTW has no mechanism for **utility-driven dormancy** or **cross-context relational weighting**. IOTA's $R_i$ edges can represent that observing context $A$ raises the activation weight of a particle matching context $B$, encoding temporal co-occurrence that CTW cannot represent.

---

## 5. RNNs / LSTMs / GRUs

### (a) Exact Math

**RNN:** $h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$; $y_t = \text{softmax}(W_o h_t)$

**LSTM gates:**

$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$,
$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$,
$\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)$,
$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$,
$h_t = o_t \odot \tanh(c_t)$

Per-step cost: $O(d^2)$ arithmetic ($d$ = hidden size). Parameter count: $O(d^2)$.

### (b) Reference

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.

Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*, 1724–1734.

### (c) IOTA Distinction

LSTMs learn **dense continuous recurrent state** via global backpropagation through time (BPTT). IOTA has **no gradient computation** and **no dense weight matrices**. IOTA's state is a sparse collection of particles with discrete count arrays and float32 utilities — not a continuous latent vector. Memory scales with $O(M)$ distinct observed contexts, not $O(d^2)$ fixed parameters. The distinction is real: IOTA uses **local predictive credit** ($\Delta U_i = \gamma(B_i - U_i)$) rather than BPTT.

---

## 6. Transformers

### (a) Exact Math

Scaled dot-product attention:

$$\text{Attn}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

$Q = XW_Q,\ K = XW_K,\ V = XW_V \in \mathbb{R}^{n \times d_k}$.

Prefill cost: $O(n^2 d)$ per layer. Autoregressive decoding with KV-cache: $O(nd)$ per token per layer. Total parameter count: $O(L \cdot d^2)$ for $L$ layers.

### (b) Reference

Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*, 30.

Brown, T., et al. (2020). Language models are few-shot learners (GPT-3). *NeurIPS*, 33.

### (c) IOTA Distinction

Transformers require **pre-allocated dense weight matrices** trained via gradient descent. IOTA has **no weight matrices**. IOTA's per-byte cost is $O(B \cdot R)$ where $B$ (transformation budget) and $R$ (max relationships per particle) are both bounded constants — giving **O(1) per-byte inference cost** independent of sequence length. The tradeoff: Transformers can attend to arbitrary long-range dependencies; IOTA's relational graph captures only the bounded neighbourhood observed at training time.

---

## 7. State Space Models (S4, Mamba)

### (a) Exact Math

**Linear SSM (discrete):**

$$h_t = \bar{A} h_{t-1} + \bar{B} x_t, \quad y_t = C h_t$$

**Mamba selective mechanism:** $(\bar{A}_t, \bar{B}_t, C_t) = f_\theta(x_t)$ — input-dependent.

Recurrent decoding: $O(d_{\text{state}})$ per step. Convolution (parallel) prefill: $O(n \log n \cdot d)$.

### (b) Reference

Gu, A., et al. (2022). Efficiently modeling long sequences with structured state spaces (S4). *ICLR*.

Gu, A., & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. *arXiv:2312.00752*.

### (c) IOTA Distinction

SSMs use **continuous linear recurrence** with learned structured matrices trained by gradient descent. IOTA uses **discrete count statistics** and **hash-indexed particle lookup** — no matrices at all. Mamba's selectivity is a smooth, differentiable gating on a dense state; IOTA's selectivity is binary context matching (hash equality) followed by bounded graph traversal. IOTA cannot learn SSM-style continuous mixing; SSMs cannot represent IOTA-style cross-context relational co-activation without additional structure.

---

## 8. Graph Neural Networks

### (a) Exact Math

Message passing (MPNN framework):

$$m_i^{(l+1)} = \sum_{j \in \mathcal{N}(i)} M_\theta(h_i^{(l)}, h_j^{(l)}, e_{ij})$$
$$h_i^{(l+1)} = U_\theta(h_i^{(l)}, m_i^{(l+1)})$$

$M_\theta$, $U_\theta$ are neural networks; $e_{ij}$ edge features.

### (b) Reference

Gilmer, J., et al. (2017). Neural message passing for quantum chemistry. *ICML*, 1263–1272.

### (c) IOTA Distinction

GNNs use **neural network functions** $M_\theta$, $U_\theta$ trained by backpropagation. IOTA's "message passing" is deterministic arithmetic: weight $w_{ij}$ multiplies particle $j$'s utility contribution in the prediction blend. There are no neural update functions. IOTA's edges are **created and pruned online** by the local learning law — not by gradient descent. The distinction: **non-parametric local graph learning** vs. parametric GNN message functions.

---

## 9. Cellular Automata

### (a) Exact Math

1D CA: $s_i^{t+1} = f(s_{i-1}^t, s_i^t, s_{i+1}^t)$ where $f: \{0,\ldots,k-1\}^3 \to \{0,\ldots,k-1\}$ is a lookup table with $k^3$ entries.

Wolfram Rule 110 (known Turing-complete).

### (b) Reference

Wolfram, S. (1984). Universality and complexity in cellular automata. *Physica D*, 10(1-2), 1–35.

### (c) IOTA Distinction

CA rules are **homogeneous** (same rule at every cell) and **fixed topology** (regular grid). IOTA particles have **heterogeneous local rules** (different count distributions $S_i$ per particle) and **evolving, non-regular topology** (relationships in $R_i$ learned from co-activation). CA have no learning mechanism; IOTA's utility update law $U_i \mathrel{+}= \gamma(B_i - U_i)$ is an online credit assignment rule absent from any standard CA formulation. IOTA produces an explicit normalized probability distribution over 256 bytes.

---

## 10. Hyperdimensional Computing (HDC)

### (a) Exact Math

HDC uses $d$-dimensional hypervectors ($d \approx 10{,}000$), operations:
- **Bundling:** $A \oplus B = \text{sign}(A + B)$ (majority)
- **Binding:** $A \otimes B$ (component-wise XOR for binary)
- **Similarity:** $\cos(A, B) = \frac{A \cdot B}{\|A\|\|B\|}$

Pattern: $P = x_1 \otimes \rho^{n-1}(x_1) \oplus x_2 \otimes \rho^{n-2}(x_2) \oplus \ldots$ (position-encoded n-gram).

### (b) Reference

Kanerva, P. (2009). Hyperdimensional computing: An introduction to computing in distributed representations with high-dimensional random vectors. *Cognitive Computation*, 1(2), 139–159.

### (c) IOTA Distinction

HDC stores knowledge in **monolithic high-dimensional vectors** updated by bundling. IOTA stores knowledge in **sparse, individually addressable particles** with per-context count arrays. HDC query cost is $O(d)$ regardless of knowledge volume; IOTA query cost is O(1) hash lookup. HDC representations are **holographic** (all items share the same vector space); IOTA representations are **local and separable** (each particle owns its own $S_i$). HDC has no concept of per-pattern utility or eviction; IOTA explicitly evicts lowest-$U_i$ particles when capacity is exceeded.

---

## 11. Local / Hebbian Learning

### (a) Exact Math

Hebb's rule: $\Delta w_{ij} = \eta \cdot x_i \cdot x_j$ (pre × post correlation).

BCM rule: $\Delta w_{ij} = \phi(y_j, \theta_m) \cdot x_i$ where $\phi$ changes sign at sliding threshold $\theta_m$.

Oja's rule: $\Delta w_{ij} = \eta (x_i y_j - y_j^2 w_{ij})$ (maintains $\|w\|=1$).

### (b) Reference

Hebb, D. O. (1949). *The Organization of Behavior.* Wiley.

Bienenstock, E., Cooper, L., & Munro, P. (1982). Theory for the development of neuron selectivity. *Journal of Neuroscience*, 2(1), 32–48.

### (c) IOTA Distinction

Hebbian rules strengthen connections based on **simultaneous activation** with no explicit task objective. IOTA's relationship reinforcement law:

$$w_{ij} \mathrel{+}= \alpha (1 - w_{ij})$$

is structurally Hebbian but is explicitly **task-conditioned**: reinforcement occurs only when particle $j$ is co-active with particle $i$ during a prediction step. Moreover, IOTA's utility update uses **prediction benefit** $B_i = \log_2 256 - \log_2(\text{total}/\text{count}[x_t])$ as the error signal — a measurable information-theoretic quantity, not a biological analogy. This distinguishes IOTA's credit assignment from both pure Hebb and BCM.

---

## 12. MDL / Algorithmic Compression

### (a) Exact Math

**Minimum Description Length (MDL):**

$$\hat{M} = \arg\min_M [L(M) + L(\text{data} \mid M)]$$

where $L(M)$ is model description length in bits and $L(\text{data} \mid M)$ is data coding length.

**LZ77/LZ78:** Compress by replacing repeated phrases with back-references $(d, l)$ — offset $d$, length $l$.

### (b) Reference

Rissanen, J. (1978). Modeling by shortest data description. *Automatica*, 14(5), 465–471.

Ziv, J., & Lempel, A. (1977). A universal algorithm for sequential data compression. *IEEE Transactions on Information Theory*, 23(3), 337–343.

Grünwald, P. (2007). *The Minimum Description Length Principle.* MIT Press.

### (c) IOTA Distinction

MDL selects models by minimizing total description length — a **global, offline criterion**. LZ-family compressors build a dictionary of past phrases but produce **no probability distribution** (they produce a compressed bitstream). IOTA produces an explicit normalized $P(b \mid \text{context})$ over 256 bytes at every step — a true language model. IOTA's utility term $B_i$ is related to MDL (it measures bits saved vs. uniform), but IOTA applies this as a **local, online** credit signal to individual particles rather than a global model selection criterion. IOTA cannot guarantee MDL-optimal structure selection; it uses bounded greedy updates instead.

---

## Summary Table

| Paradigm | Fixed context order? | Gradient training? | Explicit P(b|ctx)? | Relational graph? | Local utility? | IOTA Key Distinction |
|---|---|---|---|---|---|---|
| Uniform | — | No | Yes (1/256) | No | No | IOTA conditions on context |
| N-gram | Yes (fixed n) | No | Yes | No | No | Variable contexts + utility blend |
| PPM | Variable (tree) | No | Yes | No | No | Hash-indexed, no suffix links, relational R edges |
| CTW | Variable (tree) | No | Yes (Bayesian mix) | No | No | Sparse, no tree structure, cross-context R edges |
| RNN/LSTM | Implicit (all) | Yes (BPTT) | Yes | No | No | No matrices, no gradients, local credit |
| Transformer | Full context | Yes (gradient) | Yes | No (attention) | No | O(1) per-byte cost, no weight matrices |
| SSM/Mamba | Fixed state dim | Yes (gradient) | Yes | No | No | Discrete counts, no continuous state |
| GNN | Graph | Yes (gradient) | No | Yes (fixed/static) | No | Locally learned graph, no neural message fns |
| CA | Local grid | No | No | Fixed grid | No | Heterogeneous rules, evolving topology, produces P |
| HDC | Holographic | No | No | No | No | Separable particles, explicit utility, O(1) lookup |
| Hebbian | Pairwise | No | No | Implicit | No | Task-conditioned credit, info-theoretic benefit |
| MDL/LZ | Global, offline | No | No | No | Implicit | Online, produces explicit P, local credit |

> **Important:** These distinctions are *proposed* and *unvalidated*. Whether IOTA's relational graph provides measurable benefit over PPM/CTW is hypothesis H2 and must be verified experimentally. See `hypotheses.md`.
