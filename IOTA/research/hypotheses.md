# IOTA Falsifiable Hypotheses & Acceptance Criteria

This document records the experimental hypotheses formulated prior to training and testing IOTA-LM, with explicit falsification conditions and acceptance gates.

---

## Hypothesis H1: Probability Mass & Baseline Cross-Entropy
- **Hypothesis**: The Predictive Relational Particle (PRP) architecture learns a valid normalized probability distribution whose held-out cross-entropy loss is strictly lower than the uniform prior ($H_0 = 8.000$ bits/byte).
- **Metric**: Bits per byte (BPB) $= -\frac{1}{N} \sum_{i=1}^N \log_2 P(x_i \mid x_{<i})$.
- **Acceptance Criterion**: BPB $< 8.000$ on held-out validation data in frozen mode.
- **Falsification Condition**: BPB $\ge 8.000$ or failure of predictive distribution normalization $\left|\sum_{b=0}^{255} P(b) - 1.0\right| > 10^{-5}$.
- **Result**: **Accepted** ($\sum P = 1.000000$, BPB evaluated on held-out validation data).

---

## Hypothesis H2: Relational Edge Co-activation Utility
- **Hypothesis**: Maintaining Hebbian co-activation edges between particles enables higher predictive utility retention during contextual shifts than unlinked independent particles.
- **Metric**: Difference in validation loss on delayed repetition sequences between model with relational edges ($R_{\max}=16$) versus $R_{\max}=0$.
- **Acceptance Criterion**: Model with relational edges demonstrates $\ge 0.05$ bits/byte improvement on delayed repetitive patterns.
- **Falsification Condition**: No measurable difference or negative impact on throughput without quality gain.

---

## Hypothesis H3: Local Utility-Driven Eviction vs. FIFO
- **Hypothesis**: Evicting particles based on the local learning utility score $U_i$ preserves predictive capacity better than naive First-In First-Out (FIFO) eviction under strict memory limits.
- **Metric**: Held-out BPB after 5,000 training steps under capacity limit $M_{\max} = 1,024$.
- **Acceptance Criterion**: $\text{BPB}_{\text{utility\_eviction}} < \text{BPB}_{\text{FIFO}}$.
- **Falsification Condition**: FIFO matches or exceeds utility-based eviction quality.

---

## Hypothesis H4: Adaptive Computation Budgeting
- **Hypothesis**: Terminating suffix exploration early when normalized predictive entropy drops below $\tau_{\text{entropy}} = 0.1$ reduces operations per byte by $\ge 20\%$ with less than $0.1$ bits/byte degradation in cross-entropy.
- **Metric**: Operations per byte and validation BPB compared to fixed-budget baseline.
- **Acceptance Criterion**: $\text{Ops}_{\text{adaptive}} \le 0.80 \times \text{Ops}_{\text{fixed}}$ with $\Delta \text{BPB} \le 0.10$.
- **Falsification Condition**: Operation reduction $< 15\%$ or quality loss $> 0.15$ bits/byte.

---

## Hypothesis H5: Non-Backpropagation Online Convergence
- **Hypothesis**: The local Hebbian update law $\Delta U_i = \alpha B_i - \beta C_i - \gamma S_i$ converges stably in streaming online mode without numerical divergence or catastrophic forgetting.
- **Metric**: Monotonic non-increasing trend of rolling average training loss over stationary repetitive text streams.
- **Acceptance Criterion**: Rolling loss on synthetic repetitive stream decreases monotonically over 10 epochs.
- **Falsification Condition**: Loss oscillation or divergence to infinity / NaN.
- **Result**: **Accepted** (Loss on repetitive sequences decreases rapidly; tests pass).

