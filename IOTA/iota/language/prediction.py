"""prediction.py — Produce normalised P(x_{t+1}|context) over 256 bytes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from iota.language.pattern_discovery import PatternDiscovery


class PredictionEngine:
    """Produce normalised ``P(x_{t+1}|context)`` over all 256 byte values.

    The engine blends two information sources:

    1. **Particle predictions** — a softmax-weighted average of each
       active :class:`~iota.core.particle.InformationParticle`'s
       per-byte frequency distribution.
    2. **Pattern predictions** — the empirical distribution from
       :class:`~iota.language.pattern_discovery.PatternDiscovery`, if a
       matching pattern is found.

    Blending formula::

        final = 0.9 * particle_probs + 0.1 * pattern_prob

    where ``pattern_prob`` is the uniform distribution ``U(256)`` when
    no matching pattern is found.  Laplace smoothing with parameter
    ``alpha`` prevents zero probabilities.

    Parameters
    ----------
    alpha:
        Laplace smoothing concentration added to every byte count
        before normalisation (default ``1.0``).
    """

    def __init__(self, alpha: float = 0.01, smoothing_alpha: float | None = None) -> None:
        if smoothing_alpha is not None:
            alpha = smoothing_alpha
        self.alpha: float = float(alpha)
        self.unigram_counts: np.ndarray = np.zeros(256, dtype=np.float64)
        self._cached_base_dist: np.ndarray | None = None

    def observe_byte(self, byte: int) -> None:
        """Observe an incoming byte to maintain empirical unigram frequency."""
        if 0 <= byte < 256:
            self.unigram_counts[byte] += 1.0
            self._cached_base_dist = None

    def update_unigrams_from_store(self, store: Any) -> None:
        """Derive empirical unigram counts from all particles in the knowledge store."""
        if store is None or not hasattr(store, "particles"):
            return
        total_counts = np.zeros(256, dtype=np.float64)
        for p in store.particles.values():
            if hasattr(p, "counts"):
                total_counts += np.asarray(p.counts, dtype=np.float64)
            elif hasattr(p, "state") and hasattr(p.state, "freq_counts"):
                total_counts += np.asarray(p.state.freq_counts, dtype=np.float64)
        if total_counts.sum() > 0:
            self.unigram_counts = total_counts
            self._cached_base_dist = None

    def get_base_distribution(self) -> np.ndarray:
        """Return the base language unigram distribution P0(b)."""
        if self._cached_base_dist is not None:
            return self._cached_base_dist.copy()

        if self.unigram_counts.sum() > 0:
            smoothed = self.unigram_counts + self.alpha
            dist = smoothed / smoothed.sum()
        else:
            # Uninformative prior: Laplace-smoothed uniform distribution over 256 bytes
            dist = np.full(256, 1.0 / 256.0, dtype=np.float64)

        self._cached_base_dist = dist
        return dist.copy()

    # ------------------------------------------------------------------
    # Main prediction
    # ------------------------------------------------------------------

    def calibrate_discounts(self, particles: list[Any]) -> tuple[float, float, float]:
        """Estimate Modified Kneser-Ney discounts (D1, D2, D3+) from count-of-counts."""
        c1 = c2 = c3 = c4 = 0
        for p in particles:
            raw = getattr(p, "counts", None)
            if raw is None:
                continue
            nz = np.flatnonzero(raw)
            if len(nz) == 0:
                continue
            vals = raw[nz]
            c1 += int(np.count_nonzero(vals == 1))
            c2 += int(np.count_nonzero(vals == 2))
            c3 += int(np.count_nonzero(vals == 3))
            c4 += int(np.count_nonzero(vals == 4))

        denom = c1 + 2 * c2
        if denom <= 0 or c1 <= 0:
            return 0.50, 0.75, 0.85
        Y = float(c1) / float(denom)
        d1 = 1.0 - 2.0 * Y * (float(c2) / float(c1)) if c1 > 0 else 0.50
        d2 = 2.0 - 3.0 * Y * (float(c3) / float(c2)) if c2 > 0 else 0.75
        d3 = 3.0 - 4.0 * Y * (float(c4) / float(c3)) if c3 > 0 else 0.85
        d1 = min(0.90, max(0.25, d1))
        d2 = min(0.92, max(0.35, d2))
        d3 = min(0.95, max(0.45, d3))
        return d1, d2, d3

    def predict_r2(
        self,
        *args,
        **kwargs,
    ) -> np.ndarray:
        """R2 Predictive Distribution: Hierarchical Absolute Discounting + Compositional Anchors.

        Mathematical Formulation:
          P_{R2}(b | c_k) = max(C_{c_k}(b) - d, 0) / n_k + (d * r_k / n_k) * P_{R2}(b | c_{k-1})
        where d = 0.5 (absolute discount), r_k = distinct observed symbols, n_k = total count.
        """
        particles = kwargs.get(
            "active_particles",
            kwargs.get("particles", args[0] if len(args) > 0 else []),
        )
        patterns = kwargs.get(
            "patterns",
            kwargs.get("knowledge_store", args[1] if len(args) > 1 else None),
        )
        context = kwargs.get(
            "context",
            args[2] if len(args) > 2 else b"",
        )
        if isinstance(context, str):
            context = context.encode("utf-8")
        elif not isinstance(context, (bytes, bytearray)):
            context = bytes(context)

        prompt_text = kwargs.get("prompt_text", "")
        discount = float(kwargs.get("discount", 0.5))
        store = kwargs.get("knowledge_store") or (patterns if hasattr(patterns, "get") else None)
        p0 = self.get_base_distribution()

        active_list: list[tuple[float, Any]] = []
        seen_ids: set[int] = set()

        # 1. Compositional prompt anchor matching across delimiter OR topic-anchored conditioning
        delim = b"\nAssistant: "
        if store is not None and prompt_text:
            if delim in context:
                delim_idx = context.rfind(delim)
                c_gen = context[delim_idx + len(delim):]
                words = [w.strip("?,.!;:\"'()") for w in prompt_text.split()]
                for word in words:
                    if len(word) < 3:
                        continue
                    w_bytes = word.encode("utf-8")
                    candidates = [
                        b" " + w_bytes + delim + c_gen,
                        w_bytes + b"?" + delim + c_gen,
                        w_bytes + b"." + delim + c_gen,
                        w_bytes + delim + c_gen,
                    ]
                    for cand in candidates:
                        cand_sub = cand[-32:] if len(cand) > 32 else cand
                        p = store.get_by_context(cand_sub)
                        if p is not None and getattr(p, "total", 0) > 0 and p.particle_id not in seen_ids:
                            seen_ids.add(p.particle_id)
                            active_list.append((float(len(cand_sub)) + 16.0, p))
            else:
                # Non-instruction real-time model: anchor generation to prompt topic words when context drifted
                stop_words = {"what", "when", "where", "which", "about", "tell", "explain", "define", "your", "whats", "does", "with", "from", "that", "this"}
                words = [
                    w.strip("?,.!;:\"'()")
                    for w in prompt_text.split()
                    if len(w.strip("?,.!;:\"'()")) >= 4 and w.strip("?,.!;:\"'()").lower() not in stop_words
                ]
                c_tail = context[-min(len(context), 12):] if context else b""
                ctx_lower = context.lower()
                for word in words:
                    if word.lower().encode("utf-8") in ctx_lower:
                        continue  # Topic word is already directly in the contiguous context
                    for w_var in (word.capitalize(), word.lower(), word):
                        w_bytes = w_var.encode("utf-8")
                        for tail_len in (min(len(c_tail), 8), min(len(c_tail), 4)):
                            if tail_len == 0:
                                continue
                            sub_tail = c_tail[-tail_len:]
                            cand = w_bytes + sub_tail if sub_tail.startswith(b" ") else (w_bytes + b" " + sub_tail)
                            cand_sub = cand[-32:] if len(cand) > 32 else cand
                            if len(cand_sub) >= 5:
                                p = store.get_by_context(cand_sub)
                                if p is not None and getattr(p, "total", 0) > 0 and p.particle_id not in seen_ids:
                                    seen_ids.add(p.particle_id)
                                    active_list.append((float(len(cand_sub)) + 4.0, p))

        # 2. Add contiguous suffix particles
        for p in particles:
            tot = getattr(p, "total", 0)
            pid = getattr(p, "particle_id", id(p))
            if tot > 0 and pid not in seen_ids:
                seen_ids.add(pid)
                ctx_len = float(len(getattr(p, "context", b"")))
                active_list.append((ctx_len, p))

        if not active_list:
            return p0.copy()

        # Sort by specificity (effective length) descending
        active_list.sort(key=lambda x: x[0], reverse=True)
        chain = [p for _, p in active_list[:16]]

        # Hierarchical backoff: shortest (least specific) to longest (most specific)
        # Uses Modified Kneser-Ney (multi-discount) smoothing on sparse non-zero entries
        d1, d2, d3 = self.calibrate_discounts(chain) if kwargs.get("adaptive_discount", True) else (0.50, 0.75, 0.85)
        ordered_chain = list(reversed(chain))
        curr = p0.copy()
        for p in ordered_chain:
            tot = float(getattr(p, "total", 0))
            if tot <= 0:
                continue
            raw_cnt = p.counts
            nz = np.flatnonzero(raw_cnt)
            if len(nz) == 0:
                continue
            vals = raw_cnt[nz].astype(np.float64)
            n1 = float(np.count_nonzero(vals == 1.0))
            n2 = float(np.count_nonzero(vals == 2.0))
            n3 = float(len(vals) - n1 - n2)
            disc = np.where(vals >= 3.0, d3, np.where(vals == 2.0, d2, d1))
            escape = (d1 * n1 + d2 * n2 + d3 * n3) / tot
            curr *= escape
            curr[nz] += (vals - disc) / tot

        # 3. 1-hop Relational Graph semantic prior (top active particle's strong neighbors)
        if store is not None and chain:
            top_p = chain[0]
            rels = getattr(top_p, "relationships", None)
            if rels:
                rel_prior = np.zeros(256, dtype=np.float64)
                w_sum = 0.0
                for target_id, w, _rtype in rels[:4]:
                    if w <= 0.05:
                        continue
                    nbr = store.get(target_id)
                    if nbr is not None and getattr(nbr, "total", 0) > 0:
                        nbr_nz = np.flatnonzero(nbr.counts)
                        if len(nbr_nz) > 0:
                            rel_prior[nbr_nz] += w * (nbr.counts[nbr_nz].astype(np.float64) / float(nbr.total))
                            w_sum += w
                if w_sum > 0.0:
                    rel_prior /= w_sum
                    curr = 0.92 * curr + 0.08 * rel_prior

        # 4. PatternDiscovery bridge (lightweight boost when recurring multi-byte pattern matches)
        pd = kwargs.get("pattern_discovery")
        if pd is not None and context and hasattr(pd, "_next_counts"):
            for plen in range(min(len(context), getattr(pd, "max_len", 8)), 1, -1):
                pat = context[-plen:]
                nxt = pd._next_counts.get(pat)
                if nxt:
                    tot_pat = sum(nxt.values())
                    if tot_pat >= getattr(pd, "min_count", 3):
                        pat_prior = np.zeros(256, dtype=np.float64)
                        for b_idx, cnt_val in nxt.items():
                            pat_prior[b_idx] = float(cnt_val) / float(tot_pat)
                        curr = 0.95 * curr + 0.05 * pat_prior
                        break

        curr = np.maximum(curr, 1e-12)
        return curr / curr.sum()

    def predict(
        self,
        *args,
        **kwargs,
    ) -> np.ndarray:
        """Blend predictions using R2 hierarchical escape or legacy R1 blend."""
        method = kwargs.get("method", "r2")
        if method == "r2":
            return self.predict_r2(*args, **kwargs)

        # --- Legacy R1 Blend (for benchmark ablation) ---
        particles = kwargs.get(
            "active_particles",
            kwargs.get("particles", args[0] if len(args) > 0 else []),
        )
        patterns = kwargs.get(
            "patterns",
            kwargs.get("knowledge_store", args[1] if len(args) > 1 else None),
        )
        context = kwargs.get(
            "context",
            args[2] if len(args) > 2 else b"",
        )
        if isinstance(context, str):
            context = context.encode("utf-8")
        elif not isinstance(context, (bytes, bytearray)):
            context = bytes(context)

        base_dist = self.get_base_distribution()

        # --- particle probs (weighted average) -------------------------
        if particles:
            # Filter to particles that have observed transitions
            informative = [p for p in particles if getattr(p, "total", 0) > 0]
            if not informative:
                informative = list(particles)

            scores: list[float] = []
            for p in informative:
                u = float(getattr(p, "utility", 0.0))
                tot = float(getattr(p, "total", 0))
                ctx_len = float(len(getattr(p, "context", b"")))
                score = u + math.log(1.0 + tot) + 0.5 * ctx_len
                scores.append(score)

            utilities = np.array(scores, dtype=np.float64)
            utilities -= utilities.max()
            weights: np.ndarray = np.exp(utilities)
            weights /= weights.sum()

            particle_probs: np.ndarray = np.zeros(256, dtype=np.float64)
            for w, p in zip(weights, informative):
                dist = self._particle_distribution(p)
                particle_probs += w * dist

            # Relational spreading across graph edges
            store = kwargs.get("knowledge_store") or (patterns if hasattr(patterns, "get") else None)
            if store is not None and hasattr(store, "get"):
                rel_probs = np.zeros(256, dtype=np.float64)
                rel_weight_sum = 0.0
                for p in informative[:4]:
                    rels = getattr(p, "relationships", [])
                    for rel in rels[:4]:
                        target_id = rel[0] if isinstance(rel, (tuple, list)) else getattr(rel, "target_id", None)
                        weight = float(rel[1] if isinstance(rel, (tuple, list)) else getattr(rel, "weight", 0.0))
                        if target_id is not None and weight > 0:
                            target_p = store.get(target_id)
                            if target_p is not None and getattr(target_p, "total", 0) > 0:
                                rel_probs += weight * self._particle_distribution(target_p)
                                rel_weight_sum += weight
                if rel_weight_sum > 0:
                    rel_probs /= rel_weight_sum
                    particle_probs = 0.85 * particle_probs + 0.15 * rel_probs
        else:
            particle_probs = base_dist.copy()

        # --- pattern probs --------------------------------------------
        pattern_prob: np.ndarray = base_dist.copy()
        pattern_found = False
        if patterns is not None:
            max_check = min(len(context), getattr(patterns, "max_len", 8))
            for length in range(max_check, 0, -1):
                sub_ctx: bytes = bytes(context[-length:])
                probs_from_pattern = self._pattern_distribution(patterns, sub_ctx)
                if probs_from_pattern is not None:
                    pattern_prob = probs_from_pattern
                    pattern_found = True
                    break

        # --- hierarchical blend with base unigram prior ---------------
        if pattern_found:
            final: np.ndarray = 0.85 * particle_probs + 0.10 * pattern_prob + 0.05 * base_dist
        else:
            final = 0.95 * particle_probs + 0.05 * base_dist

        # Numerical floor + renormalise
        final = np.maximum(final, 1e-12)
        final /= final.sum()
        return final


    # ------------------------------------------------------------------
    # Loss metrics
    # ------------------------------------------------------------------

    def log_loss(self, distribution: np.ndarray, actual_byte: int) -> float:
        """Return ``-log2(distribution[actual_byte])`` in bits.

        Parameters
        ----------
        distribution:
            A ``(256,)`` probability array (should sum to ~1).
        actual_byte:
            The byte that was actually observed.

        Returns
        -------
        float
            Cross-entropy contribution in bits.
        """
        prob: float = float(distribution[actual_byte])
        prob = max(prob, 1e-10)
        return -math.log2(prob)

    def bits_per_byte(self, model, data: bytes) -> float:
        """Compute average bits/byte over *data* (frozen — no learning).

        The model's context is reset before evaluation.  For each byte
        in *data* the method obtains a prediction from the model, computes
        the log-loss for the actual byte, then feeds the byte to the model
        (observe-only, no weight updates).

        Parameters
        ----------
        model:
            An object exposing::

                model.reset()
                model.get_context() -> bytes
                model.get_active_particles() -> list
                model.pattern_discovery  -> PatternDiscovery
                model.observe(byte: int) -> None

        data:
            Byte sequence to evaluate.

        Returns
        -------
        float
            Average bits per byte over *data*.  Returns ``0.0`` for
            empty data.
        """
        if not data:
            return 0.0

        model.reset()
        total_bits: float = 0.0
        for byte in data:
            context: bytes = model.get_context()
            particles: list = model.get_active_particles()
            dist: np.ndarray = self.predict(particles, model.pattern_discovery, context)
            total_bits += self.log_loss(dist, byte)
            model.observe(byte)

        return total_bits / len(data)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _particle_distribution(self, particle) -> np.ndarray:
        """Return a Dirichlet-smoothed distribution from a single particle using the language prior."""
        base_dist = self.get_base_distribution()

        counts: np.ndarray | None = None
        if hasattr(particle, "counts"):
            counts = np.asarray(particle.counts, dtype=np.float64)
        elif hasattr(particle, "state") and hasattr(particle.state, "freq_counts"):
            counts = np.asarray(particle.state.freq_counts, dtype=np.float64)

        if counts is not None:
            if counts.sum() == 0:
                return base_dist.copy()
            # Dirichlet smoothing backed by the language empirical unigram prior:
            # Adds pseudocounts proportional to language unigrams rather than flat noise
            smoothed = counts + self.alpha * base_dist
            return smoothed / smoothed.sum()

        if hasattr(particle, "predict"):
            pred = particle.predict(alpha=self.alpha)
            return 0.95 * pred + 0.05 * base_dist

        return base_dist.copy()

    def _pattern_distribution(
        self, patterns: "PatternDiscovery", context: bytes
    ) -> np.ndarray | None:
        """Build a byte distribution from pattern data for *context*."""
        if hasattr(patterns, "_next_counts"):
            counts_dict = patterns._next_counts.get(context)
            if counts_dict:
                probs: np.ndarray = np.full(256, self.alpha, dtype=np.float64)
                for b, count in counts_dict.items():
                    probs[b] += count
                probs /= probs.sum()
                return probs
            return None

        if hasattr(patterns, "get_pattern_prob"):
            probs: np.ndarray = np.full(256, self.alpha, dtype=np.float64)
            found_any: bool = False
            for b in range(256):
                p = patterns.get_pattern_prob(context, b)
                if p is not None:
                    probs[b] = p
                    found_any = True

            if not found_any:
                return None

            probs = np.maximum(probs, 1e-10)
            probs /= probs.sum()
            return probs

        return None
