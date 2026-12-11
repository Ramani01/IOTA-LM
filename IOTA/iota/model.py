"""IOTA-LM Model — Full model interface wiring all subsystems together.

This module provides the IOTAModel class, which integrates the core particle
engine, memory, language processing, learning, and energy subsystems into a
single coherent model interface for training, evaluation, and generation.
"""

from __future__ import annotations

import hashlib
import math
import struct

import time
from typing import Any, Optional

import numpy as np

# Core engine
from iota.core.particle import InformationParticle
from iota.core.transformation import TransformationEngine
from iota.core.interaction import InteractionManager
from iota.core.computation import ComputationBudget

# Memory subsystem
from iota.memory.storage import KnowledgeStore
from iota.memory.relationships import RelationshipGraph
from iota.memory.consolidation import ConsolidationEngine

# Language subsystem
from iota.language.byte_stream import ByteStream
from iota.language.pattern_discovery import PatternDiscovery
from iota.language.prediction import PredictionEngine
from iota.language.generation import GenerationEngine, UTF8FSM

# Learning subsystem
from iota.learning.local_learning import LocalLearningLaw
from iota.learning.credit_assignment import CreditAssignment
from iota.learning.utility import UtilityTracker

# Energy subsystem
from iota.energy.cost_model import CostModel
from iota.energy.operation_counter import OperationCounter

# Checkpoint management
from iota.checkpoint import CheckpointManager


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG: dict[str, Any] = {
    # Particle limits
    "max_particles": 4096,
    "max_context": 8,
    "max_relationships": 16,

    # Learning
    "learning_rate": 0.1,
    "utility_alpha": 1.0,
    "utility_beta": 0.01,
    "utility_gamma": 0.001,

    # Energy / budget
    "budget_per_byte": 32,
    "training_time_limit": 600,       # seconds
    "model_size_limit": 16_777_216,   # 16 MiB

    # Prediction
    "smoothing_alpha": 0.01,          # Lidstone/Laplace smoothing (calibrated for 256 bytes)
    "temperature": 0.7,

    # Consolidation
    "consolidation_interval": 1000,   # bytes between consolidation passes
    "min_utility_threshold": 0.01,

    # Misc
    "seed": 42,
}


class IOTAModel:
    """Unified IOTA language model.

    Wires together KnowledgeStore, TransformationEngine, PredictionEngine,
    LocalLearningLaw, PatternDiscovery, CostModel, and OperationCounter
    into a single model that supports training, evaluation, and generation.
    """

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        """Create an uninitialised model; call ``initialize`` before use."""
        self.config: dict[str, Any] = {}
        self._initialized: bool = False
        self._frozen: bool = False
        self._training_step: int = 0
        self._rng: np.random.Generator = np.random.default_rng(42)

        # Subsystems — created in initialize()
        self._knowledge_store: Optional[KnowledgeStore] = None
        self._transformation_engine: Optional[TransformationEngine] = None
        self._interaction_manager: Optional[InteractionManager] = None
        self._computation_budget: Optional[ComputationBudget] = None
        self._relationship_graph: Optional[RelationshipGraph] = None
        self._consolidation_engine: Optional[ConsolidationEngine] = None
        self._byte_stream: Optional[ByteStream] = None
        self._pattern_discovery: Optional[PatternDiscovery] = None
        self._prediction_engine: Optional[PredictionEngine] = None
        self._generation_engine: Optional[GenerationEngine] = None
        self._learning_law: Optional[LocalLearningLaw] = None
        self._credit_assignment: Optional[CreditAssignment] = None
        self._utility_tracker: Optional[UtilityTracker] = None
        self._cost_model: Optional[CostModel] = None
        self._operation_counter: Optional[OperationCounter] = None
        self._checkpoint_manager: Optional[CheckpointManager] = None

        # Context ring buffer
        self._context_buffer: bytearray = bytearray()
        self._max_context: int = 8
        self._bytes_processed: int = 0

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def initialize(self, config: dict[str, Any] | None = None) -> None:
        """Initialise (or reinitialise) all subsystems from *config*.

        Parameters
        ----------
        config : dict, optional
            Configuration dictionary.  Missing keys fall back to defaults.
        """
        self.config = {**_DEFAULT_CONFIG, **(config or {})}
        cfg = self.config

        self._rng = np.random.default_rng(cfg["seed"])
        self._max_context = cfg["max_context"]
        self._context_buffer = bytearray()
        self._bytes_processed = 0
        self._training_step = 0
        self._frozen = False

        # --- Memory ---
        self._knowledge_store = KnowledgeStore(
            max_particles=cfg["max_particles"],
            max_relationships=cfg["max_relationships"],
        )
        self._relationship_graph = RelationshipGraph(
            max_relationships=cfg["max_relationships"],
        )
        self._consolidation_engine = ConsolidationEngine(
            min_utility=cfg.get("min_utility_threshold", 0.01),
        )

        # --- Core ---
        self._computation_budget = ComputationBudget(
            budget_per_byte=cfg["budget_per_byte"],
        )
        self._interaction_manager = InteractionManager(
            max_relationships=cfg["max_relationships"],
        )
        self._transformation_engine = TransformationEngine(
            knowledge_store=self._knowledge_store,
            relationship_graph=self._relationship_graph,
            computation_budget=self._computation_budget,
            interaction_manager=self._interaction_manager,
            max_context=self._max_context,
            learning_rate=cfg["learning_rate"],
            budget_per_byte=cfg.get("budget_per_byte", 64),
        )

        # --- Language ---
        self._byte_stream = ByteStream()
        self._pattern_discovery = PatternDiscovery(
            max_patterns=cfg.get("max_patterns", cfg["max_particles"]),
        )
        self._prediction_engine = PredictionEngine(
            smoothing_alpha=cfg["smoothing_alpha"],
        )
        self._generation_engine = GenerationEngine(
            prediction_engine=self._prediction_engine,
        )

        # --- Learning ---
        self._learning_law = LocalLearningLaw(
            alpha=cfg["utility_alpha"],
            beta=cfg["utility_beta"],
            gamma=cfg["utility_gamma"],
            learning_rate=cfg["learning_rate"],
        )
        self._credit_assignment = CreditAssignment()
        self._utility_tracker = UtilityTracker()

        # --- Energy ---
        self._cost_model = CostModel(
            lambda_ops=cfg.get("lambda_ops", 0.001),
            mu_access=cfg.get("mu_access", 0.001),
            nu_storage=cfg.get("nu_storage", 0.0001),
        )
        self._operation_counter = OperationCounter()

        # --- Checkpoint ---
        self._checkpoint_manager = CheckpointManager()

        self._initialized = True

    def predict(
        self,
        context: bytes | None = None,
        prompt_text: str = "",
        method: str = "r2",
    ) -> np.ndarray:
        """Return P(next_byte) as a length-256 float64 array using R2 hierarchical backoff or legacy R1.

        Parameters
        ----------
        context : bytes, optional
            If given, used as context override. Otherwise the internal
            context buffer is used.
        prompt_text : str, optional
            Original user prompt string for compositional anchor matching.
        method : str, optional
            "r2" for hierarchical absolute discounting, "r1" for legacy Lidstone blend.

        Returns
        -------
        np.ndarray
            Normalised probability distribution over 256 byte values.
        """
        self._check_initialized()

        ctx = bytes(self._context_buffer) if context is None else context

        # Activate matching particles
        assert self._transformation_engine is not None
        assert self._prediction_engine is not None
        assert self._knowledge_store is not None
        assert self._operation_counter is not None

        self._operation_counter.count("predict_call")

        active_particles = self._transformation_engine.activate(ctx)

        # Build prediction from activated particles
        distribution = self._prediction_engine.predict(
            active_particles=active_particles,
            knowledge_store=self._knowledge_store,
            context=ctx,
            prompt_text=prompt_text,
            method=method,
            pattern_discovery=self._pattern_discovery,
        )

        return distribution

    def observe(self, byte: int) -> None:
        """Feed one observed byte into the context buffer.

        Parameters
        ----------
        byte : int
            Byte value in ``[0, 255]``.
        """
        self._check_initialized()

        if not (0 <= byte <= 255):
            raise ValueError(f"byte must be 0-255, got {byte}")

        self._context_buffer.append(byte)
        # Keep only the most recent max_context bytes
        if len(self._context_buffer) > self._max_context:
            self._context_buffer = self._context_buffer[-self._max_context:]

        self._bytes_processed += 1

        # Feed byte into subsystems
        assert self._transformation_engine is not None
        assert self._pattern_discovery is not None
        assert self._operation_counter is not None

        self._operation_counter.count("observe_call")
        self._transformation_engine.observe(byte)

        if self._prediction_engine is not None:
            self._prediction_engine.observe_byte(byte)

        # Pattern discovery (not during frozen eval)
        if not self._frozen:
            self._pattern_discovery.observe(byte)

    def update(self, target: int, trace: dict[str, Any] | None = None) -> None:
        """Update model from observed target byte.

        Learning is skipped when the model is frozen (evaluation mode).

        Parameters
        ----------
        target : int
            The actual observed byte value.
        trace : dict, optional
            Additional trace information (e.g. prediction distribution).
        """
        self._check_initialized()

        if self._frozen:
            return  # No learning during frozen evaluation

        if not (0 <= target <= 255):
            raise ValueError(f"target must be 0-255, got {target}")

        trace = trace or {}

        assert self._transformation_engine is not None
        assert self._learning_law is not None
        assert self._knowledge_store is not None
        assert self._consolidation_engine is not None
        assert self._operation_counter is not None

        self._operation_counter.count("update_call")

        # Apply local learning to activated particles
        prediction = trace.get("prediction", None)
        if prediction is not None:
            self._learning_law.update(
                knowledge_store=self._knowledge_store,
                target=target,
                prediction=prediction,
                active_ids=trace.get("active_ids", []),
            )

        # Apply transformation engine learning
        self._transformation_engine.learn(target)

        # Periodic consolidation
        self._training_step += 1
        consolidation_interval = self.config.get("consolidation_interval", 1000)
        if self._training_step % consolidation_interval == 0:
            self._consolidation_engine.consolidate(self._knowledge_store)

    def train_on_byte(self, byte: int) -> float:
        """Full predict-before-observe-and-update cycle on a single byte.

        Parameters
        ----------
        byte : int
            The target byte value (0..255).

        Returns
        -------
        float
            Prediction cross-entropy loss in bits (-log2(P(byte))).
        """
        self._check_initialized()
        pred = self.predict()
        prob = max(float(pred[byte]), 1e-12)
        loss = -math.log2(prob)

        active_particles = self._transformation_engine.activate(bytes(self._context_buffer))
        active_ids = [p.particle_id for p in active_particles]
        trace = {
            "prediction": pred,
            "active_ids": active_ids,
        }

        self.observe(byte)
        if not self._frozen:
            self.update(byte, trace)
            if self._cost_model is not None:
                self._cost_model.record_step(
                    loss_bits=loss,
                    ops=len(active_particles) + 1,
                    accesses=len(active_particles) * 2 + 1,
                    storage_bytes=self._knowledge_store.total_bytes(),
                )

        return loss

    @property
    def store(self) -> KnowledgeStore:
        """Access underlying KnowledgeStore."""
        assert self._knowledge_store is not None
        return self._knowledge_store


    def reset_context(self) -> None:
        """Clear the transient context buffer without affecting learned state."""
        self._check_initialized()
        self._context_buffer = bytearray()
        assert self._transformation_engine is not None
        self._transformation_engine.reset_context()

    def save(self, path: str) -> None:
        """Save a full model checkpoint to *path*.

        Parameters
        ----------
        path : str
            File path for the checkpoint.
        """
        self._check_initialized()
        assert self._checkpoint_manager is not None
        assert self._knowledge_store is not None

        state = self._gather_state()
        self._checkpoint_manager.save(
            path=path,
            state=state,
            config=self.config,
            training_step=self._training_step,
        )

    def load(self, path: str) -> None:
        """Load a model checkpoint from *path*.

        Parameters
        ----------
        path : str
            File path of the checkpoint.
        """
        if self._checkpoint_manager is None:
            self._checkpoint_manager = CheckpointManager()

        data = self._checkpoint_manager.load(path)
        config = data.get("config", _DEFAULT_CONFIG)
        self.initialize(config)
        self._restore_state(data.get("state", {}))
        self._training_step = data.get("training_step", 0)
        if self._prediction_engine is not None and self._knowledge_store is not None:
            self._prediction_engine.update_unigrams_from_store(self._knowledge_store)

    def generate(
        self,
        prompt: bytes,
        budget: int,
        seed: int = 42,
        temperature: float | None = None,
        top_k: int = 40,
        top_p: float = 0.85,
        allow_control: bool = False,
        prompt_text: str = "",
        method: str = "r2",
    ) -> bytes:
        """Generate *budget* continuation bytes from *prompt* with UTF-8 FSM constraints.

        Parameters
        ----------
        prompt : bytes
            Prompt bytes to condition on.
        budget : int
            Number of bytes to generate.
        seed : int
            Random seed for reproducible sampling.
        temperature : float, optional
            Sampling temperature override.
        top_k : int
            Top-k vocabulary filtering to prevent tail noise.
        top_p : float
            Nucleus probability threshold.
        allow_control : bool
            Whether to permit non-printable ASCII control characters.
        prompt_text : str
            Optional raw user prompt string for compositional anchor matching.
        method : str
            Prediction method ("r2" or "r1").

        Returns
        -------
        bytes
            Generated continuation bytes guaranteed to form valid UTF-8.
        """
        self._check_initialized()
        self._frozen = True  # No learning during generation

        rng = np.random.default_rng(seed)
        self.reset_context()

        # Feed prompt
        for b in prompt:
            self.observe(b)

        # Generate
        generated = bytearray()
        fsm_state = 0
        temp = self.config.get("temperature", 0.7) if temperature is None else temperature

        for _ in range(budget):
            probs = self.predict(prompt_text=prompt_text, method=method)

            mask = UTF8FSM.get_mask(fsm_state, allow_control=allow_control)
            masked_probs = probs * mask
            m_sum = masked_probs.sum()
            if m_sum < 1e-12:
                masked_probs = probs
                m_sum = masked_probs.sum()
            if m_sum > 0:
                masked_probs /= m_sum

            if temp <= 0.05:
                next_byte = int(np.argmax(masked_probs))
            else:
                sorted_indices = np.argsort(masked_probs)[::-1]
                sorted_probs = masked_probs[sorted_indices]

                # Nucleus filtering
                if 0.0 < top_p < 1.0:
                    cum_probs = np.cumsum(sorted_probs)
                    cutoff_idx = int(np.searchsorted(cum_probs, top_p))
                    cutoff_idx = max(1, min(cutoff_idx + 1, len(sorted_indices)))
                    sorted_indices = sorted_indices[:cutoff_idx]
                    sorted_probs = sorted_probs[:cutoff_idx]

                # Top-k filtering
                if 0 < top_k < len(sorted_indices):
                    sorted_indices = sorted_indices[:top_k]
                    sorted_probs = sorted_probs[:top_k]

                # Temperature scaling
                log_p = np.log(np.maximum(sorted_probs, 1e-30)) / max(temp, 1e-4)
                log_p -= log_p.max()
                scaled_p = np.exp(log_p)
                scaled_p /= scaled_p.sum()

                next_byte = int(rng.choice(sorted_indices, p=scaled_p))

            generated.append(next_byte)
            self.observe(next_byte)
            fsm_state = UTF8FSM.next_state(fsm_state, next_byte)

        # Strip unclosed trailing multibyte sequences
        while fsm_state != 0 and len(generated) > 0:
            generated.pop()
            st = 0
            for b in generated:
                st = UTF8FSM.next_state(st, b)
            fsm_state = st

        self._frozen = False
        return bytes(generated)

    # ------------------------------------------------------------------
    # Freeze control (for evaluation)
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """Freeze the model: no learning or structural changes."""
        self._frozen = True
        if self._transformation_engine is not None:
            self._transformation_engine.freeze()

    def unfreeze(self) -> None:
        """Unfreeze the model: re-enable learning."""
        self._frozen = False
        if self._transformation_engine is not None:
            self._transformation_engine.unfreeze()


    @property
    def is_frozen(self) -> bool:
        """Whether the model is currently frozen."""
        return self._frozen

    @property
    def training_step(self) -> int:
        """Current training step counter."""
        return self._training_step

    @property
    def bytes_processed(self) -> int:
        """Total bytes observed so far."""
        return self._bytes_processed

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_initialized(self) -> None:
        """Raise if the model hasn't been initialised."""
        if not self._initialized:
            raise RuntimeError("Model not initialized — call initialize() first.")

    def _gather_state(self) -> dict[str, Any]:
        """Gather serialisable state from all subsystems."""
        state: dict[str, Any] = {
            "bytes_processed": self._bytes_processed,
            "context_buffer": bytes(self._context_buffer),
        }

        # Knowledge store
        assert self._knowledge_store is not None
        state["knowledge_store"] = self._knowledge_store.to_dict()

        # Transformation engine transient state
        assert self._transformation_engine is not None
        state["transformation_engine"] = self._transformation_engine.to_dict()

        # Pattern discovery
        assert self._pattern_discovery is not None
        state["pattern_discovery"] = self._pattern_discovery.to_dict()

        return state

    def _restore_state(self, state: dict[str, Any]) -> None:
        """Restore subsystem state from a deserialised dict."""
        self._bytes_processed = state.get("bytes_processed", 0)
        ctx = state.get("context_buffer", b"")
        self._context_buffer = bytearray(ctx)

        assert self._knowledge_store is not None
        if "knowledge_store" in state:
            self._knowledge_store.from_dict(state["knowledge_store"])

        assert self._transformation_engine is not None
        if "transformation_engine" in state:
            self._transformation_engine.from_dict(state["transformation_engine"])

        assert self._pattern_discovery is not None
        if "pattern_discovery" in state:
            self._pattern_discovery.from_dict(state["pattern_discovery"])

    def __repr__(self) -> str:
        status = "initialized" if self._initialized else "uninitialized"
        frozen = ", frozen" if self._frozen else ""
        return (
            f"IOTAModel({status}{frozen}, "
            f"step={self._training_step}, "
            f"bytes={self._bytes_processed})"
        )
