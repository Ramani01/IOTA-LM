"""Tests for IOTA-LM and IOTA-ALS advancements."""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from iota.model import IOTAModel
from iota.core.particle import InformationParticle
from iota.memory.storage import KnowledgeStore
from iota.memory.consolidation import ConsolidationEngine
from iota.language.prediction import PredictionEngine
from iota.language.pattern_discovery import PatternDiscovery
from iota.autonomous.deduplication import DeduplicationEngine
from iota.autonomous.extractor import SafeExtractor
from iota.autonomous.curiosity import CuriosityScorer
from chat import chat_turn_stream


def test_relationship_blending_and_discount_calibration():
    """Verify predict_r2 blends 1-hop relationships and calibrates discounts cleanly."""
    store = KnowledgeStore(max_particles=128)
    p_src = store.get_or_create(b"sun")
    p_src.update_counts(ord(" "))
    p_nbr = store.get_or_create(b"light")
    p_nbr.update_counts(ord("Z"))
    p_src.add_relationship(p_nbr.particle_id, weight=0.9, rtype=1)

    engine = PredictionEngine()
    d1, d2, d3 = engine.calibrate_discounts([p_src, p_nbr])
    assert 0.25 <= d1 <= 0.90
    assert 0.35 <= d2 <= 0.92
    assert 0.45 <= d3 <= 0.95

    pd = PatternDiscovery(min_count=2, max_len=4)
    for _ in range(3):
        for b in b"sun!":
            pd.observe(b)

    dist = engine.predict_r2(
        active_particles=[p_src],
        knowledge_store=store,
        context=b"sun",
        pattern_discovery=pd,
    )
    assert dist.shape == (256,)
    assert abs(float(np.sum(dist)) - 1.0) < 1e-6
    assert dist[ord("Z")] > 1.0 / 256.0
    assert dist[ord("!")] > 1.0 / 256.0


def test_gzip_checkpoint_and_store_roundtrip(tmp_path):
    """Verify transparent .json.gz compression for IOTAModel and KnowledgeStore."""
    model = IOTAModel()
    model.initialize({"max_context": 16, "max_particles": 512})
    for b in b"Entropy in information theory quantifies surprise.":
        model.train_on_byte(b)

    gz_ckpt = tmp_path / "model.json.gz"
    model.save(str(gz_ckpt))
    assert gz_ckpt.exists()

    loaded = IOTAModel()
    loaded.load(str(gz_ckpt))
    assert loaded.store.size() == model.store.size()
    assert loaded.store.total_bytes() > 0

    store_gz = tmp_path / "store.json.gz"
    model.store.save(str(store_gz))
    s2 = KnowledgeStore()
    s2.load(str(store_gz))
    assert s2.size() == model.store.size()


def test_heap_consolidation_and_rotating_cursor():
    """Verify heap-based eviction and rotating cursor pruning respect protected particles."""
    store = KnowledgeStore(max_particles=5)
    for i in range(10):
        p = store.get_or_create(f"ctx_{i}".encode("utf-8"))
        p.utility = float(i) * 0.001
    prot = store.get_or_create(b"\nAssistant: ")
    prot.utility = 0.0

    ce = ConsolidationEngine(min_utility=0.01)
    evicted = ce.consolidate(store)
    assert evicted > 0
    assert store.get_by_context(b"\nAssistant: ") is not None
    assert ce._scan_cursor >= 0


def test_deduplication_vectorized_and_persistent(tmp_path):
    """Verify vectorized MinHash deduplication and save/load state persistence."""
    d1 = DeduplicationEngine()
    assert d1.register_document("Quantum mechanics describes nature at atomic scales.", "doc1") is True
    assert d1.register_document("Quantum mechanics describes nature at atomic scales.", "doc2") is False

    state_file = tmp_path / "dedup_state.json"
    d1.save_state(str(state_file))

    d2 = DeduplicationEngine()
    d2.load_state(str(state_file))
    assert d2.register_document("Quantum mechanics describes nature at atomic scales.", "doc3") is False
    assert d2.register_document("Photosynthesis converts sunlight into chemical energy.", "doc4") is True


def test_link_extraction_and_curiosity_with_model():
    """Verify same-domain HTML link extraction and model-aware curiosity scoring."""
    ext = SafeExtractor()
    html_bytes = b'<a href="/docs/intro.html">Intro</a><a href="https://other.org/x">Ext</a>'
    links = ext.extract_links(html_bytes, "https://example.org/index.html")
    assert links == ["https://example.org/docs/intro.html"]

    m = IOTAModel()
    m.initialize({"max_context": 16, "max_particles": 256})
    for b in b"known topic alpha beta":
        m.train_on_byte(b)

    scorer = CuriosityScorer()
    res_novel = scorer.compute_priority("unfamiliar quantum chromodynamics tensor", model=m)
    res_known = scorer.compute_priority("known topic alpha beta", model=m)
    assert res_novel["novelty"] >= res_known["novelty"]


def test_streaming_utf8_generation():
    """Verify chat_turn_stream yields valid UTF-8 chunks incrementally without mutating store."""
    m = IOTAModel()
    m.initialize({"max_context": 16, "max_particles": 512})
    for b in b"Information theory is fun.\n":
        m.train_on_byte(b)

    before = m.store.size()
    chunks = list(chat_turn_stream(m, "Information", max_bytes=20, temperature=0.0))
    assert len(chunks) > 0
    assert "".join(chunks).encode("utf-8").decode("utf-8") == "".join(chunks)
    assert m.store.size() == before
