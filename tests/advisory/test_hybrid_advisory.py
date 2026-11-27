"""
Phase 7 Tests: Rule-Based Agronomy Engine, PyMuPDF + FAISS RAG, and Hybrid Advisory.
"""

from pathlib import Path
import pytest

from advisory.rag.document_processor import DEFAULT_DOCS_DIR, load_all_agricultural_chunks
from advisory.rag.advisory_service import HybridFarmAdvisoryService
from advisory.rag.llm_provider import GroundedDeterministicProvider
from advisory.retrieval.retriever import AgriculturalRetriever
from advisory.retrieval.vector_store import DEFAULT_INDEX_DIR
from advisory.rules.rule_engine import AgronomyRuleEngine, FarmAdvisoryInput


def test_rule_engine_ph_safety_no_blind_gypsum_or_lime():
    engine = AgronomyRuleEngine()

    # Alkaline soil (pH 9.0) must warn NOT to apply gypsum solely from pH
    res_alk = engine.evaluate(
        FarmAdvisoryInput(
            state="Punjab",
            district="Ludhiana",
            crop="Wheat",
            season="Rabi",
            area_hectares=2.0,
            soil_ph=9.0,
        )
    )
    soil_recs = " ".join(r["recommendation"] for r in res_alk["by_category"].get("soil_assessment", []))
    assert "Do NOT apply gypsum based solely on pH" in soil_recs

    # Acidic soil (pH 5.0) must warn NOT to apply lime solely from pH
    res_acid = engine.evaluate(
        FarmAdvisoryInput(
            state="Assam",
            district="Kamrup",
            crop="Rice",
            season="Kharif",
            area_hectares=1.5,
            soil_ph=5.0,
        )
    )
    soil_recs_acid = " ".join(r["recommendation"] for r in res_acid["by_category"].get("soil_assessment", []))
    assert "Do NOT apply agricultural lime based on pH alone" in soil_recs_acid


def test_rule_engine_missing_soil_and_weather_alerts():
    engine = AgronomyRuleEngine()
    res = engine.evaluate(
        FarmAdvisoryInput(
            state="Punjab",
            district="Ludhiana",
            crop="Wheat",
            season="Rabi",
            area_hectares=3.0,
            growth_stage="Crown Root Initiation",
            temp_max_c=37.0,
            rainfall_mm_24h=60.0,
            humidity_pct=88.0,
        )
    )
    cats = res["by_category"]
    assert "soil_assessment" in cats  # missing soil test flagged
    assert "weather_risks" in cats
    wx_ids = {r["rule_id"] for r in cats["weather_risks"]}
    assert "WX_HEAT_STRESS_WHEAT_014" in wx_ids
    assert "WX_HEAVY_RAIN_016" in wx_ids
    assert "WX_HIGH_HUMIDITY_DISEASE_019" in wx_ids


def test_pau_pdf_extraction_and_faiss_retrieval():
    if not (DEFAULT_INDEX_DIR / "agronomy.faiss").exists():
        pytest.skip("FAISS index not yet built.")

    retriever = AgriculturalRetriever(DEFAULT_INDEX_DIR)
    hits = retriever.retrieve(
        "wheat fertilizer urea irrigation kiaras",
        top_k=4,
        crop="Wheat",
        season="Rabi",
    )
    assert len(hits) >= 1
    assert hits[0]["source_institution"] == "Punjab Agricultural University (PAU), Ludhiana"
    assert hits[0]["page_number"] >= 1

    # Irrelevant / non-agricultural gibberish query should return empty or refuse cleanly
    no_hits = retriever.retrieve("zxqvblorp quantum spaceship propulsion", top_k=3, min_score=0.45)
    assert no_hits == []


def test_hybrid_advisory_end_to_end_and_insufficient_evidence():
    if not (DEFAULT_INDEX_DIR / "agronomy.faiss").exists():
        pytest.skip("FAISS index not yet built.")

    service = HybridFarmAdvisoryService(
        llm_provider=GroundedDeterministicProvider()
    )

    out = service.generate_advisory(
        FarmAdvisoryInput(
            state="Punjab",
            district="Ludhiana",
            crop="Wheat",
            season="Rabi",
            area_hectares=4.0,
            growth_stage="Vegetative",
            soil_n_status="low",
            soil_ph=7.4,
            temp_max_c=24.0,
        )
    )
    adv = out["advisory"]
    assert "situation_summary" in adv
    assert "recommended_action" in adv
    assert len(adv["supporting_source"]) >= 1
    assert len(out["rag_citations"]) >= 1
    assert out["yield_prediction"] is not None
    assert out["shap_explanation"] is not None

    # Q&A with off-topic or gibberish queries must explicitly refuse rather than return random pages
    for off_topic in [
        "zxqvblorp quantum spaceship propulsion",
        "can you reverse a linked list for me",
        "what is the capital of France",
    ]:
        qa_empty = service.answer_farmer_question(
            off_topic, crop="Wheat", season="Rabi", top_k=2
        )
        assert qa_empty["evidence_status"] == "INSUFFICIENT_EVIDENCE"
        assert "unavailable" in qa_empty["answer"].lower()

    qa_wheat = service.answer_farmer_question(
        "How should urea be applied in wheat at first and second irrigation?",
        crop="Wheat",
        season="Rabi",
    )
    assert qa_wheat["evidence_status"] == "GROUNDED_IN_RETRIEVED_DOCUMENTS"
    assert len(qa_wheat["sources"]) >= 1
