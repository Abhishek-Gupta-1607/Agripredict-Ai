"""
Hybrid Farm Advisory Service for AgriPredict AI (Phase 7).

Combines:
  1. Engine A Yield Prediction + Phase 6 SHAP explanation
  2. Engine B Crop Recommendation (optional when NPK/climate provided)
  3. Deterministic YAML Rule-Based Agronomy Engine
  4. FAISS RAG Document Retrieval (PAU Kharif & Rabi verified manuals)
  5. Provider-Independent LLM Advisory Assistant
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from advisory.prompts.advisory_prompts import build_advisory_prompt, build_rag_qa_prompt
from advisory.rag.llm_provider import BaseLLMProvider, get_llm_provider
from advisory.retrieval.retriever import AgriculturalRetriever
from advisory.retrieval.vector_store import DEFAULT_INDEX_DIR
from advisory.rules.rule_engine import AgronomyRuleEngine, FarmAdvisoryInput
from ml.explainability.shap_explainer import explain_prediction
from ml.inference.crop_recommender import CropRecommender
from ml.inference.yield_predictor import YieldPredictor


class HybridFarmAdvisoryService:
    """Orchestrates ML + Rules + RAG + LLM into grounded farm guidance."""

    def __init__(
        self,
        rule_engine: Optional[AgronomyRuleEngine] = None,
        retriever: Optional[AgriculturalRetriever] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        yield_predictor: Optional[YieldPredictor] = None,
        crop_recommender: Optional[CropRecommender] = None,
    ) -> None:
        self.rule_engine = rule_engine or AgronomyRuleEngine()
        self.retriever = retriever or (
            AgriculturalRetriever(DEFAULT_INDEX_DIR)
            if (DEFAULT_INDEX_DIR / "agronomy.faiss").exists()
            else None
        )
        self.llm_provider = llm_provider or get_llm_provider()
        self.yield_predictor = yield_predictor
        self.crop_recommender = crop_recommender

    def _lazy_yield_predictor(self) -> Optional[YieldPredictor]:
        if self.yield_predictor is None:
            try:
                self.yield_predictor = YieldPredictor()
            except FileNotFoundError:
                return None
        return self.yield_predictor

    def _lazy_crop_recommender(self) -> Optional[CropRecommender]:
        if self.crop_recommender is None:
            try:
                self.crop_recommender = CropRecommender()
            except FileNotFoundError:
                return None
        return self.crop_recommender

    def generate_advisory(
        self,
        farm_input: FarmAdvisoryInput,
        farmer_profile: Optional[Dict[str, Any]] = None,
        include_yield_prediction: bool = True,
        include_crop_recommendation: bool = False,
        prediction_year: int = 2020,
        rag_top_k: int = 4,
    ) -> Dict[str, Any]:
        """Generate a complete, source-cited hybrid farm advisory."""
        # 1. Rule-Based Agronomy Engine
        rule_output = self.rule_engine.evaluate(farm_input)

        # 2. Engine A Yield Prediction + SHAP (when crop is supported)
        yield_dict: Optional[Dict[str, Any]] = None
        shap_dict: Optional[Dict[str, Any]] = None
        if include_yield_prediction:
            yp = self._lazy_yield_predictor()
            if yp is not None:
                try:
                    y_res = yp.predict(
                        state=farm_input.state,
                        district=farm_input.district,
                        crop=farm_input.crop,
                        season=farm_input.season,
                        area_hectares=farm_input.area_hectares,
                        prediction_year=prediction_year,
                    )
                    yield_dict = asdict(y_res)
                    shap_dict = explain_prediction(
                        {
                            "state": farm_input.state,
                            "district": farm_input.district,
                            "crop": farm_input.crop,
                            "season": farm_input.season,
                            "area_hectares": farm_input.area_hectares,
                            "prediction_year": prediction_year,
                        }
                    )
                except ValueError:
                    yield_dict = None

        # 3. Engine B Crop Recommendation (if soil NPK + weather values available)
        rec_dict: Optional[Dict[str, Any]] = None
        if include_crop_recommendation and all(
            v is not None
            for v in [
                farm_input.soil_n_kg_ha,
                farm_input.soil_p_kg_ha,
                farm_input.soil_k_kg_ha,
                farm_input.temp_max_c,
                farm_input.humidity_pct,
                farm_input.soil_ph,
                farm_input.rainfall_mm_7d,
            ]
        ):
            cr = self._lazy_crop_recommender()
            if cr is not None:
                rec_res = cr.recommend(
                    n=float(farm_input.soil_n_kg_ha),  # type: ignore[arg-type]
                    p=float(farm_input.soil_p_kg_ha),  # type: ignore[arg-type]
                    k=float(farm_input.soil_k_kg_ha),  # type: ignore[arg-type]
                    temperature=float(farm_input.temp_max_c),  # type: ignore[arg-type]
                    humidity=float(farm_input.humidity_pct),  # type: ignore[arg-type]
                    ph=float(farm_input.soil_ph),  # type: ignore[arg-type]
                    rainfall=float(farm_input.rainfall_mm_7d),  # type: ignore[arg-type]
                    state=farm_input.state,
                    season=farm_input.season,
                )
                rec_dict = {
                    "top_3_crops": [asdict(c) for c in rec_res.top_3_crops],
                    "confidence_status": rec_res.confidence_status,
                    "uncertainty_warnings": rec_res.uncertainty_warnings,
                    "location_season_disclaimer": rec_res.location_season_disclaimer,
                }

        # 4. RAG Document Retrieval
        rag_docs: List[Dict[str, Any]] = []
        if self.retriever is not None:
            stage_part = f" {farm_input.growth_stage}" if farm_input.growth_stage else ""
            query = (
                f"{farm_input.crop} {farm_input.season}{stage_part} "
                f"fertilizer irrigation soil management {farm_input.state}"
            )
            rag_docs = self.retriever.retrieve(
                query=query,
                top_k=rag_top_k,
                crop=farm_input.crop,
                season=farm_input.season,
            )

        # 5. Structured LLM / Grounded Synthesis
        context = {
            "farmer_profile": farmer_profile or {},
            "farm": {
                "state": farm_input.state,
                "district": farm_input.district,
                "crop": farm_input.crop,
                "season": farm_input.season,
                "area_hectares": farm_input.area_hectares,
                "growth_stage": farm_input.growth_stage,
            },
            "soil": {
                "n_status": farm_input.soil_n_status,
                "p_status": farm_input.soil_p_status,
                "k_status": farm_input.soil_k_status,
                "ph": farm_input.soil_ph,
                "ec_ds_m": farm_input.soil_ec_ds_m,
                "soil_test_verified": farm_input.soil_test_verified,
            },
            "weather": {
                "source_type": farm_input.weather_source_type,
                "temp_max_c": farm_input.temp_max_c,
                "temp_min_c": farm_input.temp_min_c,
                "rainfall_mm_24h": farm_input.rainfall_mm_24h,
                "rainfall_mm_7d": farm_input.rainfall_mm_7d,
                "humidity_pct": farm_input.humidity_pct,
            },
            "yield_prediction": yield_dict,
            "shap_explanation": shap_dict,
            "crop_recommendation": rec_dict,
            "rule_engine_output": {
                "triggered_count": rule_output["triggered_count"],
                "by_category": rule_output["by_category"],
                "triggered_rules": [asdict(r) for r in rule_output["triggered_rules"]],
            },
            "rag_documents": rag_docs,
        }
        prompt = build_advisory_prompt(context)
        structured_advisory = self.llm_provider.generate_structured_advisory(context, prompt)

        return {
            "advisory": structured_advisory,
            "rules_triggered": rule_output["by_category"],
            "yield_prediction": yield_dict,
            "shap_explanation": shap_dict,
            "crop_recommendation": rec_dict,
            "rag_citations": [
                {
                    "document_id": d["document_id"],
                    "document_title": d["document_title"],
                    "source_institution": d["source_institution"],
                    "page_number": d["page_number"],
                    "crop": d["crop"],
                    "topic": d["topic"],
                    "similarity_score": d["similarity_score"],
                    "excerpt": d["text"][:300],
                }
                for d in rag_docs
            ],
        }

    def answer_farmer_question(
        self,
        question: str,
        crop: Optional[str] = None,
        season: Optional[str] = None,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """Answer an agricultural question strictly from indexed PAU/verified documents."""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        chunks: List[Dict[str, Any]] = []
        if self.retriever is not None:
            chunks = self.retriever.retrieve(
                query=question, top_k=top_k, crop=crop, season=season
            )

        prompt = build_rag_qa_prompt(question, chunks)
        result = self.llm_provider.answer_question(question, chunks, prompt)
        result["retrieved_chunks"] = [
            {
                "document_title": c["document_title"],
                "page_number": c["page_number"],
                "crop": c["crop"],
                "similarity_score": c["similarity_score"],
                "excerpt": c["text"][:280],
            }
            for c in chunks
        ]
        return result
