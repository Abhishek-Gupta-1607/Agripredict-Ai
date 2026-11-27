"""
Generate a sample multi-section PDF report in `reports/pdf/` using real Engine A,
SHAP, Rule Engine, RAG, and Weather outputs.

Usage:
    python -m backend.app.services.generate_sample_report
"""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from advisory.rag.advisory_service import HybridFarmAdvisoryService
from advisory.rules.rule_engine import FarmAdvisoryInput
from backend.app.services.report_service import generate_prediction_pdf_bytes
from backend.app.services.weather_service import WeatherService
from ml.configs.yield_model_config import BASE_DIR
from ml.inference.crop_recommender import CropRecommender


def generate_sample_pdf(
    out_path: Path = BASE_DIR / "reports" / "pdf" / "sample_wheat_ludhiana_report.pdf",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    svc = HybridFarmAdvisoryService()
    wx_svc = WeatherService(api_key="")
    rec = CropRecommender()

    farm_in = FarmAdvisoryInput(
        state="Punjab",
        district="Ludhiana",
        crop="Wheat",
        season="Rabi",
        area_hectares=5.0,
        growth_stage="Crown Root Initiation",
        soil_n_status="low",
        soil_p_status="medium",
        soil_k_status="medium",
        soil_ph=7.4,
        soil_test_verified=True,
        temp_max_c=36.0,
        temp_min_c=17.0,
        humidity_pct=52.0,
        rainfall_mm_24h=0.0,
        weather_source_type="manual",
    )
    adv_out = svc.generate_advisory(farm_in, prediction_year=2020)
    obs = wx_svc.build_manual_observation(
        location_label="Ludhiana, Punjab",
        temp_c=27.0,
        temp_min_c=17.0,
        temp_max_c=36.0,
        humidity_pct=52.0,
        rainfall_mm_24h=0.0,
    )
    alerts = [asdict(a) for a in wx_svc.evaluate_weather_risks(obs, "Wheat")]
    rec_out = rec.recommend(
        n=85, p=45, k=40, temperature=24.0, humidity=82.0, ph=6.5, rainfall=220.0,
        state="Punjab", season="Kharif",
    )

    yp = adv_out["yield_prediction"]
    shap = adv_out["shap_explanation"]

    pdf_bytes = generate_prediction_pdf_bytes(
        {
            "prediction_id": "SAMPLE-2026-WHEAT-001",
            "model_version": yp["model_version"],
            "prediction_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "farmer_name": "Harpreet Singh (Sample Farmer)",
            "farm_name": "Ludhiana Demo Plot",
            "state": yp["state"],
            "district": yp["district"],
            "crop": yp["crop"],
            "season": yp["season"],
            "area_hectares": yp["area_hectares"],
            "irrigation_type": "Tubewell",
            "predicted_yield_t_ha": yp["predicted_yield_t_ha"],
            "estimated_production_tonnes": yp["estimated_production_tonnes"],
            "prediction_interval_t_ha": yp["prediction_interval_t_ha"],
            "regional_crop_average_t_ha": yp["regional_crop_average_t_ha"],
            "national_crop_average_t_ha": yp["national_crop_average_t_ha"],
            "soil": {
                "n_status": "low",
                "p_status": "medium",
                "k_status": "medium",
                "ph": 7.4,
                "lab_verified": True,
            },
            "weather": asdict(obs),
            "weather_alerts": alerts,
            "crop_recommendation_top3": [asdict(c) for c in rec_out.top_3_crops],
            "shap_top_3": shap["top_3_contributors"],
            "advisory": adv_out["advisory"],
            "rag_citations": adv_out["rag_citations"],
            "limitations": yp["limitations"] + [shap["disclaimer"]],
        }
    )
    out_path.write_bytes(pdf_bytes)
    return out_path


if __name__ == "__main__":
    p = generate_sample_pdf()
    print(f"Sample PDF report generated: {p} ({p.stat().st_size:,} bytes)")
