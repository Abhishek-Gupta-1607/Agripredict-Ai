"""
Unit tests for Phase 11: ReportLab PDF Generation.
"""

from pathlib import Path
import pymupdf

from backend.app.services.report_service import generate_prediction_pdf_bytes


def test_pdf_report_contains_all_required_sections(tmp_path: Path):
    pdf_bytes = generate_prediction_pdf_bytes(
        {
            "prediction_id": "TEST-PRED-123",
            "model_version": "v1.0.0",
            "prediction_date": "2026-11-28 03:00 UTC",
            "farmer_name": "Harpreet Singh",
            "farm_name": "Ludhiana Plot",
            "irrigation_type": "Tubewell",
            "state": "Punjab",
            "district": "Ludhiana",
            "crop": "Wheat",
            "season": "Rabi",
            "area_hectares": 5.0,
            "predicted_yield_t_ha": 5.23,
            "estimated_production_tonnes": 26.15,
            "prediction_interval_t_ha": [4.75, 5.71],
            "regional_crop_average_t_ha": 4.83,
            "national_crop_average_t_ha": 2.23,
            "soil": {"n_status": "low", "p_status": "medium", "k_status": "medium", "ph": 7.4, "lab_verified": True},
            "weather": {"data_nature": "manual", "temp_c": 27.0, "humidity_pct": 52.0, "rainfall_mm_24h": 0.0},
            "weather_alerts": [{"alert_type": "HEAT_STRESS", "severity": "high", "message": "Max temp 36C exceeds 35C."}],
            "crop_recommendation_top3": [{"rank": 1, "crop": "rice", "confidence_pct": 98.5, "yield_model_supported": True}],
            "shap_top_3": [{"explanation": "Recent 3-Year Average Yield increased prediction by 1.52 t/ha."}],
            "advisory": {
                "situation_summary": "Wheat Rabi in Ludhiana.",
                "recommended_action": ["Apply split urea with first irrigation."],
                "supporting_source": ["PAU Package of Practices Rabi 2025-26 (p. 10)"],
            },
        }
    )

    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500

    # Parse generated PDF with PyMuPDF to verify real rendered text
    pdf_path = tmp_path / "test_report.pdf"
    pdf_path.write_bytes(pdf_bytes)
    doc = pymupdf.open(pdf_path)
    full_text = "\n".join(page.get_text("text") for page in doc)
    doc.close()

    for expected in [
        "AgriPredict AI",
        "Harpreet Singh",
        "Ludhiana, Punjab",
        "5.23 tonnes/hectare",
        "26.15 tonnes",
        "HEAT_STRESS",
        "PAU Package of Practices Rabi 2025-26",
        "Limitations & Disclaimer",
    ]:
        assert expected in full_text


def test_pdf_report_handles_minimal_missing_fields():
    pdf_bytes = generate_prediction_pdf_bytes({"prediction_id": "MINIMAL-1"})
    assert pdf_bytes.startswith(b"%PDF")
