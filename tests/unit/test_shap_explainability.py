"""
Unit tests for Phase 6: SHAP Model Explainability.
"""

import numpy as np
import pytest

from ml.configs.yield_model_config import YIELD_ARTIFACTS_DIR
from ml.explainability.shap_explainer import (
    SHAP_MODEL_DISCLAIMER,
    _group_feature_name,
    explain_prediction,
)


def test_group_feature_name_mapping():
    assert _group_feature_name("num__prev_year_yield") == "prev_year_yield"
    assert _group_feature_name("cat__crop_season_Wheat__Rabi") == "crop_season"
    assert _group_feature_name("cat__crop_Wheat") == "crop"
    assert _group_feature_name("cat__state_crop_Punjab__Wheat") == "state_crop"
    assert _group_feature_name("cat__state_Punjab") == "state"


def test_explain_prediction_returns_top3_and_additivity():
    if not (YIELD_ARTIFACTS_DIR / "global_yield_model.joblib").exists():
        pytest.skip("Yield model artifacts not yet trained.")

    res = explain_prediction(
        {
            "state": "Punjab",
            "district": "Ludhiana",
            "crop": "Wheat",
            "season": "Rabi",
            "area_hectares": 4.0,
            "prediction_year": 2020,
        }
    )

    assert res["predicted_yield_t_ha"] > 2.0
    assert len(res["top_3_contributors"]) == 3
    assert res["disclaimer"] == SHAP_MODEL_DISCLAIMER

    # Verify each top-3 item has required explanation fields & valid direction
    for item in res["top_3_contributors"]:
        assert item["direction"] in {"increased", "reduced"}
        assert isinstance(item["explanation"], str) and len(item["explanation"]) > 10

    # Verify SHAP additivity: baseline + sum(all grouped shap_values) ≈ predicted_yield
    total_shap = sum(c["shap_value"] for c in res["all_contributions"])
    reconstructed = res["baseline_yield_t_ha"] + total_shap
    assert reconstructed == pytest.approx(res["predicted_yield_t_ha"], abs=0.05)


def test_explain_prediction_invalid_inputs():
    with pytest.raises(ValueError):
        explain_prediction(
            {
                "state": "Punjab",
                "district": "Ludhiana",
                "crop": "Wheat",
                "season": "Rabi",
                "area_hectares": 0.0,
            }
        )
    with pytest.raises(TypeError):
        explain_prediction(["not", "valid"])  # type: ignore[arg-type]
