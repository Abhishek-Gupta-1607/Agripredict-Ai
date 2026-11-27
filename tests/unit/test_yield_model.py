"""
Unit and model tests for Phase 4: Crop Yield Prediction Model & Inference.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from ml.configs.yield_model_config import YIELD_ARTIFACTS_DIR
from ml.evaluation.regression_metrics import (
    compute_regression_metrics,
    compute_safe_mape,
    compute_wape,
    evaluate_by_group,
)
from ml.inference.yield_predictor import YieldPredictor


def test_regression_metrics_exactness():
    y_true = np.array([2.0, 4.0, 6.0])
    y_pred = np.array([2.0, 3.0, 7.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert m["rmse"] == pytest.approx(np.sqrt(2.0 / 3.0), abs=1e-4)
    assert m["wape_pct"] == pytest.approx((2.0 / 12.0) * 100.0, abs=0.05)


def test_safe_mape_ignores_tiny_targets():
    y_true = np.array([0.0, 0.01, 2.0, 4.0])
    y_pred = np.array([0.5, 0.5, 2.2, 3.6])
    res = compute_safe_mape(y_true, y_pred, min_target=0.1)
    assert res["mape_coverage_pct"] == pytest.approx(50.0)
    # Only (0.2/2.0=10% and 0.4/4.0=10%) -> 10.0%
    assert res["mape_pct"] == pytest.approx(10.0)


def test_wape_all_zero_targets_returns_nan():
    assert np.isnan(compute_wape(np.array([0.0, 0.0]), np.array([1.0, 2.0])))


def test_evaluate_by_group():
    df = pd.DataFrame(
        {
            "crop": ["Wheat", "Wheat", "Rice", "Rice"],
            "yield_tonnes_per_hectare": [4.0, 5.0, 2.0, 3.0],
        }
    )
    preds = np.array([4.1, 4.9, 2.2, 2.8])
    out = evaluate_by_group(df, "yield_tonnes_per_hectare", preds, "crop")
    assert len(out) == 2
    assert set(out["crop"]) == {"Wheat", "Rice"}


def test_yield_predictor_missing_artifacts_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        YieldPredictor(artifacts_dir=tmp_path)


def test_yield_predictor_inference_and_validation():
    if not (YIELD_ARTIFACTS_DIR / "model_config.json").exists():
        pytest.skip("Yield model artifacts not yet trained.")

    predictor = YieldPredictor(YIELD_ARTIFACTS_DIR)

    # 1. Valid Wheat prediction in Punjab Ludhiana
    res = predictor.predict(
        state="Punjab",
        district="Ludhiana",
        crop="Wheat",
        season="Rabi",
        area_hectares=5.0,
        prediction_year=2020,
    )
    assert res.predicted_yield_t_ha > 2.0
    assert res.estimated_production_tonnes == pytest.approx(
        res.predicted_yield_t_ha * 5.0, rel=1e-3
    )
    assert res.model_version == "v1.0.0"
    assert len(res.historical_trend) > 0
    assert res.regional_crop_average_t_ha is not None
    assert len(res.limitations) >= 1

    # 2. Unseen district graceful fallback
    res_unseen = predictor.predict(
        state="Punjab",
        district="NonExistentDistrictXYZ",
        crop="Wheat",
        season="Rabi",
        area_hectares=2.0,
        prediction_year=2020,
    )
    assert res_unseen.predicted_yield_t_ha > 0.0

    # 3. Invalid inputs rejected
    with pytest.raises(ValueError):
        predictor.predict("Punjab", "Ludhiana", "Wheat", "Rabi", 0.0, 2020)
    with pytest.raises(ValueError):
        predictor.predict("Punjab", "Ludhiana", "InvalidCrop", "Rabi", 2.0, 2020)
