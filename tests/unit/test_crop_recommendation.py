"""
Unit and model tests for Phase 5: Crop Recommendation Classification & Inference.
"""

from pathlib import Path
import numpy as np
import pytest

from ml.configs.crop_rec_config import CROP_REC_ARTIFACTS_DIR
from ml.evaluation.classification_metrics import (
    build_classification_report_df,
    compute_classification_metrics,
)
from ml.inference.crop_recommender import CropRecommender


def test_classification_metrics_exact():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 1, 2])
    m = compute_classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(5 / 6, abs=1e-4)
    rep = build_classification_report_df(y_true, y_pred, ["a", "b", "c"])
    assert len(rep) == 3


def test_crop_recommender_missing_artifacts_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        CropRecommender(artifacts_dir=tmp_path)


def test_crop_recommender_top3_and_ood_warnings():
    if not (CROP_REC_ARTIFACTS_DIR / "model_config.json").exists():
        pytest.skip("Crop recommendation model artifacts not yet trained.")

    rec = CropRecommender(CROP_REC_ARTIFACTS_DIR)

    # 1. Typical Rice-friendly conditions (high N, humid, high rainfall)
    res_rice = rec.recommend(
        n=85, p=45, k=40, temperature=23.5, humidity=82.0, ph=6.5, rainfall=230.0,
        state="Punjab", season="Kharif"
    )
    assert len(res_rice.top_3_crops) == 3
    probs = [s.probability for s in res_rice.top_3_crops]
    assert probs == sorted(probs, reverse=True)
    assert res_rice.top_3_crops[0].crop == "rice"
    assert res_rice.top_3_crops[0].yield_model_supported is True
    assert res_rice.top_3_crops[0].engine_a_crop_name == "Rice"
    assert "Punjab" in res_rice.location_season_disclaimer
    assert res_rice.model_version == "v1.0.0"

    # 2. Out-of-distribution input check (rainfall=1000mm far exceeds training max ~298mm)
    res_ood = rec.recommend(
        n=200, p=45, k=40, temperature=25.0, humidity=80.0, ph=6.5, rainfall=1000.0
    )
    assert "N" in res_ood.out_of_range_features
    assert "rainfall" in res_ood.out_of_range_features
    assert len(res_ood.uncertainty_warnings) >= 2

    # 3. Invalid inputs rejected
    with pytest.raises(ValueError):
        rec.recommend(n=-5, p=40, k=40, temperature=25, humidity=80, ph=6.5, rainfall=100)
    with pytest.raises(ValueError):
        rec.recommend(n=50, p=40, k=40, temperature=25, humidity=110, ph=6.5, rainfall=100)
    with pytest.raises(ValueError):
        rec.recommend(n=50, p=40, k=40, temperature=25, humidity=80, ph=15.0, rainfall=100)
