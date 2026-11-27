"""
Unit tests for Phase 3: Feature Engineering and Anti-Leakage Guarantees.
"""

import numpy as np
import pandas as pd
import pytest

from ml.feature_engineering.recommendation_features import (
    ENGINE_B_ALL_FEATURES,
    engineer_recommendation_features,
)
from ml.feature_engineering.weather_features import (
    aggregate_seasonal_weather,
    assign_agricultural_season_and_year,
)
from ml.feature_engineering.yield_features import (
    build_single_inference_yield_features,
    engineer_yield_features_splits,
)


def _sample_yield_splits():
    train = pd.DataFrame(
        [
            {"state": "Punjab", "district": "Ludhiana", "crop": "Wheat", "season": "Rabi", "start_year": 2013, "area_hectares": 100.0, "production_tonnes": 400.0, "yield_tonnes_per_hectare": 4.0},
            {"state": "Punjab", "district": "Ludhiana", "crop": "Wheat", "season": "Rabi", "start_year": 2014, "area_hectares": 100.0, "production_tonnes": 440.0, "yield_tonnes_per_hectare": 4.4},
            {"state": "Punjab", "district": "Ludhiana", "crop": "Wheat", "season": "Rabi", "start_year": 2015, "area_hectares": 100.0, "production_tonnes": 480.0, "yield_tonnes_per_hectare": 4.8},
        ]
    )
    val = pd.DataFrame(
        [
            {"state": "Punjab", "district": "Ludhiana", "crop": "Wheat", "season": "Rabi", "start_year": 2016, "area_hectares": 110.0, "production_tonnes": 550.0, "yield_tonnes_per_hectare": 5.0},
        ]
    )
    test = pd.DataFrame(
        [
            {"state": "Punjab", "district": "Ludhiana", "crop": "Wheat", "season": "Rabi", "start_year": 2018, "area_hectares": 120.0, "production_tonnes": 600.0, "yield_tonnes_per_hectare": 5.0},
        ]
    )
    return train, val, test


def test_yield_features_have_no_production_and_no_future_leakage():
    train, val, test = _sample_yield_splits()
    fe_tr, fe_va, fe_te = engineer_yield_features_splits(train, val, test)

    # 1. production_tonnes must NEVER be present
    assert "production_tonnes" not in fe_tr.columns
    assert "production_tonnes" not in fe_va.columns
    assert "production_tonnes" not in fe_te.columns

    # 2. Check exact causal values in train & val
    # 2013 has 0 prior years -> has_prev_year_yield == 0
    row_2013 = fe_tr[fe_tr["start_year"] == 2013].iloc[0]
    assert row_2013["has_prev_year_yield"] == 0
    assert row_2013["hist_years_observed"] == 0

    # 2015 should see mean of (2013, 2014) = (4.0 + 4.4) / 2 = 4.2 and prev=4.4
    row_2015 = fe_tr[fe_tr["start_year"] == 2015].iloc[0]
    assert row_2015["has_prev_year_yield"] == 1
    assert row_2015["prev_year_yield"] == pytest.approx(4.4)
    assert row_2015["hist_district_crop_season_mean"] == pytest.approx(4.2)

    # 3. Anti-leakage perturbation check: changing test (2018) yield to 999.0
    #    MUST NOT change ANY feature in train or val!
    test_corrupted = test.copy()
    test_corrupted["yield_tonnes_per_hectare"] = 999.0
    fe_tr2, fe_va2, _ = engineer_yield_features_splits(train, val, test_corrupted)
    pd.testing.assert_frame_equal(fe_tr, fe_tr2)
    pd.testing.assert_frame_equal(fe_va, fe_va2)


def test_single_inference_feature_builder():
    train, val, _ = _sample_yield_splits()
    ref = pd.concat([train, val], ignore_index=True)
    inf_df = build_single_inference_yield_features(
        state="Punjab",
        district="Ludhiana",
        crop="Wheat",
        season="Rabi",
        start_year=2017,
        area_hectares=100.0,
        historical_reference_df=ref,
    )
    assert inf_df["has_prev_year_yield"].iloc[0] == 1
    assert inf_df["prev_year_yield"].iloc[0] == pytest.approx(5.0)
    assert inf_df["hist_years_observed"].iloc[0] == 4
    assert inf_df["crop_season"].iloc[0] == "Wheat__Rabi"


def test_recommendation_feature_engineering():
    df = pd.DataFrame(
        [
            {"N": 0, "P": 40, "K": 40, "temperature": 25.0, "humidity": 80.0, "ph": 5.5, "rainfall": 200.0, "label": "rice"},
            {"N": 90, "P": 45, "K": 45, "temperature": 22.0, "humidity": 50.0, "ph": 7.8, "rainfall": 100.0, "label": "cotton"},
        ]
    )
    out = engineer_recommendation_features(df)
    for col in ENGINE_B_ALL_FEATURES:
        assert col in out.columns

    # N=0 smoothed division safety
    assert np.isfinite(out["n_to_p_ratio"].iloc[0])
    assert out["npk_total"].iloc[0] == 80
    assert out["ph_acidic_flag"].iloc[0] == 1
    assert out["ph_alkaline_flag"].iloc[1] == 1
    assert out["temp_humidity_index"].iloc[0] == pytest.approx(20.0)


def test_weather_seasonal_mapping_rabi_cross_year():
    df = pd.DataFrame(
        [
            {"date": "2015-11-15", "T2M": 20.0, "T2M_MAX": 28.0, "T2M_MIN": 12.0, "PRECTOTCORR": 0.0, "RH2M": 40.0, "state": "Punjab", "district": "Ludhiana"},
            {"date": "2016-02-15", "T2M": 15.0, "T2M_MAX": 22.0, "T2M_MIN": 8.0, "PRECTOTCORR": 10.0, "RH2M": 60.0, "state": "Punjab", "district": "Ludhiana"},
            {"date": "2016-07-15", "T2M": 32.0, "T2M_MAX": 41.0, "T2M_MIN": 26.0, "PRECTOTCORR": 25.0, "RH2M": 75.0, "state": "Punjab", "district": "Ludhiana"},
        ]
    )
    mapped = assign_agricultural_season_and_year(df)
    # Nov 2015 & Feb 2016 both belong to Rabi 2015 (2015-16 agricultural year)
    assert mapped.loc[0, "season"] == "Rabi"
    assert mapped.loc[0, "start_year"] == 2015
    assert mapped.loc[1, "season"] == "Rabi"
    assert mapped.loc[1, "start_year"] == 2015
    # Jul 2016 belongs to Kharif 2016
    assert mapped.loc[2, "season"] == "Kharif"
    assert mapped.loc[2, "start_year"] == 2016

    agg = aggregate_seasonal_weather(df)
    rabi_2015 = agg[(agg["season"] == "Rabi") & (agg["start_year"] == 2015)].iloc[0]
    assert rabi_2015["rainy_days"] == 1
    assert rabi_2015["seasonal_rainfall_mm"] == pytest.approx(10.0)
