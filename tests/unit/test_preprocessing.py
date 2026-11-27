"""
Unit tests for Phase 2: Data Validation, Cleaning, and Preprocessing Pipelines.
"""

import numpy as np
import pandas as pd
import pytest

from ml.preprocessing.data_cleaning import (
    clean_crop_production,
    clean_crop_recommendation,
    compute_yield_safely,
    parse_start_year,
)
from ml.preprocessing.data_preprocessing import (
    build_recommendation_preprocessor,
    build_yield_preprocessor,
    split_recommendation_data_stratified,
    split_yield_data_by_time,
)
from ml.preprocessing.data_validation import (
    validate_crop_production_df,
    validate_crop_recommendation_df,
    validate_weather_df,
)


def _sample_raw_crop_production() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Valid Wheat row
            {
                "State": "Punjab",
                "District": "LUDHIANA",
                "Crop": "Wheat",
                "Year": "2014-15",
                "Season": "Rabi",
                "Area": 100.0,
                "Area Units": "Hectare",
                "Production": 450.0,
                "Production Units": "Tonnes",
                "Yield": 4.5,
            },
            # Exact duplicate of row 0 (should be removed)
            {
                "State": "Punjab",
                "District": "LUDHIANA",
                "Crop": "Wheat",
                "Year": "2014-15",
                "Season": "Rabi",
                "Area": 100.0,
                "Area Units": "Hectare",
                "Production": 450.0,
                "Production Units": "Tonnes",
                "Yield": 4.5,
            },
            # Masked NaN Production with Yield == 0.0 (must be dropped)
            {
                "State": "Haryana",
                "District": "KARNAL",
                "Crop": "Wheat",
                "Year": "2015-16",
                "Season": "Rabi",
                "Area": 200.0,
                "Area Units": "Hectare",
                "Production": np.nan,
                "Production Units": "Tonnes",
                "Yield": 0.0,
            },
            # Cotton in Bales (must be converted by 0.17 to Tonnes)
            {
                "State": "Gujarat",
                "District": "RAJKOT",
                "Crop": "Cotton(lint)",
                "Year": "2016-17",
                "Season": "Kharif",
                "Area": 100.0,
                "Area Units": "Hectare",
                "Production": 200.0,
                "Production Units": "Bales",
                "Yield": 2.0,
            },
            # Extreme outlier Maize > 20 t/ha (must be removed)
            {
                "State": "Bihar",
                "District": "PATNA",
                "Crop": "Maize",
                "Year": "2017-18",
                "Season": "Kharif",
                "Area": 1.0,
                "Area Units": "Hectare",
                "Production": 500.0,
                "Production Units": "Tonnes",
                "Yield": 500.0,
            },
            # Truncated district 'S' in Punjab (must be dropped)
            {
                "State": "Punjab",
                "District": "S",
                "Crop": "Rice",
                "Year": "2018-19",
                "Season": "Kharif",
                "Area": 50.0,
                "Area Units": "Hectare",
                "Production": 150.0,
                "Production Units": "Tonnes",
                "Yield": 3.0,
            },
            # Incomplete year 2020-21 (must be excluded)
            {
                "State": "Uttarakhand",
                "District": "DEHRADUN",
                "Crop": "Rice",
                "Year": "2020-21",
                "Season": "Kharif",
                "Area": 50.0,
                "Area Units": "Hectare",
                "Production": 120.0,
                "Production Units": "Tonnes",
                "Yield": 2.4,
            },
            # Valid Mustard row with spacing fix in 2018-19 (Test split)
            {
                "State": "Laddakh",
                "District": "LEH",
                "Crop": "Rapeseed &Mustard",
                "Year": "2018-19",
                "Season": "Rabi",
                "Area": 10.0,
                "Area Units": "Hectare",
                "Production": 12.0,
                "Production Units": "Tonnes",
                "Yield": 1.2,
            },
        ]
    )


def test_compute_yield_safely_handles_zero_and_negative_area():
    prod = pd.Series([100.0, 50.0, 40.0])
    area = pd.Series([25.0, 0.0, -5.0])
    y = compute_yield_safely(prod, area)
    assert y.iloc[0] == pytest.approx(4.0)
    assert pd.isna(y.iloc[1])
    assert pd.isna(y.iloc[2])


def test_parse_start_year():
    years = pd.Series(["2001-02", "1997-98", "bad"])
    parsed = parse_start_year(years)
    assert parsed.iloc[0] == 2001
    assert parsed.iloc[1] == 1997
    assert pd.isna(parsed.iloc[2])


def test_clean_crop_production_rules():
    raw = _sample_raw_crop_production()
    val_report = validate_crop_production_df(raw)
    assert val_report.is_valid

    cleaned, audit = clean_crop_production(raw)
    # Remaining should be: Wheat (Punjab), Cotton (Gujarat), Mustard (Ladakh) -> 3 rows
    assert len(cleaned) == 3
    assert set(cleaned["crop"]) == {"Wheat", "Cotton", "Mustard"}

    cotton_row = cleaned[cleaned["crop"] == "Cotton"].iloc[0]
    # 200 bales * 0.17 = 34 tonnes / 100 ha = 0.34 t/ha
    assert cotton_row["production_tonnes"] == pytest.approx(34.0)
    assert cotton_row["yield_tonnes_per_hectare"] == pytest.approx(0.34)

    mustard_row = cleaned[cleaned["crop"] == "Mustard"].iloc[0]
    assert mustard_row["state"] == "Ladakh"
    assert len(audit.steps) > 0


def test_time_split_and_preprocessor_no_leakage():
    raw = _sample_raw_crop_production()
    cleaned, _ = clean_crop_production(raw)
    splits = split_yield_data_by_time(cleaned)

    assert splits.train["start_year"].max() <= 2015
    assert (splits.val["start_year"] >= 2016).all() and (splits.val["start_year"] <= 2017).all()
    assert (splits.test["start_year"] >= 2018).all()

    prep = build_yield_preprocessor()
    cols = ["area_hectares", "start_year", "state", "district", "crop", "season"]
    X_train_t = prep.fit_transform(splits.train[cols])
    # Unseen category in test ('Ladakh', 'Mustard') must not crash thanks to handle_unknown='ignore'
    X_test_t = prep.transform(splits.test[cols])

    assert X_train_t.shape[0] == len(splits.train)
    assert X_test_t.shape[0] == len(splits.test)
    assert X_train_t.shape[1] == X_test_t.shape[1]


def test_crop_recommendation_validation_cleaning_and_split():
    df = pd.DataFrame(
        [
            {"N": 90, "P": 40, "K": 40, "temperature": 22.0, "humidity": 80.0, "ph": 6.5, "rainfall": 200.0, "label": "Rice"},
            {"N": 92, "P": 42, "K": 38, "temperature": 23.0, "humidity": 82.0, "ph": 6.4, "rainfall": 210.0, "label": "rice"},
            {"N": 88, "P": 38, "K": 41, "temperature": 21.5, "humidity": 79.0, "ph": 6.6, "rainfall": 195.0, "label": "rice"},
            {"N": 85, "P": 41, "K": 39, "temperature": 22.5, "humidity": 81.0, "ph": 6.3, "rainfall": 205.0, "label": "rice"},
            {"N": 87, "P": 39, "K": 42, "temperature": 22.1, "humidity": 80.5, "ph": 6.5, "rainfall": 198.0, "label": "rice"},
            {"N": 20, "P": 65, "K": 80, "temperature": 19.0, "humidity": 18.0, "ph": 7.3, "rainfall": 80.0, "label": "chickpea"},
            {"N": 22, "P": 67, "K": 78, "temperature": 18.5, "humidity": 17.5, "ph": 7.2, "rainfall": 78.0, "label": "chickpea"},
            {"N": 24, "P": 68, "K": 82, "temperature": 19.2, "humidity": 19.0, "ph": 7.4, "rainfall": 82.0, "label": "chickpea"},
            {"N": 19, "P": 66, "K": 79, "temperature": 18.8, "humidity": 18.2, "ph": 7.1, "rainfall": 75.0, "label": "chickpea"},
            {"N": 21, "P": 64, "K": 81, "temperature": 19.4, "humidity": 17.8, "ph": 7.5, "rainfall": 84.0, "label": "chickpea"},
        ]
    )
    report = validate_crop_recommendation_df(df)
    assert report.is_valid

    cleaned, _ = clean_crop_recommendation(df)
    assert set(cleaned["label"]) == {"rice", "chickpea"}

    splits = split_recommendation_data_stratified(cleaned)
    assert len(splits.train) == 8
    assert len(splits.test) == 2
    assert set(splits.test["label"]) == {"rice", "chickpea"}

    prep = build_recommendation_preprocessor()
    feat_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    X_tr = prep.fit_transform(splits.train[feat_cols])
    X_te = prep.transform(splits.test[feat_cols])
    assert X_tr.shape == (8, 7)
    assert X_te.shape == (2, 7)
    # Scaled train mean should be ~0.0 (never polluted by test)
    assert np.allclose(X_tr.mean(axis=0), 0.0, atol=1e-9)


def test_weather_validation_flags_temperature_inversion():
    df = pd.DataFrame(
        [
            {
                "date": "2020-01-01",
                "T2M": 15.0,
                "T2M_MAX": 10.0,
                "T2M_MIN": 20.0,  # T2M_MIN > T2M_MAX -> invalid!
                "PRECTOTCORR": 0.0,
                "RH2M": 50.0,
                "state": "Punjab",
                "district": "Ludhiana",
                "latitude": 30.9,
                "longitude": 75.85,
            }
        ]
    )
    report = validate_weather_df(df)
    assert not report.is_valid
