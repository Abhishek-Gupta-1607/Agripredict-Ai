"""
Data Preprocessing Module for AgriPredict AI.

Implements train/val/test splitting (time-based for yield regression, stratified
for crop classification) and Scikit-learn Preprocessing Pipelines fit strictly
on training data to prevent data leakage.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from ml.configs.preprocessing_config import (
    ARTIFACTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RecommendationPreprocessingConfig,
    YieldPreprocessingConfig,
)
from ml.preprocessing.data_cleaning import (
    clean_crop_production,
    clean_crop_recommendation,
)
from ml.preprocessing.data_validation import (
    validate_crop_production_df,
    validate_crop_recommendation_df,
    validate_weather_df,
)


@dataclass
class YieldSplitData:
    """Container for time-split Yield Regression datasets."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


@dataclass
class RecommendationSplitData:
    """Container for stratified Crop Recommendation datasets."""

    train: pd.DataFrame
    test: pd.DataFrame


def split_yield_data_by_time(
    df: pd.DataFrame, config: YieldPreprocessingConfig | None = None
) -> YieldSplitData:
    """
    Perform chronological time-based split on cleaned yield dataset.

    Train: start_year <= train_end_year (default 2015)
    Val:   train_end_year < start_year <= val_end_year (default 2016-2017)
    Test:  start_year > val_end_year (default 2018-2019)
    """
    cfg = config or YieldPreprocessingConfig()
    train_df = df[df["start_year"] <= cfg.train_end_year].copy().reset_index(drop=True)
    val_df = (
        df[
            (df["start_year"] > cfg.train_end_year)
            & (df["start_year"] <= cfg.val_end_year)
        ]
        .copy()
        .reset_index(drop=True)
    )
    test_df = df[df["start_year"] > cfg.val_end_year].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "Time-based split produced an empty partition: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    return YieldSplitData(train=train_df, val=val_df, test=test_df)


def build_yield_preprocessor(
    config: YieldPreprocessingConfig | None = None,
) -> ColumnTransformer:
    """
    Build Scikit-learn ColumnTransformer for Engine A (Yield Regression).

    - Numerical pipeline: median imputation + StandardScaler
    - Categorical pipeline: most-frequent imputation + OneHotEncoder(handle_unknown='ignore')
    """
    cfg = config or YieldPreprocessingConfig()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(cfg.numerical_features)),
            ("cat", categorical_pipeline, list(cfg.categorical_features)),
        ],
        remainder="drop",
    )


def split_recommendation_data_stratified(
    df: pd.DataFrame, config: RecommendationPreprocessingConfig | None = None
) -> RecommendationSplitData:
    """Perform stratified train/test split on cleaned Crop Recommendation data."""
    cfg = config or RecommendationPreprocessingConfig()
    train_df, test_df = train_test_split(
        df,
        test_size=cfg.test_size,
        stratify=df[cfg.target_column],
        random_state=cfg.random_state,
    )
    return RecommendationSplitData(
        train=train_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )


def build_recommendation_preprocessor(
    config: RecommendationPreprocessingConfig | None = None,
) -> ColumnTransformer:
    """
    Build Scikit-learn ColumnTransformer for Engine B (Crop Recommendation).

    - Numerical pipeline: median imputation + StandardScaler
    """
    cfg = config or RecommendationPreprocessingConfig()
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_pipeline, list(cfg.feature_columns))],
        remainder="drop",
    )


def run_full_preprocessing(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict:
    """
    Execute end-to-end Phase 2 preprocessing for all datasets.

    1. Validate raw datasets (without mutating raw files).
    2. Clean Crop Production (Engine A) & Crop Recommendation (Engine B).
    3. Split chronologically (Engine A) and stratified (Engine B).
    4. Fit Scikit-learn preprocessing pipelines STRICTLY on training splits.
    5. Save processed splits, fitted pipelines (.joblib), and audit metadata JSON.
    """
    yield_cfg = YieldPreprocessingConfig()
    rec_cfg = RecommendationPreprocessingConfig()

    yield_out_dir = processed_dir / "yield"
    rec_out_dir = processed_dir / "recommendation"
    yield_out_dir.mkdir(parents=True, exist_ok=True)
    rec_out_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # --- Load Raw Data ---
    df_cp_raw = pd.read_csv(raw_dir / yield_cfg.raw_filename)
    df_cr_raw = pd.read_csv(raw_dir / rec_cfg.raw_filename)
    df_wt_raw = pd.read_csv(raw_dir / "weather" / "nasa_power_daily.csv")

    # --- Validate Raw Data ---
    val_cp = validate_crop_production_df(df_cp_raw)
    val_cr = validate_crop_recommendation_df(df_cr_raw, rec_cfg)
    val_wt = validate_weather_df(df_wt_raw)

    if not (val_cp.is_valid and val_cr.is_valid and val_wt.is_valid):
        raise RuntimeError("Raw dataset validation encountered critical ERRORs.")

    # --- Engine A: Clean, Split, Fit Preprocessor on Train Only ---
    df_cp_clean, audit_cp = clean_crop_production(df_cp_raw, yield_cfg)
    yield_splits = split_yield_data_by_time(df_cp_clean, yield_cfg)

    feature_cols_a = list(yield_cfg.numerical_features) + list(
        yield_cfg.categorical_features
    )
    X_train_a = yield_splits.train[feature_cols_a]
    X_val_a = yield_splits.val[feature_cols_a]
    X_test_a = yield_splits.test[feature_cols_a]

    yield_preprocessor = build_yield_preprocessor(yield_cfg)
    X_train_a_t = yield_preprocessor.fit_transform(X_train_a)
    X_val_a_t = yield_preprocessor.transform(X_val_a)
    X_test_a_t = yield_preprocessor.transform(X_test_a)

    # Save Engine A cleaned splits & fitted pipeline
    df_cp_clean.to_csv(yield_out_dir / "crop_production_cleaned.csv", index=False)
    yield_splits.train.to_csv(yield_out_dir / "train.csv", index=False)
    yield_splits.val.to_csv(yield_out_dir / "val.csv", index=False)
    yield_splits.test.to_csv(yield_out_dir / "test.csv", index=False)
    joblib.dump(yield_preprocessor, artifacts_dir / "yield_preprocessor.joblib")

    # --- Engine B: Clean, Split, Fit Preprocessor & LabelEncoder on Train Only ---
    df_cr_clean, audit_cr = clean_crop_recommendation(df_cr_raw, rec_cfg)
    rec_splits = split_recommendation_data_stratified(df_cr_clean, rec_cfg)

    X_train_b = rec_splits.train[list(rec_cfg.feature_columns)]
    X_test_b = rec_splits.test[list(rec_cfg.feature_columns)]

    rec_preprocessor = build_recommendation_preprocessor(rec_cfg)
    X_train_b_t = rec_preprocessor.fit_transform(X_train_b)
    X_test_b_t = rec_preprocessor.transform(X_test_b)

    label_encoder = LabelEncoder()
    y_train_b = label_encoder.fit_transform(rec_splits.train[rec_cfg.target_column])
    y_test_b = label_encoder.transform(rec_splits.test[rec_cfg.target_column])

    # Save Engine B cleaned splits, scaled splits, & fitted artifacts
    df_cr_clean.to_csv(rec_out_dir / "crop_recommendation_cleaned.csv", index=False)
    rec_splits.train.to_csv(rec_out_dir / "train.csv", index=False)
    rec_splits.test.to_csv(rec_out_dir / "test.csv", index=False)

    train_scaled_df = pd.DataFrame(X_train_b_t, columns=list(rec_cfg.feature_columns))
    train_scaled_df["label_encoded"] = y_train_b
    train_scaled_df["label"] = rec_splits.train[rec_cfg.target_column].values
    train_scaled_df.to_csv(rec_out_dir / "train_scaled.csv", index=False)

    test_scaled_df = pd.DataFrame(X_test_b_t, columns=list(rec_cfg.feature_columns))
    test_scaled_df["label_encoded"] = y_test_b
    test_scaled_df["label"] = rec_splits.test[rec_cfg.target_column].values
    test_scaled_df.to_csv(rec_out_dir / "test_scaled.csv", index=False)

    joblib.dump(rec_preprocessor, artifacts_dir / "crop_rec_preprocessor.joblib")
    joblib.dump(label_encoder, artifacts_dir / "crop_rec_label_encoder.joblib")

    # --- Save Full Metadata & Audit Report ---
    metadata = {
        "validation": {
            "crop_production": val_cp.to_dict(),
            "crop_recommendation": val_cr.to_dict(),
            "weather": val_wt.to_dict(),
        },
        "cleaning_audit": {
            "crop_production": audit_cp.to_dict(),
            "crop_recommendation": audit_cr.to_dict(),
        },
        "engine_a_yield": {
            "target_crops": sorted(df_cp_clean["crop"].unique().tolist()),
            "total_cleaned_rows": int(len(df_cp_clean)),
            "train_rows": int(len(yield_splits.train)),
            "val_rows": int(len(yield_splits.val)),
            "test_rows": int(len(yield_splits.test)),
            "train_year_range": [
                int(yield_splits.train["start_year"].min()),
                int(yield_splits.train["start_year"].max()),
            ],
            "val_year_range": [
                int(yield_splits.val["start_year"].min()),
                int(yield_splits.val["start_year"].max()),
            ],
            "test_year_range": [
                int(yield_splits.test["start_year"].min()),
                int(yield_splits.test["start_year"].max()),
            ],
            "transformed_feature_count": int(X_train_a_t.shape[1]),
            "val_transformed_shape": list(X_val_a_t.shape),
            "test_transformed_shape": list(X_test_a_t.shape),
        },
        "engine_b_recommendation": {
            "classes": label_encoder.classes_.tolist(),
            "num_classes": int(len(label_encoder.classes_)),
            "total_cleaned_rows": int(len(df_cr_clean)),
            "train_rows": int(len(rec_splits.train)),
            "test_rows": int(len(rec_splits.test)),
            "transformed_feature_count": int(X_train_b_t.shape[1]),
        },
    }

    with open(artifacts_dir / "preprocessing_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata
