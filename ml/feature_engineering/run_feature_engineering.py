"""
CLI runner & pipeline orchestrator for Phase 3: Feature Engineering.

Fits feature preprocessors strictly on training data and saves engineered
datasets and metadata for Phase 4 (Yield Model) and Phase 5 (Crop Recommendation).

Usage:
    python -m ml.feature_engineering.run_feature_engineering
"""

import json
from pathlib import Path
from typing import Dict
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.configs.preprocessing_config import BASE_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from ml.feature_engineering.recommendation_features import (
    ENGINE_B_ALL_FEATURES,
    engineer_recommendation_features,
)
from ml.feature_engineering.weather_features import aggregate_seasonal_weather
from ml.feature_engineering.yield_features import (
    ENGINE_A_CATEGORICAL_FEATURES,
    ENGINE_A_NUMERIC_FEATURES,
    ENGINE_A_TARGET,
    engineer_yield_features_splits,
)


FEATURE_ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts" / "feature_engineering"


def build_engine_a_feature_preprocessor() -> ColumnTransformer:
    """Build Scikit-learn ColumnTransformer for Engine A engineered features."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(ENGINE_A_NUMERIC_FEATURES)),
            ("cat", cat_pipe, list(ENGINE_A_CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_engine_b_feature_preprocessor() -> ColumnTransformer:
    """Build Scikit-learn ColumnTransformer for Engine B engineered features."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", num_pipe, list(ENGINE_B_ALL_FEATURES))],
        remainder="drop",
    )


def run_feature_engineering(
    processed_dir: Path = PROCESSED_DATA_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    artifacts_dir: Path = FEATURE_ARTIFACTS_DIR,
) -> Dict:
    """Execute Phase 3 feature engineering and save outputs + fitted preprocessors."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    yield_feat_dir = processed_dir / "yield_features"
    rec_feat_dir = processed_dir / "recommendation_features"
    weather_feat_dir = processed_dir / "weather_features"
    yield_feat_dir.mkdir(parents=True, exist_ok=True)
    rec_feat_dir.mkdir(parents=True, exist_ok=True)
    weather_feat_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Engine A: Yield Features ---
    y_train = pd.read_csv(processed_dir / "yield" / "train.csv")
    y_val = pd.read_csv(processed_dir / "yield" / "val.csv")
    y_test = pd.read_csv(processed_dir / "yield" / "test.csv")

    fe_train_a, fe_val_a, fe_test_a = engineer_yield_features_splits(
        y_train, y_val, y_test
    )

    # Verify anti-leakage invariant: production_tonnes must NEVER be in features
    assert "production_tonnes" not in fe_train_a.columns

    feat_cols_a = list(ENGINE_A_NUMERIC_FEATURES) + list(ENGINE_A_CATEGORICAL_FEATURES)
    prep_a = build_engine_a_feature_preprocessor()
    X_train_a_t = prep_a.fit_transform(fe_train_a[feat_cols_a])
    X_val_a_t = prep_a.transform(fe_val_a[feat_cols_a])
    X_test_a_t = prep_a.transform(fe_test_a[feat_cols_a])

    fe_train_a.to_csv(yield_feat_dir / "train_features.csv", index=False)
    fe_val_a.to_csv(yield_feat_dir / "val_features.csv", index=False)
    fe_test_a.to_csv(yield_feat_dir / "test_features.csv", index=False)
    joblib.dump(prep_a, artifacts_dir / "yield_feature_preprocessor.joblib")

    # --- 2. Engine B: Crop Recommendation Features ---
    r_train = pd.read_csv(processed_dir / "recommendation" / "train.csv")
    r_test = pd.read_csv(processed_dir / "recommendation" / "test.csv")

    fe_train_b = engineer_recommendation_features(r_train)
    fe_test_b = engineer_recommendation_features(r_test)

    prep_b = build_engine_b_feature_preprocessor()
    X_train_b_t = prep_b.fit_transform(fe_train_b[list(ENGINE_B_ALL_FEATURES)])
    X_test_b_t = prep_b.transform(fe_test_b[list(ENGINE_B_ALL_FEATURES)])

    fe_train_b.to_csv(rec_feat_dir / "train_features.csv", index=False)
    fe_test_b.to_csv(rec_feat_dir / "test_features.csv", index=False)
    joblib.dump(prep_b, artifacts_dir / "crop_rec_feature_preprocessor.joblib")

    # --- 3. Punjab Seasonal Weather Features (Supplemental Module) ---
    wt_raw = pd.read_csv(raw_dir / "weather" / "nasa_power_daily.csv")
    wt_seasonal = aggregate_seasonal_weather(wt_raw)
    wt_seasonal.to_csv(weather_feat_dir / "punjab_seasonal_weather.csv", index=False)

    metadata = {
        "engine_a": {
            "numeric_features": list(ENGINE_A_NUMERIC_FEATURES),
            "categorical_features": list(ENGINE_A_CATEGORICAL_FEATURES),
            "target": ENGINE_A_TARGET,
            "train_rows": int(len(fe_train_a)),
            "val_rows": int(len(fe_val_a)),
            "test_rows": int(len(fe_test_a)),
            "transformed_dim": int(X_train_a_t.shape[1]),
            "val_transformed_shape": list(X_val_a_t.shape),
            "test_transformed_shape": list(X_test_a_t.shape),
            "train_has_prev_year_pct": round(
                float(fe_train_a["has_prev_year_yield"].mean() * 100), 2
            ),
            "val_has_prev_year_pct": round(
                float(fe_val_a["has_prev_year_yield"].mean() * 100), 2
            ),
            "test_has_prev_year_pct": round(
                float(fe_test_a["has_prev_year_yield"].mean() * 100), 2
            ),
        },
        "engine_b": {
            "all_features": list(ENGINE_B_ALL_FEATURES),
            "feature_count": len(ENGINE_B_ALL_FEATURES),
            "train_rows": int(len(fe_train_b)),
            "test_rows": int(len(fe_test_b)),
            "transformed_dim": int(X_train_b_t.shape[1]),
            "test_transformed_shape": list(X_test_b_t.shape),
        },
        "punjab_weather_supplement": {
            "rows": int(len(wt_seasonal)),
            "districts": sorted(wt_seasonal["district"].unique().tolist()),
            "seasons": sorted(wt_seasonal["season"].unique().tolist()),
            "year_range": [
                int(wt_seasonal["start_year"].min()),
                int(wt_seasonal["start_year"].max()),
            ],
        },
    }

    with open(artifacts_dir / "feature_engineering_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main() -> None:
    print("Running AgriPredict AI Phase 3 Feature Engineering...")
    meta = run_feature_engineering()

    ea = meta["engine_a"]
    eb = meta["engine_b"]
    wt = meta["punjab_weather_supplement"]

    print("\n=== Engine A: Engineered Yield Features ===")
    print(f"  Numeric features ({len(ea['numeric_features'])}): {ea['numeric_features']}")
    print(f"  Categorical features ({len(ea['categorical_features'])}): {ea['categorical_features']}")
    print(f"  One-hot encoded matrix dim: {ea['transformed_dim']}")
    print(
        f"  Previous-year (t-1) yield coverage: "
        f"Train={ea['train_has_prev_year_pct']}%, "
        f"Val={ea['val_has_prev_year_pct']}%, "
        f"Test={ea['test_has_prev_year_pct']}%"
    )

    print("\n=== Engine B: Engineered Crop Recommendation Features ===")
    print(f"  Total features: {eb['feature_count']} (7 base + 12 engineered)")
    print(f"  Train={eb['train_rows']:,}, Test={eb['test_rows']:,}")

    print("\n=== Punjab Seasonal Weather Aggregations ===")
    print(
        f"  Rows={wt['rows']}, Districts={wt['districts']}, "
        f"Seasons={wt['seasons']}, Years={wt['year_range'][0]}-{wt['year_range'][1]}"
    )


if __name__ == "__main__":
    main()
