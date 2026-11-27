"""
Phase 4: Engine A Crop Yield Prediction Training, Tuning, and Evaluation Pipeline.

Trains and compares 8 regression families (Linear, Ridge, Lasso, Decision Tree,
Random Forest, Gradient Boosting, XGBoost, LightGBM) using time-aware CV on `train`,
selects the best global model on `val`, compares against crop-specific models,
evaluates geographic generalization on held-out districts, and performs final
one-time evaluation on `test` (2018-2019).

Usage:
    python -m ml.training.train_yield_model
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from ml.configs.yield_model_config import (
    FEATURE_PREP_PATH,
    MODEL_RESULTS_DIR,
    MODEL_VERSION,
    PHASE4_FIGURES_DIR,
    RANDOM_STATE,
    RAW_CLEAN_YIELD_DIR,
    YIELD_ARTIFACTS_DIR,
    YIELD_FEATURES_DIR,
)
from ml.evaluation.regression_metrics import (
    compute_regression_metrics,
    evaluate_by_group,
)
from ml.evaluation.yield_plots import (
    plot_actual_vs_predicted,
    plot_crop_wise_comparison,
    plot_feature_importance,
    plot_learning_curves,
    plot_model_comparison,
    plot_residuals,
    plot_year_wise_performance,
)
from ml.feature_engineering.run_feature_engineering import (
    build_engine_a_feature_preprocessor,
)
from ml.feature_engineering.yield_features import (
    ENGINE_A_CATEGORICAL_FEATURES,
    ENGINE_A_NUMERIC_FEATURES,
    ENGINE_A_TARGET,
)


def _get_candidate_specs() -> List[Tuple[str, Any, Dict[str, List[Any]]]]:
    """Return 8 regression candidates with concise hyperparameter grids for time-aware CV."""
    return [
        ("LinearRegression", LinearRegression(), {}),
        ("Ridge", Ridge(random_state=RANDOM_STATE), {"alpha": [0.5, 5.0, 25.0]}),
        ("Lasso", Lasso(max_iter=2000, random_state=RANDOM_STATE), {"alpha": [0.005, 0.05]}),
        (
            "DecisionTree",
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"max_depth": [8, 12, 16], "min_samples_leaf": [10, 25]},
        ),
        (
            "RandomForest",
            RandomForestRegressor(
                n_estimators=60, max_features=0.5, n_jobs=-1, random_state=RANDOM_STATE
            ),
            {"max_depth": [12, 16], "min_samples_leaf": [10]},
        ),
        (
            "GradientBoosting",
            GradientBoostingRegressor(
                n_estimators=80, subsample=0.8, max_features=0.5, random_state=RANDOM_STATE
            ),
            {"learning_rate": [0.05, 0.1], "max_depth": [4]},
        ),
        (
            "XGBoost",
            XGBRegressor(
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_STATE,
                objective="reg:squarederror",
            ),
            {
                "n_estimators": [200, 350],
                "learning_rate": [0.05, 0.1],
                "max_depth": [4, 6],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
            },
        ),
        (
            "LightGBM",
            LGBMRegressor(
                n_jobs=-1, random_state=RANDOM_STATE, verbose=-1
            ),
            {
                "n_estimators": [200, 350],
                "learning_rate": [0.05, 0.1],
                "num_leaves": [31, 63],
            },
        ),
    ]


def _extract_feature_importances(
    model: Any, feature_names: List[str]
) -> pd.DataFrame:
    """Extract feature importances or absolute linear coefficients."""
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(np.asarray(model.coef_, dtype=float))
    else:
        vals = np.zeros(len(feature_names), dtype=float)

    df_imp = pd.DataFrame({"feature": feature_names, "importance": vals})
    return df_imp.sort_values("importance", ascending=False).reset_index(drop=True)


def _train_crop_specific_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[Dict[str, Dict[str, Any]], np.ndarray, np.ndarray]:
    """
    Train separate XGBRegressor models per crop using crop-only training preprocessors.
    Returns (models_bundle, val_preds_aligned, test_preds_aligned).
    """
    models_bundle: Dict[str, Dict[str, Any]] = {}
    val_preds = np.zeros(len(val_df), dtype=float)
    test_preds = np.zeros(len(test_df), dtype=float)

    for crop_name in sorted(train_df["crop"].unique()):
        tr_sub = train_df[train_df["crop"] == crop_name]
        va_mask = (val_df["crop"] == crop_name).values
        te_mask = (test_df["crop"] == crop_name).values

        prep = build_engine_a_feature_preprocessor()
        X_tr = prep.fit_transform(tr_sub[feature_cols])
        y_tr = tr_sub[ENGINE_A_TARGET].values

        model = XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            objective="reg:squarederror",
        )
        model.fit(X_tr, y_tr)
        models_bundle[crop_name] = {"preprocessor": prep, "model": model}

        if np.any(va_mask):
            X_va = prep.transform(val_df.loc[va_mask, feature_cols])
            val_preds[va_mask] = np.clip(model.predict(X_va), 0.0, None)
        if np.any(te_mask):
            X_te = prep.transform(test_df.loc[te_mask, feature_cols])
            test_preds[te_mask] = np.clip(model.predict(X_te), 0.0, None)

    return models_bundle, val_preds, test_preds


def _evaluate_geographic_generalization(
    train_df: pd.DataFrame, feature_cols: List[str], best_estimator_template: Any
) -> Dict[str, float]:
    """
    Hold out 20% of districts completely from training to test geographic generalization.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    tr_idx, geo_val_idx = next(gss.split(train_df, groups=train_df["district"]))

    sub_tr = train_df.iloc[tr_idx]
    sub_geo = train_df.iloc[geo_val_idx]

    prep = build_engine_a_feature_preprocessor()
    X_tr = prep.fit_transform(sub_tr[feature_cols])
    X_geo = prep.transform(sub_geo[feature_cols])

    est = clone(best_estimator_template)
    est.fit(X_tr, sub_tr[ENGINE_A_TARGET].values)
    preds = np.clip(est.predict(X_geo), 0.0, None)

    metrics = compute_regression_metrics(sub_geo[ENGINE_A_TARGET].values, preds)
    metrics["heldout_districts"] = int(sub_geo["district"].nunique())
    metrics["heldout_rows"] = int(len(sub_geo))
    return metrics


def _compute_chronological_learning_curve(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
    best_estimator_template: Any,
) -> pd.DataFrame:
    """Measure Train vs Validation RMSE as historical training years expand."""
    cutoffs = [2000, 2003, 2006, 2009, 2012, 2015]
    rows = []
    for yr in cutoffs:
        sub_tr = train_df[train_df["start_year"] <= yr]
        prep = build_engine_a_feature_preprocessor()
        X_tr = prep.fit_transform(sub_tr[feature_cols])
        y_tr = sub_tr[ENGINE_A_TARGET].values

        X_va = prep.transform(val_df[feature_cols])
        y_va = val_df[ENGINE_A_TARGET].values

        est = clone(best_estimator_template)
        est.fit(X_tr, y_tr)
        tr_pred = np.clip(est.predict(X_tr), 0.0, None)
        va_pred = np.clip(est.predict(X_va), 0.0, None)

        tr_m = compute_regression_metrics(y_tr, tr_pred)
        va_m = compute_regression_metrics(y_va, va_pred)
        rows.append(
            {
                "max_train_year": yr,
                "train_rows": int(len(sub_tr)),
                "train_rmse": tr_m["rmse"],
                "val_rmse": va_m["rmse"],
                "val_r2": va_m["r2"],
            }
        )
    return pd.DataFrame(rows)


def train_and_evaluate_yield_models() -> Dict[str, Any]:
    """Execute complete Phase 4 training, tuning, comparison, plotting, and saving."""
    YIELD_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE4_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load engineered datasets & fitted feature preprocessor
    train_df = pd.read_csv(YIELD_FEATURES_DIR / "train_features.csv")
    val_df = pd.read_csv(YIELD_FEATURES_DIR / "val_features.csv")
    test_df = pd.read_csv(YIELD_FEATURES_DIR / "test_features.csv")
    preprocessor = joblib.load(FEATURE_PREP_PATH)

    # Sort train chronologically for TimeSeriesSplit CV
    train_df = train_df.sort_values(["start_year", "state", "district", "crop"]).reset_index(
        drop=True
    )

    feature_cols = list(ENGINE_A_NUMERIC_FEATURES) + list(ENGINE_A_CATEGORICAL_FEATURES)
    X_train = preprocessor.transform(train_df[feature_cols])
    y_train = train_df[ENGINE_A_TARGET].values

    X_val = preprocessor.transform(val_df[feature_cols])
    y_val = val_df[ENGINE_A_TARGET].values

    X_test = preprocessor.transform(test_df[feature_cols])
    y_test = test_df[ENGINE_A_TARGET].values

    # 2. Train & tune all 8 global candidate models using TimeSeriesSplit(3) on train ONLY
    tscv = TimeSeriesSplit(n_splits=3)
    comparison_rows: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}
    best_params_map: Dict[str, Dict[str, Any]] = {}

    for name, base_est, param_grid in _get_candidate_specs():
        print(f"  Training & tuning {name} ...")
        if param_grid:
            search = GridSearchCV(
                estimator=base_est,
                param_grid=param_grid,
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=1,  # Avoid nested OpenMP fork contention on macOS
                refit=True,
            )
            search.fit(X_train, y_train)
            best_est = search.best_estimator_
            best_params = search.best_params_
            cv_rmse = round(float(-search.best_score_), 4)
        else:
            best_est = base_est.fit(X_train, y_train)
            best_params = {}
            cv_rmse = float("nan")

        trained_models[name] = best_est
        best_params_map[name] = best_params

        tr_pred = np.clip(best_est.predict(X_train), 0.0, None)
        va_pred = np.clip(best_est.predict(X_val), 0.0, None)

        tr_metrics = compute_regression_metrics(y_train, tr_pred)
        va_metrics = compute_regression_metrics(y_val, va_pred)

        comparison_rows.append(
            {
                "model": name,
                "cv_rmse": cv_rmse,
                "train_mae": tr_metrics["mae"],
                "train_rmse": tr_metrics["rmse"],
                "train_r2": tr_metrics["r2"],
                "mae": va_metrics["mae"],
                "rmse": va_metrics["rmse"],
                "r2": va_metrics["r2"],
                "wape_pct": va_metrics["wape_pct"],
                "mape_safe_pct": va_metrics["mape_safe_pct"],
                "best_params": json.dumps(best_params),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("rmse").reset_index(drop=True)
    comparison_df.to_csv(MODEL_RESULTS_DIR / "yield_model_comparison.csv", index=False)

    # Select best global model strictly on VALIDATION RMSE (never test!)
    best_global_name = str(comparison_df.iloc[0]["model"])
    best_global_model = trained_models[best_global_name]
    print(f"\n  Selected Best Global Model (by Val RMSE): {best_global_name}")

    # 3. Train & compare Crop-Specific Models
    print("  Training crop-specific models (10 crops) ...")
    crop_models_bundle, crop_spec_val_preds, crop_spec_test_preds = (
        _train_crop_specific_models(train_df, val_df, test_df, feature_cols)
    )

    global_val_preds = np.clip(best_global_model.predict(X_val), 0.0, None)
    global_test_preds = np.clip(best_global_model.predict(X_test), 0.0, None)

    global_val_metrics = compute_regression_metrics(y_val, global_val_preds)
    global_test_metrics = compute_regression_metrics(y_test, global_test_preds)

    spec_val_metrics = compute_regression_metrics(y_val, crop_spec_val_preds)
    spec_test_metrics = compute_regression_metrics(y_test, crop_spec_test_preds)

    g_vs_cs_df = pd.DataFrame(
        [
            {"approach": f"Global ({best_global_name})", "split": "val", **global_val_metrics},
            {"approach": "Crop-Specific (XGBoost x10)", "split": "val", **spec_val_metrics},
            {"approach": f"Global ({best_global_name})", "split": "test", **global_test_metrics},
            {"approach": "Crop-Specific (XGBoost x10)", "split": "test", **spec_test_metrics},
        ]
    )
    g_vs_cs_df.to_csv(MODEL_RESULTS_DIR / "global_vs_crop_specific.csv", index=False)

    # Decide primary deployment model based on validation RMSE
    use_crop_specific_as_primary = spec_val_metrics["rmse"] < global_val_metrics["rmse"]
    primary_strategy = "crop_specific" if use_crop_specific_as_primary else "global"

    # 4. Detailed Evaluations on TEST (2018-2019) — evaluated ONCE without tuning
    crop_eval_global = evaluate_by_group(test_df, ENGINE_A_TARGET, global_test_preds, "crop")
    crop_eval_spec = evaluate_by_group(test_df, ENGINE_A_TARGET, crop_spec_test_preds, "crop")
    crop_eval_global["strategy"] = f"Global ({best_global_name})"
    crop_eval_spec["strategy"] = "Crop-Specific (XGBoost)"
    pd.concat([crop_eval_global, crop_eval_spec], ignore_index=True).to_csv(
        MODEL_RESULTS_DIR / "yield_crop_wise_eval.csv", index=False
    )

    primary_test_preds = (
        crop_spec_test_preds if use_crop_specific_as_primary else global_test_preds
    )
    district_eval_df = evaluate_by_group(
        test_df, ENGINE_A_TARGET, primary_test_preds, "district", min_samples=10
    )
    district_eval_df.to_csv(MODEL_RESULTS_DIR / "yield_district_wise_eval.csv", index=False)

    val_test_combined = pd.concat([val_df, test_df], ignore_index=True)
    val_test_preds = np.concatenate(
        [
            crop_spec_val_preds if use_crop_specific_as_primary else global_val_preds,
            primary_test_preds,
        ]
    )
    year_eval_df = evaluate_by_group(
        val_test_combined, ENGINE_A_TARGET, val_test_preds, "start_year"
    )
    year_eval_df.to_csv(MODEL_RESULTS_DIR / "yield_year_wise_eval.csv", index=False)

    # 5. Geographic generalization & chronological learning curves
    geo_metrics = _evaluate_geographic_generalization(
        train_df, feature_cols, clone(best_global_model)
    )
    learning_df = _compute_chronological_learning_curve(
        train_df, val_df, feature_cols, clone(best_global_model)
    )
    learning_df.to_csv(MODEL_RESULTS_DIR / "yield_learning_curve.csv", index=False)

    feature_names = list(preprocessor.get_feature_names_out())
    importance_df = _extract_feature_importances(best_global_model, feature_names)
    importance_df.to_csv(MODEL_RESULTS_DIR / "yield_feature_importance.csv", index=False)

    # 6. Generate all Phase 4 plots
    plot_model_comparison(
        comparison_df, "Validation (2016–2017)", PHASE4_FIGURES_DIR / "model_comparison.png"
    )
    plot_actual_vs_predicted(
        y_test,
        global_test_preds,
        f"Global {best_global_name} (Test)",
        PHASE4_FIGURES_DIR / "actual_vs_predicted.png",
    )
    plot_residuals(
        y_test,
        global_test_preds,
        f"Global {best_global_name} (Test)",
        PHASE4_FIGURES_DIR / "residuals_plot.png",
    )
    plot_learning_curves(
        learning_df, best_global_name, PHASE4_FIGURES_DIR / "learning_curves.png"
    )
    plot_feature_importance(
        importance_df, best_global_name, PHASE4_FIGURES_DIR / "feature_importance.png"
    )
    plot_crop_wise_comparison(
        crop_eval_global, crop_eval_spec, PHASE4_FIGURES_DIR / "crop_wise_performance.png"
    )
    plot_year_wise_performance(
        year_eval_df, PHASE4_FIGURES_DIR / "year_wise_performance.png"
    )

    # 7. Save versioned model artifacts & historical lookup reference
    joblib.dump(best_global_model, YIELD_ARTIFACTS_DIR / "global_yield_model.joblib")
    joblib.dump(preprocessor, YIELD_ARTIFACTS_DIR / "yield_feature_preprocessor.joblib")
    joblib.dump(crop_models_bundle, YIELD_ARTIFACTS_DIR / "crop_specific_yield_models.joblib")

    # Build clean historical reference (<= 2019) for inference lookup
    clean_full = pd.concat(
        [
            pd.read_csv(RAW_CLEAN_YIELD_DIR / "train.csv"),
            pd.read_csv(RAW_CLEAN_YIELD_DIR / "val.csv"),
            pd.read_csv(RAW_CLEAN_YIELD_DIR / "test.csv"),
        ],
        ignore_index=True,
    )
    clean_full[
        [
            "state",
            "district",
            "crop",
            "season",
            "start_year",
            "area_hectares",
            "yield_tonnes_per_hectare",
        ]
    ].to_csv(YIELD_ARTIFACTS_DIR / "historical_reference.csv", index=False)

    # Save per-crop test uncertainty intervals for inference
    crop_uncertainty = {}
    primary_crop_eval = crop_eval_spec if use_crop_specific_as_primary else crop_eval_global
    for _, row in primary_crop_eval.iterrows():
        crop_uncertainty[row["crop"]] = {
            "test_mae": float(row["mae"]),
            "test_rmse": float(row["rmse"]),
            "test_r2": float(row["r2"]),
            "test_wape_pct": float(row["wape_pct"]),
        }

    with open(YIELD_ARTIFACTS_DIR / "feature_list.json", "w") as f:
        json.dump(
            {
                "raw_input_features": feature_cols,
                "numeric_features": list(ENGINE_A_NUMERIC_FEATURES),
                "categorical_features": list(ENGINE_A_CATEGORICAL_FEATURES),
                "transformed_feature_count": len(feature_names),
                "transformed_features": feature_names,
            },
            f,
            indent=2,
        )

    with open(YIELD_ARTIFACTS_DIR / "model_config.json", "w") as f:
        json.dump(
            {
                "model_version": MODEL_VERSION,
                "best_global_model": best_global_name,
                "best_global_params": best_params_map[best_global_name],
                "primary_inference_strategy": primary_strategy,
                "random_state": RANDOM_STATE,
                "supported_crops": sorted(train_df["crop"].unique().tolist()),
            },
            f,
            indent=2,
        )

    eval_summary = {
        "model_version": MODEL_VERSION,
        "best_global_model": best_global_name,
        "primary_inference_strategy": primary_strategy,
        "global_val_metrics": global_val_metrics,
        "global_test_metrics": global_test_metrics,
        "crop_specific_val_metrics": spec_val_metrics,
        "crop_specific_test_metrics": spec_test_metrics,
        "geographic_generalization_unseen_districts": geo_metrics,
        "crop_uncertainty": crop_uncertainty,
    }
    with open(YIELD_ARTIFACTS_DIR / "evaluation_metrics.json", "w") as f:
        json.dump(eval_summary, f, indent=2)

    with open(YIELD_ARTIFACTS_DIR / "model_metadata.json", "w") as f:
        json.dump(
            {
                "model_version": MODEL_VERSION,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "prediction_resolution": "District x Crop x Season x Agricultural Year",
                "target_unit": "tonnes_per_hectare",
                "train_years": "1997-2015",
                "val_years": "2016-2017",
                "test_years": "2018-2019",
                "train_rows": int(len(train_df)),
                "val_rows": int(len(val_df)),
                "test_rows": int(len(test_df)),
                "limitations": [
                    "Model is trained on district-level historical statistics (1997-2019) without farm-level soil NPK or real-time seasonal weather inputs.",
                    "Predictions reflect expected district-level average yield given historical momentum and cultivated area, not guaranteed plot-level harvest.",
                    "Sudden extreme weather shocks (drought, hailstorm, unseasonal rain) are handled by Phase 8 Weather Alerts & Phase 7 Advisory Rules rather than this regression model.",
                ],
            },
            f,
            indent=2,
        )

    return eval_summary


if __name__ == "__main__":
    print("Running AgriPredict AI Phase 4: Crop Yield Prediction Training...")
    summary = train_and_evaluate_yield_models()
    print("\n=== Phase 4 Training Complete ===")
    print(f"Best Global Model:   {summary['best_global_model']}")
    print(f"Primary Strategy:    {summary['primary_inference_strategy']}")
    print(f"Global Test Metrics: {summary['global_test_metrics']}")
    print(f"Crop-Specific Test:  {summary['crop_specific_test_metrics']}")
    print(f"Unseen Districts:    {summary['geographic_generalization_unseen_districts']}")
