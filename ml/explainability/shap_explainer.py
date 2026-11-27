"""
Phase 6: SHAP Model Explainability for Engine A (Crop Yield Prediction).

Provides:
  - Global SHAP summary, feature importance, and dependence plots
  - Local individual prediction explanations via `explain_prediction(input_data)`
  - Aggregation of sparse one-hot categorical SHAP values back to human-readable
    agricultural concepts (State, District, Crop, Season, etc.)

IMPORTANT DISCLAIMER:
  SHAP explanations describe how the trained ML model behaves relative to its
  baseline expectation. They do NOT represent proven causal relationships.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ml.configs.yield_model_config import MODEL_RESULTS_DIR, YIELD_ARTIFACTS_DIR, BASE_DIR
from ml.feature_engineering.yield_features import (
    ENGINE_A_CATEGORICAL_FEATURES,
    ENGINE_A_NUMERIC_FEATURES,
    build_single_inference_yield_features,
)

PHASE6_FIGURES_DIR = BASE_DIR / "reports" / "figures" / "phase6"

SHAP_MODEL_DISCLAIMER = (
    "These explanations describe how the machine learning model weighted your inputs "
    "relative to its training baseline. They reflect statistical patterns learned from "
    "historical data and do NOT prove causal agronomic relationships."
)

HUMAN_FEATURE_LABELS: Dict[str, str] = {
    "area_hectares": "Cultivated Area (hectares)",
    "log_area_hectares": "Farm/District Scale (log area)",
    "start_year": "Agricultural Year",
    "years_since_1997": "Long-Term Productivity Trend (years since 1997)",
    "prev_year_yield": "Previous-Year Yield",
    "has_prev_year_yield": "Availability of Prior-Year Yield Record",
    "hist_district_crop_season_mean": "District Historical Average Yield",
    "hist_district_crop_season_std": "District Historical Yield Volatility",
    "hist_rolling_3yr_yield": "Recent 3-Year Average Yield",
    "hist_state_crop_season_mean": "State Historical Average Yield",
    "hist_crop_mean": "National Crop Historical Average",
    "hist_district_vs_state_ratio": "District-to-State Historical Performance Ratio",
    "area_vs_hist_district_ratio": "Area Change vs Historical Average",
    "hist_years_observed": "Years of Historical Data Observed",
    "state": "State",
    "district": "District",
    "crop": "Selected Crop",
    "season": "Growing Season",
    "crop_season": "Crop & Season Combination",
    "state_crop": "State & Crop Regional Profile",
}


def _group_feature_name(transformed_col: str) -> str:
    """Map transformed ColumnTransformer column name back to original feature name."""
    if transformed_col.startswith("num__"):
        return transformed_col[len("num__"):]
    if transformed_col.startswith("cat__"):
        rest = transformed_col[len("cat__"):]
        # Match longest known categorical prefix first (e.g. crop_season before crop)
        for cat in sorted(ENGINE_A_CATEGORICAL_FEATURES, key=len, reverse=True):
            prefix = f"{cat}_"
            if rest.startswith(prefix):
                return cat
    return transformed_col


class _XGBNativeTreeShap:
    """Fast exact TreeSHAP wrapper using XGBoost's native C++ pred_contribs engine."""

    def __init__(self, xgb_model: Any) -> None:
        self.booster = xgb_model.get_booster()
        self.expected_value = 0.0

    def shap_values(self, X: Any) -> np.ndarray:
        import xgboost as xgb

        dmat = xgb.DMatrix(X)
        contribs = self.booster.predict(dmat, pred_contribs=True)
        self.expected_value = float(contribs[0, -1])
        return contribs[:, :-1]


def _create_tree_explainer(model: Any, background_X: Optional[Any] = None) -> Any:
    """
    Create a TreeSHAP explainer that preserves sparse CSR semantics for XGBoost.
    Using XGBoost's native C++ `pred_contribs=True` on DMatrix(X_sparse) guarantees
    exact additivity with `model.predict(X_sparse)`.
    """
    if hasattr(model, "get_booster"):
        return _XGBNativeTreeShap(model)
    try:
        return shap.TreeExplainer(model)
    except Exception:
        if background_X is None:
            raise
        bg_dense = background_X.toarray() if hasattr(background_X, "toarray") else np.asarray(background_X)
        return shap.Explainer(model.predict, bg_dense[:100])


def _compute_shap_matrix(explainer: Any, X: Any) -> Tuple[np.ndarray, float]:
    """Return (shap_values_2d_array, expected_baseline_value) preserving input sparsity."""
    raw = explainer.shap_values(X)
    if isinstance(raw, list):
        raw = raw[0]
    shap_arr = np.asarray(raw, dtype=float)
    if shap_arr.ndim == 1:
        shap_arr = shap_arr.reshape(1, -1)

    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = float(np.asarray(ev).ravel()[0])
    else:
        ev = float(ev)
    return shap_arr, ev


class YieldShapExplainer:
    """Reusable SHAP explainer for Engine A Global Yield Model."""

    def __init__(self, artifacts_dir: Path = YIELD_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        if not (self.artifacts_dir / "global_yield_model.joblib").exists():
            raise FileNotFoundError(
                f"Yield model artifacts not found in {self.artifacts_dir}."
            )

        self.model = joblib.load(self.artifacts_dir / "global_yield_model.joblib")
        self.preprocessor = joblib.load(
            self.artifacts_dir / "yield_feature_preprocessor.joblib"
        )
        self.historical_df = pd.read_csv(self.artifacts_dir / "historical_reference.csv")
        self.transformed_feature_names = list(self.preprocessor.get_feature_names_out())
        self.feature_cols = list(ENGINE_A_NUMERIC_FEATURES) + list(
            ENGINE_A_CATEGORICAL_FEATURES
        )

        # Build small background matrix only if fallback explainer is needed
        sample_df = self.historical_df.tail(200).head(50)
        bg_feat = build_single_inference_yield_features(
            state=str(sample_df.iloc[0]["state"]),
            district=str(sample_df.iloc[0]["district"]),
            crop=str(sample_df.iloc[0]["crop"]),
            season=str(sample_df.iloc[0]["season"]),
            start_year=int(sample_df.iloc[0]["start_year"]) + 1,
            area_hectares=float(sample_df.iloc[0]["area_hectares"]),
            historical_reference_df=self.historical_df,
        )
        self._bg_X = self.preprocessor.transform(bg_feat[self.feature_cols])
        self.explainer = _create_tree_explainer(self.model, self._bg_X)

    def explain_dataframe_row(self, feature_row_df: pd.DataFrame) -> Dict[str, Any]:
        """Compute grouped SHAP contributions for a 1-row engineered feature DataFrame."""
        X_t = self.preprocessor.transform(feature_row_df[self.feature_cols])
        shap_arr, baseline = _compute_shap_matrix(self.explainer, X_t)
        shap_vec = shap_arr[0]
        pred_yield = max(0.0, float(self.model.predict(X_t)[0]))

        # Group sparse OHE SHAP values back to parent agricultural features
        grouped_shap: Dict[str, float] = {}
        for col_name, val in zip(self.transformed_feature_names, shap_vec):
            parent = _group_feature_name(col_name)
            grouped_shap[parent] = grouped_shap.get(parent, 0.0) + float(val)

        contributions = []
        for feat_key, contrib in grouped_shap.items():
            raw_val = feature_row_df[feat_key].iloc[0]
            if isinstance(raw_val, (float, np.floating)):
                display_val = None if np.isnan(raw_val) else round(float(raw_val), 3)
            elif isinstance(raw_val, (int, np.integer)):
                display_val = int(raw_val)
            else:
                display_val = str(raw_val).replace("__", " / ")

            direction = "increased" if contrib >= 0 else "reduced"
            human_label = HUMAN_FEATURE_LABELS.get(feat_key, feat_key)
            if abs(contrib) < 1e-4:
                sentence = f"{human_label} ({display_val}) had minimal impact on the predicted yield."
            else:
                sentence = (
                    f"{human_label} ({display_val}) {direction} the predicted yield by "
                    f"{abs(contrib):.2f} tonnes/ha relative to the model baseline."
                )

            contributions.append(
                {
                    "feature": feat_key,
                    "label": human_label,
                    "value": display_val,
                    "shap_value": round(float(contrib), 4),
                    "abs_shap_value": round(abs(float(contrib)), 4),
                    "direction": direction,
                    "explanation": sentence,
                }
            )

        contributions.sort(key=lambda x: x["abs_shap_value"], reverse=True)
        top_3 = contributions[:3]

        return {
            "predicted_yield_t_ha": round(pred_yield, 4),
            "baseline_yield_t_ha": round(baseline, 4),
            "top_3_contributors": top_3,
            "all_contributions": contributions,
            "disclaimer": SHAP_MODEL_DISCLAIMER,
        }


_DEFAULT_EXPLAINER: Optional[YieldShapExplainer] = None


def explain_prediction(
    input_data: Union[Dict[str, Any], pd.DataFrame],
    artifacts_dir: Path = YIELD_ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """
    Reusable function returning the top 3 contributing features and their
    direction of contribution for an individual yield prediction.

    Args:
        input_data: Either a dictionary with keys
            {state, district, crop, season, area_hectares, prediction_year (optional)}
            OR a 1-row pre-engineered feature DataFrame.
        artifacts_dir: Directory containing trained Phase 4 artifacts.

    Returns:
        Dictionary with predicted_yield_t_ha, baseline_yield_t_ha,
        top_3_contributors, all_contributions, and non-causality disclaimer.
    """
    global _DEFAULT_EXPLAINER
    if _DEFAULT_EXPLAINER is None or _DEFAULT_EXPLAINER.artifacts_dir != Path(artifacts_dir):
        _DEFAULT_EXPLAINER = YieldShapExplainer(artifacts_dir=artifacts_dir)

    if isinstance(input_data, pd.DataFrame):
        if len(input_data) != 1:
            raise ValueError("input_data DataFrame must contain exactly 1 row.")
        feat_df = input_data.copy()
    elif isinstance(input_data, dict):
        area = float(input_data["area_hectares"])
        if area <= 0:
            raise ValueError("area_hectares must be strictly positive (> 0).")
        feat_df = build_single_inference_yield_features(
            state=str(input_data["state"]).strip().title(),
            district=str(input_data["district"]).strip().title(),
            crop=str(input_data["crop"]).strip().title(),
            season=str(input_data["season"]).strip().title(),
            start_year=int(input_data.get("prediction_year", 2020)),
            area_hectares=area,
            historical_reference_df=_DEFAULT_EXPLAINER.historical_df,
        )
    else:
        raise TypeError("input_data must be a dict or a 1-row pandas DataFrame.")

    return _DEFAULT_EXPLAINER.explain_dataframe_row(feat_df)


def generate_global_shap_analysis(
    test_features_path: Path = BASE_DIR / "data" / "processed" / "yield_features" / "test_features.csv",
    artifacts_dir: Path = YIELD_ARTIFACTS_DIR,
    figures_dir: Path = PHASE6_FIGURES_DIR,
    results_dir: Path = MODEL_RESULTS_DIR,
    sample_size: int = 1200,
) -> Dict[str, Any]:
    """
    Compute global SHAP values on a representative sample of the test set and save:
      - SHAP summary beeswarm plot
      - SHAP grouped feature importance bar plot & CSV
      - SHAP dependence plots for top continuous drivers
      - Individual sample waterfall explanation plot
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    explainer_obj = YieldShapExplainer(artifacts_dir=artifacts_dir)
    test_df = pd.read_csv(test_features_path)
    if len(test_df) > sample_size:
        sample_df = test_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        sample_df = test_df.reset_index(drop=True)

    X_sample = explainer_obj.preprocessor.transform(sample_df[explainer_obj.feature_cols])
    X_dense = X_sample.toarray() if hasattr(X_sample, "toarray") else np.asarray(X_sample)
    # Pass sparse X_sample to compute exact TreeSHAP matching model.predict(X_sample);
    # pass X_dense only to shap.summary_plot for feature color mapping.
    shap_arr, baseline = _compute_shap_matrix(explainer_obj.explainer, X_sample)

    # 1. Raw SHAP summary beeswarm (top 15 transformed features)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_arr,
        X_dense,
        feature_names=explainer_obj.transformed_feature_names,
        max_display=15,
        show=False,
    )
    plt.title("Global Yield Model: SHAP Summary Plot (Top 15 Encoded Features)")
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Grouped Mean |SHAP| Importance (aggregating OHE categories cleanly)
    grouped_abs: Dict[str, np.ndarray] = {}
    for idx, col_name in enumerate(explainer_obj.transformed_feature_names):
        parent = _group_feature_name(col_name)
        if parent not in grouped_abs:
            grouped_abs[parent] = np.zeros(len(sample_df), dtype=float)
        grouped_abs[parent] += shap_arr[:, idx]

    imp_rows = []
    for parent, vals in grouped_abs.items():
        imp_rows.append(
            {
                "feature": parent,
                "label": HUMAN_FEATURE_LABELS.get(parent, parent),
                "mean_abs_shap": round(float(np.mean(np.abs(vals))), 4),
            }
        )
    imp_df = pd.DataFrame(imp_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df.to_csv(results_dir / "shap_global_importance.csv", index=False)

    top_imp = imp_df.head(12).sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_imp["label"], top_imp["mean_abs_shap"], color="#0ea5e9")
    ax.set_xlabel("Mean |SHAP Value| (tonnes/ha impact)")
    ax.set_title("Global SHAP Feature Importance (Grouped Agricultural Concepts)")
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. SHAP Dependence Plots for key numerical drivers (in original units!)
    for col, fname, title in [
        (
            "hist_district_crop_season_mean",
            "shap_dependence_hist_mean.png",
            "SHAP Dependence: District Historical Mean Yield",
        ),
        (
            "prev_year_yield",
            "shap_dependence_prev_year.png",
            "SHAP Dependence: Previous-Year Yield",
        ),
        (
            "log_area_hectares",
            "shap_dependence_log_area.png",
            "SHAP Dependence: Cultivated Area (log1p hectares)",
        ),
    ]:
        t_name = f"num__{col}"
        if t_name in explainer_obj.transformed_feature_names:
            c_idx = explainer_obj.transformed_feature_names.index(t_name)
            fig, ax = plt.subplots(figsize=(8, 5))
            sc = ax.scatter(
                sample_df[col].values,
                shap_arr[:, c_idx],
                c=sample_df["start_year"].values,
                cmap="viridis",
                alpha=0.5,
                s=18,
            )
            plt.colorbar(sc, ax=ax, label="Agricultural Year")
            ax.axhline(0.0, color="red", linestyle="--", lw=1)
            ax.set_xlabel(HUMAN_FEATURE_LABELS.get(col, col))
            ax.set_ylabel("SHAP Value (tonnes/ha)")
            ax.set_title(title)
            plt.tight_layout()
            plt.savefig(figures_dir / fname, dpi=150, bbox_inches="tight")
            plt.close(fig)

    # 4. Individual Prediction Explanation Plot (sample Wheat row from Punjab or top test row)
    wheat_rows = sample_df[sample_df["crop"] == "Wheat"]
    sample_idx = int(wheat_rows.index[0]) if not wheat_rows.empty else 0
    local_exp = explainer_obj.explain_dataframe_row(sample_df.iloc[[sample_idx]])

    top_local = local_exp["all_contributions"][:10][::-1]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#16a34a" if r["shap_value"] >= 0 else "#dc2626" for r in top_local]
    labels = [f"{r['label']} ({r['value']})" for r in top_local]
    vals = [r["shap_value"] for r in top_local]
    ax.barh(labels, vals, color=colors)
    ax.axvline(0.0, color="#334155", lw=1)
    ax.set_xlabel("SHAP Contribution (tonnes/ha vs baseline)")
    ax.set_title(
        f"Local Prediction Explanation: {sample_df.loc[sample_idx, 'crop']} in "
        f"{sample_df.loc[sample_idx, 'district']}, {sample_df.loc[sample_idx, 'state']} "
        f"(Pred={local_exp['predicted_yield_t_ha']:.2f} vs Base={local_exp['baseline_yield_t_ha']:.2f} t/ha)"
    )
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_individual_explanation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "baseline_yield_t_ha": round(baseline, 4),
        "sample_size_analyzed": int(len(sample_df)),
        "top_5_grouped_features": imp_df.head(5).to_dict(orient="records"),
        "sample_individual_explanation": local_exp,
    }
    with open(results_dir / "shap_analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary
