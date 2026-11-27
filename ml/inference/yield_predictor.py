"""
Engine A Inference Service: Crop Yield Predictor.

Loads saved Phase 4 Joblib artifacts and predicts expected yield (tonnes/hectare),
total estimated production, regional crop averages, historical yield trends,
prediction uncertainty bounds, and explicit limitations.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

from ml.configs.yield_model_config import YIELD_ARTIFACTS_DIR
from ml.feature_engineering.yield_features import (
    ENGINE_A_CATEGORICAL_FEATURES,
    ENGINE_A_NUMERIC_FEATURES,
    build_single_inference_yield_features,
)


@dataclass
class YieldPredictionResult:
    """Structured Engine A prediction output."""

    crop: str
    state: str
    district: str
    season: str
    area_hectares: float
    prediction_year: int
    predicted_yield_t_ha: float
    estimated_production_tonnes: float
    regional_crop_average_t_ha: Optional[float]
    national_crop_average_t_ha: Optional[float]
    historical_trend: List[Dict[str, Any]]
    uncertainty_mae_t_ha: Optional[float]
    uncertainty_rmse_t_ha: Optional[float]
    prediction_interval_t_ha: List[float]
    model_version: str
    strategy_used: str
    limitations: List[str]


class YieldPredictor:
    """Production-style inference wrapper for Engine A."""

    def __init__(self, artifacts_dir: Path = YIELD_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        if not (self.artifacts_dir / "model_config.json").exists():
            raise FileNotFoundError(
                f"Yield model artifacts not found in {self.artifacts_dir}. "
                "Run Phase 4 training first."
            )

        with open(self.artifacts_dir / "model_config.json") as f:
            self.config = json.load(f)
        with open(self.artifacts_dir / "evaluation_metrics.json") as f:
            self.eval_metrics = json.load(f)
        with open(self.artifacts_dir / "model_metadata.json") as f:
            self.metadata = json.load(f)

        self.global_model = joblib.load(self.artifacts_dir / "global_yield_model.joblib")
        self.global_preprocessor = joblib.load(
            self.artifacts_dir / "yield_feature_preprocessor.joblib"
        )
        self.crop_specific_models = joblib.load(
            self.artifacts_dir / "crop_specific_yield_models.joblib"
        )
        self.historical_df = pd.read_csv(self.artifacts_dir / "historical_reference.csv")
        self.feature_cols = list(ENGINE_A_NUMERIC_FEATURES) + list(
            ENGINE_A_CATEGORICAL_FEATURES
        )

    def predict(
        self,
        state: str,
        district: str,
        crop: str,
        season: str,
        area_hectares: float,
        prediction_year: int = 2020,
    ) -> YieldPredictionResult:
        """Predict crop yield (t/ha) and total production with regional context."""
        if area_hectares <= 0:
            raise ValueError("area_hectares must be strictly positive (> 0).")

        state_n = state.strip().title()
        district_n = district.strip().title()
        crop_n = crop.strip().title()
        season_n = season.strip().title()

        supported = self.config.get("supported_crops", [])
        if crop_n not in supported:
            raise ValueError(
                f"Unsupported crop '{crop}'. Supported crops: {supported}"
            )

        feat_df = build_single_inference_yield_features(
            state=state_n,
            district=district_n,
            crop=crop_n,
            season=season_n,
            start_year=prediction_year,
            area_hectares=area_hectares,
            historical_reference_df=self.historical_df,
        )

        strategy = self.config.get("primary_inference_strategy", "global")
        if strategy == "crop_specific" and crop_n in self.crop_specific_models:
            bundle = self.crop_specific_models[crop_n]
            X_in = bundle["preprocessor"].transform(feat_df[self.feature_cols])
            raw_pred = float(bundle["model"].predict(X_in)[0])
            strategy_label = f"Crop-Specific XGBoost ({crop_n})"
        else:
            X_in = self.global_preprocessor.transform(feat_df[self.feature_cols])
            raw_pred = float(self.global_model.predict(X_in)[0])
            strategy_label = f"Global ({self.config['best_global_model']})"

        pred_yield = max(0.0, round(raw_pred, 4))
        est_prod = round(pred_yield * float(area_hectares), 4)

        # Historical context (strictly < prediction_year)
        past = self.historical_df[
            self.historical_df["start_year"] < prediction_year
        ]
        dist_hist = past[
            (past["state"] == state_n)
            & (past["district"] == district_n)
            & (past["crop"] == crop_n)
            & (past["season"] == season_n)
        ].sort_values("start_year")

        state_hist = past[
            (past["state"] == state_n)
            & (past["crop"] == crop_n)
            & (past["season"] == season_n)
        ]
        nat_hist = past[past["crop"] == crop_n]

        regional_avg = (
            round(float(dist_hist["yield_tonnes_per_hectare"].mean()), 4)
            if not dist_hist.empty
            else (
                round(float(state_hist["yield_tonnes_per_hectare"].mean()), 4)
                if not state_hist.empty
                else None
            )
        )
        national_avg = (
            round(float(nat_hist["yield_tonnes_per_hectare"].mean()), 4)
            if not nat_hist.empty
            else None
        )

        trend_rows = [
            {
                "year": int(r.start_year),
                "yield_t_ha": round(float(r.yield_tonnes_per_hectare), 4),
            }
            for r in dist_hist.tail(8).itertuples()
        ]

        crop_unc = self.eval_metrics.get("crop_uncertainty", {}).get(crop_n, {})
        mae = crop_unc.get("test_mae")
        rmse = crop_unc.get("test_rmse")
        if rmse is not None:
            interval = [round(max(0.0, pred_yield - rmse), 4), round(pred_yield + rmse, 4)]
        else:
            interval = [pred_yield, pred_yield]

        return YieldPredictionResult(
            crop=crop_n,
            state=state_n,
            district=district_n,
            season=season_n,
            area_hectares=float(area_hectares),
            prediction_year=int(prediction_year),
            predicted_yield_t_ha=pred_yield,
            estimated_production_tonnes=est_prod,
            regional_crop_average_t_ha=regional_avg,
            national_crop_average_t_ha=national_avg,
            historical_trend=trend_rows,
            uncertainty_mae_t_ha=mae,
            uncertainty_rmse_t_ha=rmse,
            prediction_interval_t_ha=interval,
            model_version=self.config["model_version"],
            strategy_used=strategy_label,
            limitations=self.metadata.get("limitations", []),
        )
