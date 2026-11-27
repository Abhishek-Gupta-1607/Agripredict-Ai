"""
Engine B Inference Service: Crop Recommender with Applicability & Uncertainty Checks.

Returns top-3 crop recommendations with probabilities, out-of-distribution (OOD)
input warnings, confidence status, Engine A yield availability, and agronomic caveats.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

from ml.configs.crop_rec_config import (
    CROP_REC_ARTIFACTS_DIR,
    ENGINE_A_YIELD_SUPPORTED_CROPS,
)
from ml.feature_engineering.recommendation_features import (
    ENGINE_B_ALL_FEATURES,
    ENGINE_B_BASE_FEATURES,
    engineer_recommendation_features,
)


@dataclass
class CropSuggestion:
    """Single recommended crop with probability and yield-engine link."""

    rank: int
    crop: str
    probability: float
    confidence_pct: float
    yield_model_supported: bool
    engine_a_crop_name: Optional[str]


@dataclass
class CropRecommendationResult:
    """Structured Engine B output with uncertainty and applicability warnings."""

    top_3_crops: List[CropSuggestion]
    confidence_status: str  # "HIGH" | "MODERATE" | "LOW"
    uncertainty_warnings: List[str]
    out_of_range_features: List[str]
    location_season_disclaimer: str
    limitations: List[str]
    model_version: str


class CropRecommender:
    """Production-style inference wrapper for Engine B."""

    def __init__(self, artifacts_dir: Path = CROP_REC_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        if not (self.artifacts_dir / "model_config.json").exists():
            raise FileNotFoundError(
                f"Crop recommendation artifacts not found in {self.artifacts_dir}."
            )

        with open(self.artifacts_dir / "model_config.json") as f:
            self.config = json.load(f)
        with open(self.artifacts_dir / "model_metadata.json") as f:
            self.metadata = json.load(f)

        self.model = joblib.load(self.artifacts_dir / "crop_recommendation_model.joblib")
        self.preprocessor = joblib.load(
            self.artifacts_dir / "crop_rec_feature_preprocessor.joblib"
        )
        self.label_encoder = joblib.load(
            self.artifacts_dir / "crop_rec_label_encoder.joblib"
        )

    def _validate_inputs(
        self,
        n: float,
        p: float,
        k: float,
        temperature: float,
        humidity: float,
        ph: float,
        rainfall: float,
    ) -> None:
        if any(v < 0 for v in [n, p, k, rainfall]):
            raise ValueError("N, P, K, and rainfall must be non-negative.")
        if not (0.0 <= humidity <= 100.0):
            raise ValueError("humidity must be between 0 and 100%.")
        if not (0.0 <= ph <= 14.0):
            raise ValueError("ph must be between 0.0 and 14.0.")
        if not (-10.0 <= temperature <= 60.0):
            raise ValueError("temperature must be between -10°C and 60°C.")

    def recommend(
        self,
        n: float,
        p: float,
        k: float,
        temperature: float,
        humidity: float,
        ph: float,
        rainfall: float,
        state: Optional[str] = None,
        season: Optional[str] = None,
    ) -> CropRecommendationResult:
        """Predict top-3 crops with probabilities and applicability checks."""
        self._validate_inputs(n, p, k, temperature, humidity, ph, rainfall)

        raw_inputs = {
            "N": float(n),
            "P": float(p),
            "K": float(k),
            "temperature": float(temperature),
            "humidity": float(humidity),
            "ph": float(ph),
            "rainfall": float(rainfall),
        }
        raw_df = pd.DataFrame([raw_inputs])
        feat_df = engineer_recommendation_features(raw_df)
        X_in = self.preprocessor.transform(feat_df[list(ENGINE_B_ALL_FEATURES)])

        proba = self.model.predict_proba(X_in)[0]
        top3_indices = np.argsort(proba)[::-1][:3]
        classes = self.label_encoder.classes_

        suggestions: List[CropSuggestion] = []
        for rank, idx in enumerate(top3_indices, start=1):
            crop_name = str(classes[idx])
            prob = float(proba[idx])
            engine_a_name = ENGINE_A_YIELD_SUPPORTED_CROPS.get(crop_name)
            suggestions.append(
                CropSuggestion(
                    rank=rank,
                    crop=crop_name,
                    probability=round(prob, 4),
                    confidence_pct=round(prob * 100.0, 2),
                    yield_model_supported=engine_a_name is not None,
                    engine_a_crop_name=engine_a_name,
                )
            )

        # Applicability & Out-of-Distribution (OOD) Checks
        warnings: List[str] = []
        ood_features: List[str] = []
        ranges = self.metadata.get("training_feature_ranges", {})
        for col in ENGINE_B_BASE_FEATURES:
            val = raw_inputs[col]
            bounds = ranges.get(col)
            if bounds and (val < bounds["min"] or val > bounds["max"]):
                ood_features.append(col)
                warnings.append(
                    f"Input '{col}={val}' is outside the training range "
                    f"[{bounds['min']}, {bounds['max']}]; model is extrapolating."
                )

        top1_prob = suggestions[0].probability
        top2_prob = suggestions[1].probability
        if top1_prob < 0.50:
            confidence_status = "LOW"
            warnings.append(
                f"Top crop probability ({top1_prob*100:.1f}%) is low; soil/climate falls near decision boundaries."
            )
        elif (top1_prob - top2_prob) < 0.15:
            confidence_status = "MODERATE"
            warnings.append(
                f"Close match between '{suggestions[0].crop}' ({top1_prob*100:.1f}%) "
                f"and '{suggestions[1].crop}' ({top2_prob*100:.1f}%)."
            )
        elif ood_features:
            confidence_status = "MODERATE"
        else:
            confidence_status = "HIGH"

        if state or season:
            loc_str = f"state='{state or 'unspecified'}', season='{season or 'unspecified'}'"
            disclaimer = (
                f"Training data has no location or season columns; therefore {loc_str} "
                "was NOT evaluated by this ML classifier. Verify regional & seasonal "
                "suitability via the Rule-Based Agronomy Engine."
            )
        else:
            disclaimer = (
                "Recommendation is based solely on NPK, pH, temperature, humidity, and rainfall. "
                "Verify local season, water availability, and state suitability before sowing."
            )

        return CropRecommendationResult(
            top_3_crops=suggestions,
            confidence_status=confidence_status,
            uncertainty_warnings=warnings,
            out_of_range_features=ood_features,
            location_season_disclaimer=disclaimer,
            limitations=self.metadata.get("limitations", []),
            model_version=self.config["model_version"],
        )
