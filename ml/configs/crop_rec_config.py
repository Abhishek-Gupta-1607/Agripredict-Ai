"""
Configuration for Phase 5: Crop Recommendation Classification (Engine B).
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
REC_FEATURES_DIR = BASE_DIR / "data" / "processed" / "recommendation_features"
REC_CLEAN_DIR = BASE_DIR / "data" / "processed" / "recommendation"
FEATURE_PREP_PATH = (
    BASE_DIR / "ml" / "artifacts" / "feature_engineering" / "crop_rec_feature_preprocessor.joblib"
)
LABEL_ENCODER_PATH = (
    BASE_DIR / "ml" / "artifacts" / "preprocessing" / "crop_rec_label_encoder.joblib"
)
CROP_REC_ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts" / "crop_recommendation_model"
MODEL_RESULTS_DIR = BASE_DIR / "reports" / "model_results"
PHASE5_FIGURES_DIR = BASE_DIR / "reports" / "figures" / "phase5"

MODEL_VERSION = "v1.0.0"
RANDOM_STATE = 42

# Mapping from Crop_recommendation lowercase labels to Engine A yield crops where supported
ENGINE_A_YIELD_SUPPORTED_CROPS = {
    "rice": "Rice",
    "maize": "Maize",
    "chickpea": "Chickpea",
    "pigeonpeas": "Pigeon Pea",
    "cotton": "Cotton",
}
