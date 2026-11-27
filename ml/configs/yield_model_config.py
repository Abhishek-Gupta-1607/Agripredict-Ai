"""
Configuration for Phase 4: Crop Yield Prediction Model (Engine A).
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
YIELD_FEATURES_DIR = BASE_DIR / "data" / "processed" / "yield_features"
RAW_CLEAN_YIELD_DIR = BASE_DIR / "data" / "processed" / "yield"
FEATURE_PREP_PATH = (
    BASE_DIR / "ml" / "artifacts" / "feature_engineering" / "yield_feature_preprocessor.joblib"
)
YIELD_ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts" / "yield_model"
MODEL_RESULTS_DIR = BASE_DIR / "reports" / "model_results"
PHASE4_FIGURES_DIR = BASE_DIR / "reports" / "figures" / "phase4"

MODEL_VERSION = "v1.0.0"
RANDOM_STATE = 42
