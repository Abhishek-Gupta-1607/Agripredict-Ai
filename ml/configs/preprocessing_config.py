"""
Centralized configuration for Phase 2: Data Validation, Cleaning, and Preprocessing.

All domain thresholds, unit conversions, crop name mappings, and split boundaries
are defined here so the pipeline is transparent, reproducible, and easy to audit.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
INTERIM_DATA_DIR = BASE_DIR / "data" / "interim"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts" / "preprocessing"


@dataclass(frozen=True)
class YieldPreprocessingConfig:
    """Configuration for Engine A (Crop Yield Prediction) preprocessing."""

    raw_filename: str = "crop_production.csv"

    # 10 major target crops from Section 6 mapped from raw dataset labels to clean names
    crop_name_mapping: Dict[str, str] = field(
        default_factory=lambda: {
            "Wheat": "Wheat",
            "Rice": "Rice",
            "Maize": "Maize",
            "Cotton(lint)": "Cotton",
            "Sugarcane": "Sugarcane",
            "Soyabean": "Soybean",
            "Groundnut": "Groundnut",
            "Rapeseed &Mustard": "Mustard",
            "Gram": "Chickpea",
            "Arhar/Tur": "Pigeon Pea",
        }
    )

    # State spelling standardizations observed during Phase 1 EDA
    state_name_mapping: Dict[str, str] = field(
        default_factory=lambda: {
            "Laddakh": "Ladakh",
        }
    )

    # Invalid / truncated district entries discovered during Phase 1 EDA
    invalid_state_district_pairs: Tuple[Tuple[str, str], ...] = (
        ("Punjab", "S"),        # Truncated district name (likely S.A.S. Nagar)
        ("Telangana", "DIU"),   # Geographic misassignment (Diu is not in Telangana)
    )

    # Incomplete year identified in Phase 1 (only 319 rows, Uttarakhand only)
    excluded_years: Tuple[str, ...] = ("2020-21",)

    # Unit conversion multipliers to normalize Production into metric Tonnes.
    # Cotton(lint) in Indian agricultural statistics: 1 bale = 170 kg = 0.17 tonnes.
    production_unit_to_tonnes: Dict[Tuple[str, str], float] = field(
        default_factory=lambda: {
            ("Cotton(lint)", "Bales"): 0.17,
        }
    )

    # Agronomic upper-bound ceilings (tonnes/hectare) to remove physically impossible
    # data-entry/unit errors identified in Phase 1 (rather than blind IQR/percentile capping).
    agronomic_max_yield_t_ha: Dict[str, float] = field(
        default_factory=lambda: {
            "Wheat": 10.0,
            "Rice": 15.0,
            "Maize": 20.0,
            "Cotton": 4.0,       # Lint yield in tonnes/ha
            "Sugarcane": 250.0,
            "Soybean": 8.0,
            "Groundnut": 10.0,
            "Mustard": 6.0,
            "Chickpea": 6.0,
            "Pigeon Pea": 6.0,
        }
    )

    # Time-based split boundaries using StartYear (e.g., "2015-16" -> 2015)
    # Train: 1997-2015 (~79.5%), Val: 2016-2017 (~10.1%), Test: 2018-2019 (~10.4%)
    train_end_year: int = 2015
    val_end_year: int = 2017

    categorical_features: Tuple[str, ...] = ("state", "district", "crop", "season")
    numerical_features: Tuple[str, ...] = ("area_hectares", "start_year")
    target_column: str = "yield_tonnes_per_hectare"


@dataclass(frozen=True)
class RecommendationPreprocessingConfig:
    """Configuration for Engine B (Crop Recommendation) preprocessing."""

    raw_filename: str = "Crop_recommendation.csv"
    feature_columns: Tuple[str, ...] = (
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
    )
    target_column: str = "label"

    # Physical/agronomic range checks for validation
    numeric_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "N": (0.0, 500.0),
            "P": (0.0, 500.0),
            "K": (0.0, 500.0),
            "temperature": (-10.0, 60.0),
            "humidity": (0.0, 100.0),
            "ph": (0.0, 14.0),
            "rainfall": (0.0, 5000.0),
        }
    )

    test_size: float = 0.20
    random_state: int = 42


@dataclass(frozen=True)
class WeatherValidationConfig:
    """Configuration for NASA POWER weather validation & cleaning."""

    raw_filename: str = "weather/nasa_power_daily.csv"
    numeric_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "T2M": (-20.0, 55.0),
            "T2M_MAX": (-15.0, 60.0),
            "T2M_MIN": (-30.0, 50.0),
            "PRECTOTCORR": (0.0, 1000.0),
            "RH2M": (0.0, 100.0),
        }
    )
