"""
Engine B Feature Engineering: Crop Recommendation Classification.

Constructs domain-grounded soil nutrient ratios, NPK totals, pH acidity categories,
and climate interaction indices from (N, P, K, temperature, humidity, ph, rainfall).
All features are purely row-level transformations with zero target leakage.
"""

from typing import Tuple
import numpy as np
import pandas as pd


ENGINE_B_BASE_FEATURES: Tuple[str, ...] = (
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
)

ENGINE_B_ENGINEERED_NUMERIC: Tuple[str, ...] = (
    "npk_total",
    "n_to_p_ratio",
    "n_to_k_ratio",
    "p_to_k_ratio",
    "n_share",
    "p_share",
    "k_share",
    "temp_humidity_index",
    "moisture_supply_index",
    "ph_acidic_flag",
    "ph_neutral_flag",
    "ph_alkaline_flag",
)

ENGINE_B_ALL_FEATURES: Tuple[str, ...] = (
    ENGINE_B_BASE_FEATURES + ENGINE_B_ENGINEERED_NUMERIC
)


def engineer_recommendation_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create agronomic NPK and climate features on Crop Recommendation dataframe.

    Preserves `label` column if present in the input dataframe.
    """
    work = df.copy()

    # 1. Total macronutrient load & relative shares (+1.0 smoothing prevents div-by-zero)
    work["npk_total"] = work["N"] + work["P"] + work["K"]
    work["n_to_p_ratio"] = work["N"] / (work["P"] + 1.0)
    work["n_to_k_ratio"] = work["N"] / (work["K"] + 1.0)
    work["p_to_k_ratio"] = work["P"] / (work["K"] + 1.0)

    work["n_share"] = work["N"] / (work["npk_total"] + 1.0)
    work["p_share"] = work["P"] / (work["npk_total"] + 1.0)
    work["k_share"] = work["K"] / (work["npk_total"] + 1.0)

    # 2. Climate & moisture interaction indices
    work["temp_humidity_index"] = (work["temperature"] * work["humidity"]) / 100.0
    work["moisture_supply_index"] = work["rainfall"] * (work["humidity"] / 100.0)

    # 3. Soil pH domain categories (Acidic < 6.0, Neutral 6.0-7.5, Alkaline > 7.5)
    work["ph_acidic_flag"] = (work["ph"] < 6.0).astype(int)
    work["ph_neutral_flag"] = ((work["ph"] >= 6.0) & (work["ph"] <= 7.5)).astype(int)
    work["ph_alkaline_flag"] = (work["ph"] > 7.5).astype(int)

    cols = list(ENGINE_B_ALL_FEATURES)
    if "label" in work.columns:
        cols.append("label")
    return work[cols].copy()
