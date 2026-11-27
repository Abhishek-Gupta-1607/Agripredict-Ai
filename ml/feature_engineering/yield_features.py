"""
Engine A Feature Engineering: Crop Yield Prediction.

Builds strictly causal (leakage-free) historical yield features, area scale
features, and agronomic crop-season / state-crop interaction features.

CRITICAL ANTI-LEAKAGE GUARANTEE:
- `production_tonnes` is NEVER included in output features (yield = production / area).
- Every historical statistic at year `t` uses ONLY records with `start_year < t`.
- Future records (`start_year >= t`) never contribute to features for year `t`.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


ENGINE_A_NUMERIC_FEATURES: Tuple[str, ...] = (
    "area_hectares",
    "log_area_hectares",
    "start_year",
    "years_since_1997",
    "prev_year_yield",
    "has_prev_year_yield",
    "hist_district_crop_season_mean",
    "hist_district_crop_season_std",
    "hist_rolling_3yr_yield",
    "hist_state_crop_season_mean",
    "hist_crop_mean",
    "hist_district_vs_state_ratio",
    "area_vs_hist_district_ratio",
    "hist_years_observed",
)

ENGINE_A_CATEGORICAL_FEATURES: Tuple[str, ...] = (
    "state",
    "district",
    "crop",
    "season",
    "crop_season",
    "state_crop",
)

ENGINE_A_TARGET: str = "yield_tonnes_per_hectare"


def _build_strictly_causal_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly past-only (`start_year < t`) historical features on a combined
    chronological dataframe (train + val + test) WITHOUT using any year >= t.

    Note: Combining splits ONLY to look up strictly earlier years (`< t`) preserves
    real-world causality (e.g., predicting 2018 may reference observed 2017 yield,
    never 2018 or 2019). `production_tonnes` is dropped before returning features.
    """
    work = df.copy()
    work = work.sort_values(
        ["state", "district", "crop", "season", "start_year"]
    ).reset_index(drop=True)

    # 1. Exact previous-year (t - 1) yield for the same (state, district, crop, season)
    lookup_prev = work[
        ["state", "district", "crop", "season", "start_year", "yield_tonnes_per_hectare"]
    ].copy()
    lookup_prev["start_year"] = lookup_prev["start_year"] + 1
    lookup_prev = lookup_prev.rename(
        columns={"yield_tonnes_per_hectare": "prev_year_yield_exact"}
    )
    work = work.merge(
        lookup_prev,
        on=["state", "district", "crop", "season", "start_year"],
        how="left",
    )

    # 2. Expanding & rolling historical stats at (state, district, crop, season) using shift(1)
    grp_dcs = work.groupby(["state", "district", "crop", "season"], sort=False)
    work["hist_dcs_mean_raw"] = grp_dcs["yield_tonnes_per_hectare"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    work["hist_dcs_std_raw"] = grp_dcs["yield_tonnes_per_hectare"].transform(
        lambda s: s.shift(1).expanding(min_periods=2).std()
    )
    work["hist_rolling_3yr_raw"] = grp_dcs["yield_tonnes_per_hectare"].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    work["hist_years_observed"] = grp_dcs["yield_tonnes_per_hectare"].transform(
        lambda s: s.shift(1).expanding(min_periods=0).count()
    )
    work["hist_dcs_area_mean"] = grp_dcs["area_hectares"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    # 3. Year-level aggregates strictly < t for (state, crop, season) and (crop)
    # First aggregate per year so multiple districts in the same year t NEVER leak into year t!
    scs_yr = (
        work.groupby(["state", "crop", "season", "start_year"], as_index=False)
        .agg(
            scs_yield_sum=("yield_tonnes_per_hectare", "sum"),
            scs_yield_cnt=("yield_tonnes_per_hectare", "count"),
        )
        .sort_values(["state", "crop", "season", "start_year"])
    )
    scs_grp = scs_yr.groupby(["state", "crop", "season"], sort=False)
    scs_yr["cum_sum_prev"] = scs_grp["scs_yield_sum"].cumsum() - scs_yr["scs_yield_sum"]
    scs_yr["cum_cnt_prev"] = scs_grp["scs_yield_cnt"].cumsum() - scs_yr["scs_yield_cnt"]
    scs_yr["hist_state_crop_season_mean"] = np.where(
        scs_yr["cum_cnt_prev"] > 0,
        scs_yr["cum_sum_prev"] / scs_yr["cum_cnt_prev"],
        np.nan,
    )
    work = work.merge(
        scs_yr[
            [
                "state",
                "crop",
                "season",
                "start_year",
                "hist_state_crop_season_mean",
            ]
        ],
        on=["state", "crop", "season", "start_year"],
        how="left",
    )

    crop_yr = (
        work.groupby(["crop", "start_year"], as_index=False)
        .agg(
            c_yield_sum=("yield_tonnes_per_hectare", "sum"),
            c_yield_cnt=("yield_tonnes_per_hectare", "count"),
        )
        .sort_values(["crop", "start_year"])
    )
    crop_grp = crop_yr.groupby("crop", sort=False)
    crop_yr["cum_sum_prev"] = crop_grp["c_yield_sum"].cumsum() - crop_yr["c_yield_sum"]
    crop_yr["cum_cnt_prev"] = crop_grp["c_yield_cnt"].cumsum() - crop_yr["c_yield_cnt"]
    crop_yr["hist_crop_mean"] = np.where(
        crop_yr["cum_cnt_prev"] > 0,
        crop_yr["cum_sum_prev"] / crop_yr["cum_cnt_prev"],
        np.nan,
    )
    work = work.merge(
        crop_yr[["crop", "start_year", "hist_crop_mean"]],
        on=["crop", "start_year"],
        how="left",
    )

    # 4. Hierarchical causal fallback (only using strictly past statistics < t)
    work["has_prev_year_yield"] = work["prev_year_yield_exact"].notna().astype(int)
    work["hist_district_crop_season_mean"] = (
        work["hist_dcs_mean_raw"]
        .fillna(work["hist_state_crop_season_mean"])
        .fillna(work["hist_crop_mean"])
    )
    work["prev_year_yield"] = (
        work["prev_year_yield_exact"]
        .fillna(work["hist_dcs_mean_raw"])
        .fillna(work["hist_state_crop_season_mean"])
        .fillna(work["hist_crop_mean"])
    )
    work["hist_rolling_3yr_yield"] = (
        work["hist_rolling_3yr_raw"]
        .fillna(work["hist_district_crop_season_mean"])
    )
    work["hist_district_crop_season_std"] = work["hist_dcs_std_raw"].fillna(0.0)

    # 5. Relative & scale-engineered features
    work["log_area_hectares"] = np.log1p(work["area_hectares"])
    work["years_since_1997"] = work["start_year"] - 1997
    work["crop_season"] = work["crop"] + "__" + work["season"]
    work["state_crop"] = work["state"] + "__" + work["crop"]

    work["hist_district_vs_state_ratio"] = np.where(
        work["hist_state_crop_season_mean"] > 0,
        work["hist_district_crop_season_mean"] / work["hist_state_crop_season_mean"],
        1.0,
    )
    work["area_vs_hist_district_ratio"] = np.where(
        work["hist_dcs_area_mean"] > 0,
        work["area_hectares"] / work["hist_dcs_area_mean"],
        1.0,
    )

    # Drop temporary raw helper columns & NEVER expose production_tonnes as a feature
    keep_cols = (
        list(ENGINE_A_CATEGORICAL_FEATURES)
        + list(ENGINE_A_NUMERIC_FEATURES)
        + [ENGINE_A_TARGET]
    )
    return work[keep_cols].copy()


def engineer_yield_features_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate Engine A features across chronological train, val, and test splits
    with zero target leakage.
    """
    t_tr = train_df.copy()
    t_va = val_df.copy()
    t_te = test_df.copy()
    t_tr["_split"] = "train"
    t_va["_split"] = "val"
    t_te["_split"] = "test"

    combined = pd.concat([t_tr, t_va, t_te], ignore_index=True)
    # Preserve split tag aligned by composite primary key
    split_map = combined.set_index(
        ["state", "district", "crop", "season", "start_year"]
    )["_split"]

    engineered = _build_strictly_causal_history(
        combined.drop(columns=["_split"])
    )
    keys = list(
        zip(
            engineered["state"],
            engineered["district"],
            engineered["crop"],
            engineered["season"],
            engineered["start_year"],
        )
    )
    engineered["_split"] = [split_map.loc[k] for k in keys]

    out_train = (
        engineered[engineered["_split"] == "train"]
        .drop(columns=["_split"])
        .reset_index(drop=True)
    )
    out_val = (
        engineered[engineered["_split"] == "val"]
        .drop(columns=["_split"])
        .reset_index(drop=True)
    )
    out_test = (
        engineered[engineered["_split"] == "test"]
        .drop(columns=["_split"])
        .reset_index(drop=True)
    )
    return out_train, out_val, out_test


def build_single_inference_yield_features(
    state: str,
    district: str,
    crop: str,
    season: str,
    start_year: int,
    area_hectares: float,
    historical_reference_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build Engine A features for a single inference request using strictly past records
    (`start_year < request.start_year`) from the historical reference table.
    """
    past = historical_reference_df[
        historical_reference_df["start_year"] < start_year
    ].copy()

    dcs = past[
        (past["state"] == state)
        & (past["district"] == district)
        & (past["crop"] == crop)
        & (past["season"] == season)
    ].sort_values("start_year")

    scs = past[
        (past["state"] == state)
        & (past["crop"] == crop)
        & (past["season"] == season)
    ]
    crp = past[past["crop"] == crop]

    prev_row = dcs[dcs["start_year"] == start_year - 1]
    has_prev = int(len(prev_row) > 0)
    prev_exact = float(prev_row["yield_tonnes_per_hectare"].iloc[0]) if has_prev else np.nan

    dcs_mean = float(dcs["yield_tonnes_per_hectare"].mean()) if len(dcs) > 0 else np.nan
    dcs_std = float(dcs["yield_tonnes_per_hectare"].std()) if len(dcs) >= 2 else 0.0
    rolling_3yr = (
        float(dcs["yield_tonnes_per_hectare"].tail(3).mean())
        if len(dcs) > 0
        else np.nan
    )
    scs_mean = float(scs["yield_tonnes_per_hectare"].mean()) if len(scs) > 0 else np.nan
    crp_mean = float(crp["yield_tonnes_per_hectare"].mean()) if len(crp) > 0 else np.nan
    dcs_area_mean = float(dcs["area_hectares"].mean()) if len(dcs) > 0 else np.nan

    hist_dcs_mean = (
        dcs_mean if not np.isnan(dcs_mean)
        else (scs_mean if not np.isnan(scs_mean) else crp_mean)
    )
    prev_val = prev_exact if not np.isnan(prev_exact) else hist_dcs_mean
    roll_val = rolling_3yr if not np.isnan(rolling_3yr) else hist_dcs_mean

    dist_vs_state = (
        hist_dcs_mean / scs_mean
        if (not np.isnan(scs_mean) and scs_mean > 0 and not np.isnan(hist_dcs_mean))
        else 1.0
    )
    area_ratio = (
        area_hectares / dcs_area_mean
        if (not np.isnan(dcs_area_mean) and dcs_area_mean > 0)
        else 1.0
    )

    row = {
        "state": state,
        "district": district,
        "crop": crop,
        "season": season,
        "crop_season": f"{crop}__{season}",
        "state_crop": f"{state}__{crop}",
        "area_hectares": float(area_hectares),
        "log_area_hectares": float(np.log1p(area_hectares)),
        "start_year": int(start_year),
        "years_since_1997": int(start_year - 1997),
        "prev_year_yield": prev_val,
        "has_prev_year_yield": has_prev,
        "hist_district_crop_season_mean": hist_dcs_mean,
        "hist_district_crop_season_std": dcs_std,
        "hist_rolling_3yr_yield": roll_val,
        "hist_state_crop_season_mean": scs_mean,
        "hist_crop_mean": crp_mean,
        "hist_district_vs_state_ratio": dist_vs_state,
        "area_vs_hist_district_ratio": area_ratio,
        "hist_years_observed": int(len(dcs)),
    }
    return pd.DataFrame([row])
