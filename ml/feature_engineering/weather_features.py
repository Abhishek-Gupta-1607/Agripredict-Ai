"""
Seasonal Weather Feature Aggregator (Punjab NASA POWER Sub-Module).

Aggregates daily weather observations into agricultural-season features
(Kharif: Jun-Oct of start_year; Rabi: Nov of start_year to Apr of start_year+1)
without ever leaking future weather into earlier seasons.
"""

from typing import Tuple
import numpy as np
import pandas as pd


def assign_agricultural_season_and_year(
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Map calendar dates to Indian Kharif and Rabi growing periods.

    - Kharif: June (6) through October (10) -> agricultural start_year = calendar year
    - Rabi:   November (11) through April (4) -> Nov/Dec belong to calendar year,
              Jan-Apr belong to (calendar year - 1)
    - May (5): Summer transition (excluded from Kharif/Rabi main seasons)
    """
    df = weather_df.copy()
    dt = pd.to_datetime(df["date"])
    df["month"] = dt.dt.month
    df["cal_year"] = dt.dt.year

    df["season"] = np.where(
        df["month"].isin([6, 7, 8, 9, 10]),
        "Kharif",
        np.where(df["month"].isin([11, 12, 1, 2, 3, 4]), "Rabi", "Summer"),
    )
    df["start_year"] = np.where(
        (df["season"] == "Rabi") & (df["month"].isin([1, 2, 3, 4])),
        df["cal_year"] - 1,
        df["cal_year"],
    )
    return df


def aggregate_seasonal_weather(
    weather_df: pd.DataFrame, rainy_day_threshold_mm: float = 2.5
) -> pd.DataFrame:
    """
    Aggregate daily weather into seasonal agricultural indicators per district.

    Features produced:
      - seasonal_rainfall_mm: total precipitation over the season
      - avg_temp_c: mean daily temperature (T2M)
      - avg_max_temp_c / avg_min_temp_c: seasonal thermal averages
      - avg_diurnal_temp_range_c: mean (T2M_MAX - T2M_MIN)
      - rainy_days: count of days with PRECTOTCORR >= threshold (IMD 2.5 mm/day)
      - avg_humidity_pct: seasonal mean RH2M
      - heat_stress_days: count of days with T2M_MAX >= 40.0 °C
    """
    df = assign_agricultural_season_and_year(weather_df)
    df = df[df["season"].isin(["Kharif", "Rabi"])].copy()
    df["diurnal_range"] = df["T2M_MAX"] - df["T2M_MIN"]
    df["is_rainy_day"] = (df["PRECTOTCORR"] >= rainy_day_threshold_mm).astype(int)
    df["is_heat_stress"] = (df["T2M_MAX"] >= 40.0).astype(int)
    df["state_norm"] = df["state"].astype(str).str.strip().str.title()
    df["district_norm"] = df["district"].astype(str).str.strip().str.title()

    agg = (
        df.groupby(["state_norm", "district_norm", "season", "start_year"], as_index=False)
        .agg(
            seasonal_rainfall_mm=("PRECTOTCORR", "sum"),
            avg_temp_c=("T2M", "mean"),
            avg_max_temp_c=("T2M_MAX", "mean"),
            avg_min_temp_c=("T2M_MIN", "mean"),
            avg_diurnal_temp_range_c=("diurnal_range", "mean"),
            rainy_days=("is_rainy_day", "sum"),
            avg_humidity_pct=("RH2M", "mean"),
            heat_stress_days=("is_heat_stress", "sum"),
            days_observed=("date", "count"),
        )
        .rename(columns={"state_norm": "state", "district_norm": "district"})
    )
    return agg
