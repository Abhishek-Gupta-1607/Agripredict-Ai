"""
Data Cleaning Module for AgriPredict AI.

Implements transparent, reproducible cleaning steps with an explicit audit log
of every transformation and dropped/modified record count. Raw data is never mutated.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from ml.configs.preprocessing_config import (
    RecommendationPreprocessingConfig,
    YieldPreprocessingConfig,
)


@dataclass
class CleaningStepRecord:
    """Single logged action during data cleaning."""

    step: str
    rows_before: int
    rows_after: int
    rows_removed: int
    reason: str


@dataclass
class CleaningAuditLog:
    """Audit trail recording every cleaning decision."""

    dataset_name: str
    steps: List[CleaningStepRecord] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def log_step(
        self, step: str, rows_before: int, rows_after: int, reason: str
    ) -> None:
        self.steps.append(
            CleaningStepRecord(
                step=step,
                rows_before=rows_before,
                rows_after=rows_after,
                rows_removed=rows_before - rows_after,
                reason=reason,
            )
        )

    def add_note(self, note: str) -> None:
        self.notes.append(note)

    def to_dict(self) -> Dict:
        return {
            "dataset_name": self.dataset_name,
            "steps": [
                {
                    "step": s.step,
                    "rows_before": s.rows_before,
                    "rows_after": s.rows_after,
                    "rows_removed": s.rows_removed,
                    "reason": s.reason,
                }
                for s in self.steps
            ],
            "notes": self.notes,
        }


def compute_yield_safely(
    production_tonnes: pd.Series, area_hectares: pd.Series
) -> pd.Series:
    """
    Compute yield_tonnes_per_hectare = production_tonnes / area_hectares safely.

    Returns NaN wherever area_hectares <= 0 or inputs are missing.
    """
    area_safe = area_hectares.where(area_hectares > 0, np.nan)
    return production_tonnes / area_safe


def parse_start_year(year_series: pd.Series) -> pd.Series:
    """Parse agricultural year strings like '2001-02' into integer start year 2001."""
    return pd.to_numeric(
        year_series.astype(str).str.strip().str.split("-").str[0], errors="coerce"
    ).astype("Int64")


def _standardize_text_column(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def clean_crop_production(
    df: pd.DataFrame, config: Optional[YieldPreprocessingConfig] = None
) -> Tuple[pd.DataFrame, CleaningAuditLog]:
    """
    Clean raw crop_production DataFrame for Engine A (10 major target crops).

    Steps:
      1. Copy dataframe (never mutate raw input) and remove exact duplicates.
      2. Standardize whitespace in string columns.
      3. Filter to the 10 target crops and map to standardized crop names.
      4. Remove incomplete agricultural years (e.g., '2020-21').
      5. Drop rows with missing Crop, Season, Area, or Production, or Area <= 0.
         (Prevents masked NaN-production rows that had Yield == 0.0.)
      6. Drop rows with Production <= 0 (unreported/invalid district zero totals).
      7. Convert Cotton(lint) Production from Bales to Tonnes (1 bale = 0.17 t)
         and verify all remaining rows use Tonnes units.
      8. Recompute yield_tonnes_per_hectare = production_tonnes / area_hectares.
      9. Standardize State/District/Season names and drop verified invalid pairs.
     10. Remove physically impossible yield outliers using crop agronomic ceilings.
    """
    cfg = config or YieldPreprocessingConfig()
    audit = CleaningAuditLog(dataset_name="crop_production")
    work = df.copy()

    # 1. Remove exact duplicates
    n0 = len(work)
    work = work.drop_duplicates().reset_index(drop=True)
    audit.log_step("drop_exact_duplicates", n0, len(work), "Remove exact duplicate rows.")

    # 2. Strip whitespace on key categorical fields (preserve NaNs first)
    for col in ["State", "District", "Crop", "Year", "Season", "Area Units", "Production Units"]:
        mask = work[col].notna()
        work.loc[mask, col] = _standardize_text_column(work.loc[mask, col])

    # 3. Filter to the 10 target crops
    n_before = len(work)
    work = work[work["Crop"].isin(cfg.crop_name_mapping.keys())].copy()
    audit.log_step(
        "filter_target_crops",
        n_before,
        len(work),
        f"Retain only the {len(cfg.crop_name_mapping)} major target crops.",
    )

    # 4. Exclude incomplete years
    n_before = len(work)
    work = work[~work["Year"].isin(cfg.excluded_years)].copy()
    audit.log_step(
        "exclude_incomplete_years",
        n_before,
        len(work),
        f"Exclude incomplete years {list(cfg.excluded_years)} (319 rows, single state).",
    )

    # 5. Drop rows with missing critical fields or invalid Area <= 0
    n_before = len(work)
    work = work.dropna(subset=["State", "District", "Crop", "Year", "Season", "Area", "Production"])
    work = work[work["Area"] > 0].copy()
    audit.log_step(
        "drop_missing_and_invalid_area",
        n_before,
        len(work),
        "Drop missing Crop/Season/Area/Production (prevents masked Yield=0.0) and Area <= 0.",
    )

    # 6. Drop zero/negative production
    n_before = len(work)
    work = work[work["Production"] > 0].copy()
    audit.log_step(
        "drop_non_positive_production",
        n_before,
        len(work),
        "Drop Production <= 0 (e.g., large-area rows with unreported zero production).",
    )

    # 7. Unit conversion to Tonnes (Cotton Bales -> Tonnes)
    work["production_tonnes"] = work["Production"].astype(float)
    work["production_unit_standardized"] = work["Production Units"]
    for (raw_crop, raw_unit), multiplier in cfg.production_unit_to_tonnes.items():
        unit_mask = (work["Crop"] == raw_crop) & (work["Production Units"] == raw_unit)
        converted_count = int(unit_mask.sum())
        if converted_count > 0:
            work.loc[unit_mask, "production_tonnes"] = (
                work.loc[unit_mask, "Production"] * multiplier
            )
            work.loc[unit_mask, "production_unit_standardized"] = "Tonnes"
            audit.add_note(
                f"Converted {converted_count} '{raw_crop}' rows from {raw_unit} to Tonnes (factor={multiplier})."
            )

    n_before = len(work)
    work = work[work["production_unit_standardized"] == "Tonnes"].copy()
    audit.log_step(
        "verify_tonnes_units",
        n_before,
        len(work),
        "Ensure all records are standardized to Tonnes.",
    )

    # 8. Standardize names & compute yield_tonnes_per_hectare safely
    work["crop"] = work["Crop"].map(cfg.crop_name_mapping)
    work["state"] = work["State"].replace(cfg.state_name_mapping).str.title()
    work["district"] = work["District"].str.title()
    work["season"] = work["Season"].str.title()
    work["area_hectares"] = work["Area"].astype(float)
    work["start_year"] = parse_start_year(work["Year"]).astype(int)
    work["yield_tonnes_per_hectare"] = compute_yield_safely(
        work["production_tonnes"], work["area_hectares"]
    )

    # 9. Drop verified invalid state-district pairs
    n_before = len(work)
    invalid_mask = pd.Series(False, index=work.index)
    for st, dist in cfg.invalid_state_district_pairs:
        invalid_mask |= (work["state"].str.lower() == st.lower()) & (
            work["district"].str.lower() == dist.lower()
        )
    work = work[~invalid_mask].copy()
    audit.log_step(
        "drop_invalid_districts",
        n_before,
        len(work),
        f"Drop verified invalid/truncated district entries: {list(cfg.invalid_state_district_pairs)}.",
    )

    # 10. Remove physically impossible yield outliers per crop
    n_before = len(work)
    max_allowed = work["crop"].map(cfg.agronomic_max_yield_t_ha)
    outlier_mask = work["yield_tonnes_per_hectare"] > max_allowed
    outlier_breakdown = work.loc[outlier_mask, "crop"].value_counts().to_dict()
    if outlier_breakdown:
        audit.add_note(
            f"Removed extreme yield outliers (> agronomic ceiling) by crop: {outlier_breakdown}"
        )
    work = work[~outlier_mask].copy()
    audit.log_step(
        "remove_agronomic_outliers",
        n_before,
        len(work),
        "Remove physically impossible data-entry errors exceeding crop agronomic ceilings.",
    )

    final_cols = [
        "state",
        "district",
        "crop",
        "season",
        "start_year",
        "area_hectares",
        "production_tonnes",
        "yield_tonnes_per_hectare",
    ]
    work = work[final_cols].reset_index(drop=True)
    return work, audit


def clean_crop_recommendation(
    df: pd.DataFrame, config: Optional[RecommendationPreprocessingConfig] = None
) -> Tuple[pd.DataFrame, CleaningAuditLog]:
    """
    Clean Crop Recommendation dataset for Engine B.

    Steps:
      1. Copy dataframe and drop exact duplicates.
      2. Drop any rows with missing features or target label.
      3. Standardize label formatting (lowercase, stripped).
      4. Enforce physical validity bounds (e.g., humidity 0-100, pH 0-14, non-negative NPK/rainfall).
    """
    cfg = config or RecommendationPreprocessingConfig()
    audit = CleaningAuditLog(dataset_name="Crop_recommendation")
    work = df.copy()

    n0 = len(work)
    work = work.drop_duplicates().reset_index(drop=True)
    audit.log_step("drop_exact_duplicates", n0, len(work), "Remove exact duplicate rows.")

    req = list(cfg.feature_columns) + [cfg.target_column]
    n_before = len(work)
    work = work.dropna(subset=req).copy()
    audit.log_step("drop_missing", n_before, len(work), "Drop rows with missing values.")

    work[cfg.target_column] = work[cfg.target_column].astype(str).str.strip().str.lower()

    n_before = len(work)
    valid_mask = pd.Series(True, index=work.index)
    for col, (low, high) in cfg.numeric_bounds.items():
        valid_mask &= (work[col] >= low) & (work[col] <= high)
    work = work[valid_mask].reset_index(drop=True)
    audit.log_step(
        "enforce_physical_bounds",
        n_before,
        len(work),
        "Ensure NPK, temperature, humidity, pH, and rainfall are within valid physical bounds.",
    )

    return work, audit
