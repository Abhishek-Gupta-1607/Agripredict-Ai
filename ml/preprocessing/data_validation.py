"""
Data Validation Module for AgriPredict AI.

Provides schema, null, duplicate, unit, and range validation checks
for all datasets before cleaning or model preprocessing.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple
import pandas as pd

from ml.configs.preprocessing_config import (
    RecommendationPreprocessingConfig,
    WeatherValidationConfig,
)


@dataclass
class ValidationIssue:
    """Represents a single validation finding."""

    check_name: str
    severity: str  # "ERROR" | "WARNING" | "INFO"
    message: str
    affected_rows: int = 0


@dataclass
class ValidationReport:
    """Structured report returned by dataset validators."""

    dataset_name: str
    row_count: int
    column_count: int
    is_valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)

    def add_issue(
        self, check_name: str, severity: str, message: str, affected_rows: int = 0
    ) -> None:
        self.issues.append(
            ValidationIssue(
                check_name=check_name,
                severity=severity,
                message=message,
                affected_rows=affected_rows,
            )
        )
        if severity == "ERROR":
            self.is_valid = False

    def to_dict(self) -> Dict:
        return {
            "dataset_name": self.dataset_name,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "is_valid": self.is_valid,
            "issues": [
                {
                    "check_name": i.check_name,
                    "severity": i.severity,
                    "message": i.message,
                    "affected_rows": i.affected_rows,
                }
                for i in self.issues
            ],
        }


def _check_required_columns(
    df: pd.DataFrame, required_columns: Iterable[str], report: ValidationReport
) -> bool:
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        report.add_issue(
            "required_columns",
            "ERROR",
            f"Missing required columns: {missing_cols}",
            affected_rows=len(df),
        )
        return False
    return True


def _check_numeric_bounds(
    df: pd.DataFrame,
    bounds: Dict[str, Tuple[float, float]],
    report: ValidationReport,
) -> None:
    for col, (low, high) in bounds.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        non_numeric = int(series.isna().sum() - df[col].isna().sum())
        if non_numeric > 0:
            report.add_issue(
                f"numeric_type_{col}",
                "ERROR",
                f"Column '{col}' has {non_numeric} non-numeric values.",
                affected_rows=non_numeric,
            )
        out_of_bounds = int(((series < low) | (series > high)).sum())
        if out_of_bounds > 0:
            report.add_issue(
                f"range_{col}",
                "WARNING",
                f"Column '{col}' has {out_of_bounds} values outside [{low}, {high}].",
                affected_rows=out_of_bounds,
            )


def validate_crop_production_df(df: pd.DataFrame) -> ValidationReport:
    """Validate raw or interim crop production DataFrame."""
    report = ValidationReport(
        dataset_name="crop_production",
        row_count=len(df),
        column_count=len(df.columns),
        is_valid=True,
    )
    required = [
        "State",
        "District",
        "Crop",
        "Year",
        "Season",
        "Area",
        "Area Units",
        "Production",
        "Production Units",
        "Yield",
    ]
    if not _check_required_columns(df, required, report):
        return report

    if df.empty:
        report.add_issue("non_empty", "ERROR", "Dataset is empty.")
        return report

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        report.add_issue(
            "duplicates", "WARNING", f"Found {dup_count} exact duplicate rows.", dup_count
        )

    for col in ["Crop", "Season", "Area", "Production", "Yield"]:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            report.add_issue(
                f"missing_{col}",
                "WARNING",
                f"Column '{col}' has {null_count} missing values.",
                null_count,
            )

    invalid_area = int((df["Area"] <= 0).sum())
    if invalid_area > 0:
        report.add_issue(
            "invalid_area",
            "WARNING",
            f"Found {invalid_area} rows with Area <= 0.",
            invalid_area,
        )

    zero_prod = int((df["Production"] == 0).sum())
    if zero_prod > 0:
        report.add_issue(
            "zero_production",
            "WARNING",
            f"Found {zero_prod} rows with Production == 0.",
            zero_prod,
        )

    masked_zero = int((df["Production"].isna() & (df["Yield"] == 0)).sum())
    if masked_zero > 0:
        report.add_issue(
            "masked_missing_production",
            "WARNING",
            f"Found {masked_zero} rows where Production is NaN but Yield == 0.0.",
            masked_zero,
        )

    non_hectare = int((df["Area Units"] != "Hectare").sum())
    if non_hectare > 0:
        report.add_issue(
            "area_units",
            "ERROR",
            f"Found {non_hectare} rows with Area Units != 'Hectare'.",
            non_hectare,
        )

    return report


def validate_crop_recommendation_df(
    df: pd.DataFrame, config: Optional[RecommendationPreprocessingConfig] = None
) -> ValidationReport:
    """Validate raw Crop Recommendation DataFrame."""
    cfg = config or RecommendationPreprocessingConfig()
    report = ValidationReport(
        dataset_name="Crop_recommendation",
        row_count=len(df),
        column_count=len(df.columns),
        is_valid=True,
    )
    required = list(cfg.feature_columns) + [cfg.target_column]
    if not _check_required_columns(df, required, report):
        return report

    if df.empty:
        report.add_issue("non_empty", "ERROR", "Dataset is empty.")
        return report

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        report.add_issue(
            "duplicates", "WARNING", f"Found {dup_count} exact duplicate rows.", dup_count
        )

    null_total = int(df[required].isna().sum().sum())
    if null_total > 0:
        report.add_issue(
            "missing_values", "WARNING", f"Found {null_total} missing cells.", null_total
        )

    _check_numeric_bounds(df, cfg.numeric_bounds, report)
    return report


def validate_weather_df(
    df: pd.DataFrame, config: Optional[WeatherValidationConfig] = None
) -> ValidationReport:
    """Validate NASA POWER daily weather DataFrame."""
    cfg = config or WeatherValidationConfig()
    report = ValidationReport(
        dataset_name="nasa_power_daily",
        row_count=len(df),
        column_count=len(df.columns),
        is_valid=True,
    )
    required = [
        "date",
        "T2M",
        "T2M_MAX",
        "T2M_MIN",
        "PRECTOTCORR",
        "RH2M",
        "state",
        "district",
        "latitude",
        "longitude",
    ]
    if not _check_required_columns(df, required, report):
        return report

    if df.empty:
        report.add_issue("non_empty", "ERROR", "Dataset is empty.")
        return report

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(parsed_dates.isna().sum())
    if bad_dates > 0:
        report.add_issue(
            "invalid_dates", "ERROR", f"Found {bad_dates} unparseable dates.", bad_dates
        )

    temp_inversion = int((df["T2M_MIN"] > df["T2M_MAX"]).sum())
    if temp_inversion > 0:
        report.add_issue(
            "temp_inversion",
            "ERROR",
            f"Found {temp_inversion} rows with T2M_MIN > T2M_MAX.",
            temp_inversion,
        )

    _check_numeric_bounds(df, cfg.numeric_bounds, report)
    return report
