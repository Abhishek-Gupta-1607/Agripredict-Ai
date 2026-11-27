"""
Regression evaluation metrics and grouped evaluation breakdowns for Engine A.
"""

from typing import Dict, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Weighted Absolute Percentage Error (WAPE = sum(|y - y_hat|) / sum(|y|)).

    Scale-independent metric well-suited when crops span 0.3 to 60+ t/ha.
    """
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)


def compute_safe_mape(
    y_true: np.ndarray, y_pred: np.ndarray, min_target: float = 0.1
) -> Dict[str, float]:
    """
    Compute MAPE (%) restricted to targets >= min_target to avoid division explosion
    near zero (e.g., very small yields < 0.1 t/ha).
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mask = y_true_arr >= min_target
    if not np.any(mask):
        return {"mape_pct": float("nan"), "mape_coverage_pct": 0.0}
    mape = float(np.mean(np.abs((y_true_arr[mask] - y_pred_arr[mask]) / y_true_arr[mask])) * 100.0)
    coverage = float(np.mean(mask) * 100.0)
    return {"mape_pct": mape, "mape_coverage_pct": coverage}


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute MAE, RMSE, R2, WAPE (%), and safe MAPE (%)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p))
    wape = compute_wape(y_t, y_p)
    safe_mape = compute_safe_mape(y_t, y_p)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "wape_pct": round(wape, 2),
        "mape_safe_pct": round(safe_mape["mape_pct"], 2),
        "mape_coverage_pct": round(safe_mape["mape_coverage_pct"], 2),
    }


def evaluate_by_group(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred: np.ndarray,
    group_col: str,
    min_samples: int = 1,
) -> pd.DataFrame:
    """Compute regression metrics broken down by crop, district, or year."""
    work = df[[group_col, y_true_col]].copy()
    work["y_pred"] = y_pred
    rows = []
    for grp_val, grp in work.groupby(group_col):
        if len(grp) < min_samples:
            continue
        metrics = compute_regression_metrics(
            grp[y_true_col].values, grp["y_pred"].values
        )
        rows.append(
            {
                group_col: grp_val,
                "n_samples": int(len(grp)),
                "mean_actual_yield": round(float(grp[y_true_col].mean()), 4),
                "mean_pred_yield": round(float(grp["y_pred"].mean()), 4),
                **metrics,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("n_samples", ascending=False).reset_index(drop=True)
    return out
