"""
Visualization generators for Phase 4 Yield Prediction Model evaluation.
Saves all publication-quality plots to reports/figures/phase4/.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")


def plot_model_comparison(
    comparison_df: pd.DataFrame, split_label: str, out_path: Path
) -> None:
    """Plot RMSE, MAE, and R2 across all compared regression models."""
    df_sorted = comparison_df.sort_values("rmse", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    sns.barplot(data=df_sorted, y="model", x="rmse", ax=axes[0], palette="viridis")
    axes[0].set_title(f"{split_label} RMSE (Lower is Better)")
    axes[0].set_xlabel("RMSE (tonnes/ha)")
    axes[0].set_ylabel("")

    sns.barplot(data=df_sorted, y="model", x="mae", ax=axes[1], palette="magma")
    axes[1].set_title(f"{split_label} MAE (Lower is Better)")
    axes[1].set_xlabel("MAE (tonnes/ha)")
    axes[1].set_ylabel("")

    sns.barplot(data=df_sorted, y="model", x="r2", ax=axes[2], palette="crest")
    axes[2].set_title(f"{split_label} R² (Higher is Better)")
    axes[2].set_xlabel("R² Score")
    axes[2].set_ylabel("")
    axes[2].set_xlim(min(0.0, float(df_sorted["r2"].min()) - 0.05), 1.02)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_path: Path
) -> None:
    """Plot Actual vs Predicted yield (full scale & cereal/pulse zoom <= 15 t/ha)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Full range (all 10 crops incl. Sugarcane)
    axes[0].scatter(y_true, y_pred, alpha=0.2, s=10, color="#0ea5e9")
    max_v = max(float(np.max(y_true)), float(np.max(y_pred)))
    axes[0].plot([0, max_v], [0, max_v], "r--", lw=1.5, label="Perfect Prediction (y=x)")
    axes[0].set_title(f"{model_name}: Actual vs Predicted (All 10 Crops)")
    axes[0].set_xlabel("Actual Yield (t/ha)")
    axes[0].set_ylabel("Predicted Yield (t/ha)")
    axes[0].legend()

    # Zoomed range (0-12 t/ha: cereals, pulses, oilseeds, cotton)
    mask = y_true <= 12.0
    axes[1].scatter(y_true[mask], y_pred[mask], alpha=0.2, s=10, color="#16a34a")
    axes[1].plot([0, 12], [0, 12], "r--", lw=1.5, label="Perfect Prediction (y=x)")
    axes[1].set_xlim(0, 12)
    axes[1].set_ylim(0, 12)
    axes[1].set_title(f"{model_name}: Zoomed (Non-Sugarcane Crops ≤ 12 t/ha)")
    axes[1].set_xlabel("Actual Yield (t/ha)")
    axes[1].set_ylabel("Predicted Yield (t/ha)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_path: Path
) -> None:
    """Plot residuals vs predicted values and residual distribution."""
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.2, s=10, color="#6366f1")
    axes[0].axhline(0.0, color="red", linestyle="--", lw=1.5)
    axes[0].set_title(f"{model_name}: Residuals vs Predicted")
    axes[0].set_xlabel("Predicted Yield (t/ha)")
    axes[0].set_ylabel("Residual (Actual - Predicted)")

    # Clip tails at 1st-99th percentile for clear histogram readability
    low, high = np.percentile(residuals, [1, 99])
    clipped = residuals[(residuals >= low) & (residuals <= high)]
    sns.histplot(clipped, bins=50, kde=True, ax=axes[1], color="#f59e0b")
    axes[1].axvline(0.0, color="red", linestyle="--", lw=1.5)
    axes[1].set_title(f"{model_name}: Residual Distribution (P1–P99)")
    axes[1].set_xlabel("Residual (t/ha)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(learning_df: pd.DataFrame, model_name: str, out_path: Path) -> None:
    """Plot chronological learning curve (Train vs Validation RMSE as training years grow)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        learning_df["train_rows"],
        learning_df["train_rmse"],
        marker="o",
        label="Training RMSE",
        color="#2563eb",
        lw=2,
    )
    ax.plot(
        learning_df["train_rows"],
        learning_df["val_rmse"],
        marker="s",
        label="Validation RMSE (2016–2017)",
        color="#dc2626",
        lw=2,
    )
    ax.set_title(f"{model_name}: Chronological Learning Curve")
    ax.set_xlabel("Number of Historical Training Samples")
    ax.set_ylabel("RMSE (tonnes/ha)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    importance_df: pd.DataFrame, model_name: str, out_path: Path, top_n: int = 20
) -> None:
    """Plot top N feature importances."""
    top = importance_df.head(top_n).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(top["feature"], top["importance"], color="#0d9488")
    ax.set_title(f"{model_name}: Top {top_n} Feature Importances")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_crop_wise_comparison(
    global_crop_df: pd.DataFrame,
    specific_crop_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Compare Global Model vs Crop-Specific Models per crop using WAPE (%) and R2."""
    merged = global_crop_df[["crop", "wape_pct", "r2"]].merge(
        specific_crop_df[["crop", "wape_pct", "r2"]],
        on="crop",
        suffixes=("_global", "_specific"),
    )
    merged = merged.sort_values("wape_pct_global", ascending=True)
    x = np.arange(len(merged))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    axes[0].bar(x - w / 2, merged["wape_pct_global"], width=w, label="Global Model", color="#3b82f6")
    axes[0].bar(x + w / 2, merged["wape_pct_specific"], width=w, label="Crop-Specific", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(merged["crop"], rotation=35, ha="right")
    axes[0].set_ylabel("WAPE (%) — Lower is Better")
    axes[0].set_title("Per-Crop WAPE (%): Global vs Crop-Specific")
    axes[0].legend()

    axes[1].bar(x - w / 2, merged["r2_global"], width=w, label="Global Model", color="#3b82f6")
    axes[1].bar(x + w / 2, merged["r2_specific"], width=w, label="Crop-Specific", color="#10b981")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(merged["crop"], rotation=35, ha="right")
    axes[1].set_ylabel("R² Score — Higher is Better")
    axes[1].set_title("Per-Crop R²: Global vs Crop-Specific")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_year_wise_performance(year_df: pd.DataFrame, out_path: Path) -> None:
    """Plot MAE and WAPE across evaluation years."""
    df_s = year_df.sort_values("start_year")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(df_s["start_year"], df_s["mae"], marker="o", lw=2, color="#2563eb")
    axes[0].set_title("Year-Wise MAE (Val & Test)")
    axes[0].set_xlabel("Agricultural Start Year")
    axes[0].set_ylabel("MAE (tonnes/ha)")
    axes[0].set_xticks(df_s["start_year"])

    axes[1].plot(df_s["start_year"], df_s["wape_pct"], marker="s", lw=2, color="#d97706")
    axes[1].set_title("Year-Wise WAPE (%) (Val & Test)")
    axes[1].set_xlabel("Agricultural Start Year")
    axes[1].set_ylabel("WAPE (%)")
    axes[1].set_xticks(df_s["start_year"])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
