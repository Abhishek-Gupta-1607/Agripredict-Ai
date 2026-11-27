"""
Visualization generators for Phase 5 Crop Recommendation Classification.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")


def plot_classifier_comparison(comparison_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Test Accuracy and Macro F1 across all 7 classifiers."""
    df_s = comparison_df.sort_values("test_macro_f1", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(
        data=df_s, y="model", x="test_accuracy", hue="model", legend=False, ax=axes[0], palette="viridis"
    )
    axes[0].set_title("Test Accuracy (Higher is Better)")
    axes[0].set_xlabel("Accuracy")
    axes[0].set_ylabel("")
    axes[0].set_xlim(max(0.0, float(df_s["test_accuracy"].min()) - 0.1), 1.02)

    sns.barplot(
        data=df_s, y="model", x="test_macro_f1", hue="model", legend=False, ax=axes[1], palette="crest"
    )
    axes[1].set_title("Test Macro F1-Score (Higher is Better)")
    axes[1].set_xlabel("Macro F1")
    axes[1].set_ylabel("")
    axes[1].set_xlim(max(0.0, float(df_s["test_macro_f1"].min()) - 0.1), 1.02)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm_df: pd.DataFrame, model_name: str, out_path: Path
) -> None:
    """Plot 22x22 labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title(f"{model_name}: Test Set Confusion Matrix (22 Crops)")
    ax.set_xlabel("Predicted Crop")
    ax.set_ylabel("Actual Crop")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(report_df: pd.DataFrame, model_name: str, out_path: Path) -> None:
    """Plot per-crop F1 scores."""
    df_s = report_df.sort_values("f1_score", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(df_s["crop"], df_s["f1_score"], color="#10b981")
    ax.set_xlim(0, 1.05)
    ax.set_title(f"{model_name}: Per-Crop Test F1-Score")
    ax.set_xlabel("F1-Score")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_classifier_feature_importance(
    importance_df: pd.DataFrame, model_name: str, out_path: Path
) -> None:
    """Plot feature importances for the winning crop recommender."""
    df_s = importance_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(df_s["feature"], df_s["importance"], color="#0284c7")
    ax.set_title(f"{model_name}: Feature Importances (19 Soil & Climate Features)")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
