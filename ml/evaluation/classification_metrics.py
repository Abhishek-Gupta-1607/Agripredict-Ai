"""
Classification evaluation utilities for Engine B (Crop Recommendation).
"""

from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute Accuracy, Macro Precision, Macro Recall, and Macro F1-score."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
    }


def build_classification_report_df(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]
) -> pd.DataFrame:
    """Return per-class precision, recall, F1, and support as a DataFrame."""
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label in class_names:
        stats = report_dict[label]
        rows.append(
            {
                "crop": label,
                "precision": round(float(stats["precision"]), 4),
                "recall": round(float(stats["recall"]), 4),
                "f1_score": round(float(stats["f1-score"]), 4),
                "support": int(stats["support"]),
            }
        )
    return pd.DataFrame(rows).sort_values("f1_score", ascending=True).reset_index(drop=True)


def build_confusion_matrix_df(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]
) -> pd.DataFrame:
    """Return labeled confusion matrix DataFrame."""
    cm = confusion_matrix(y_true, y_pred)
    return pd.DataFrame(cm, index=class_names, columns=class_names)
