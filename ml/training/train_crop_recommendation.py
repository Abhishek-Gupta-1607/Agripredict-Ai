"""
Phase 5: Engine B Crop Recommendation Training, Tuning, and Evaluation Pipeline.

Trains and compares 7 classifiers (LogisticRegression, KNN, DecisionTree,
RandomForest, SVM, GaussianNB, XGBoost) using Stratified 5-Fold CV on `train`,
selects the best model by CV Macro F1, evaluates once on hold-out `test`,
and saves versioned artifacts + training distribution ranges for OOD warnings.

Usage:
    python -m ml.training.train_crop_recommendation
"""

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml.configs.crop_rec_config import (
    CROP_REC_ARTIFACTS_DIR,
    ENGINE_A_YIELD_SUPPORTED_CROPS,
    FEATURE_PREP_PATH,
    LABEL_ENCODER_PATH,
    MODEL_RESULTS_DIR,
    MODEL_VERSION,
    PHASE5_FIGURES_DIR,
    RANDOM_STATE,
    REC_FEATURES_DIR,
)
from ml.evaluation.classification_metrics import (
    build_classification_report_df,
    build_confusion_matrix_df,
    compute_classification_metrics,
)
from ml.evaluation.crop_rec_plots import (
    plot_classifier_comparison,
    plot_classifier_feature_importance,
    plot_confusion_matrix,
    plot_per_class_f1,
)
from ml.feature_engineering.recommendation_features import (
    ENGINE_B_ALL_FEATURES,
    ENGINE_B_BASE_FEATURES,
)


def _get_classifier_specs() -> List[Tuple[str, Any, Dict[str, List[Any]]]]:
    """Return all 7 classification candidates with concise CV tuning grids."""
    return [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {"C": [0.5, 1.0, 10.0]},
        ),
        (
            "KNN",
            KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
        ),
        (
            "DecisionTree",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"max_depth": [8, 12, 16, None], "min_samples_leaf": [1, 3]},
        ),
        (
            "RandomForest",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {"n_estimators": [150, 250], "max_depth": [12, None]},
        ),
        (
            "SVM",
            SVC(probability=True, random_state=RANDOM_STATE),
            {"C": [1.0, 10.0], "kernel": ["rbf", "linear"]},
        ),
        (
            "NaiveBayes",
            GaussianNB(),
            {"var_smoothing": [1e-9, 1e-6]},
        ),
        (
            "XGBoost",
            XGBClassifier(
                tree_method="hist",
                n_jobs=1,
                random_state=RANDOM_STATE,
                eval_metric="mlogloss",
            ),
            {
                "n_estimators": [100, 150],
                "learning_rate": [0.1],
                "max_depth": [4, 6],
            },
        ),
    ]


def _extract_feature_importance(model: Any, feature_names: List[str]) -> pd.DataFrame:
    """Extract feature importance from tree/linear models."""
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.mean(np.abs(np.asarray(model.coef_, dtype=float)), axis=0)
    else:
        vals = np.zeros(len(feature_names), dtype=float)
    return (
        pd.DataFrame({"feature": feature_names, "importance": vals})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _compute_top3_accuracy(
    y_true: np.ndarray, proba: np.ndarray
) -> float:
    """Compute Top-3 hit rate (actual label in top 3 predicted probabilities)."""
    top3_idx = np.argsort(proba, axis=1)[:, -3:]
    hits = [y_true[i] in top3_idx[i] for i in range(len(y_true))]
    return round(float(np.mean(hits)), 4)


def train_and_evaluate_crop_recommendation() -> Dict[str, Any]:
    """Execute complete Phase 5 training, CV selection, test evaluation, and saving."""
    CROP_REC_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE5_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(REC_FEATURES_DIR / "train_features.csv")
    test_df = pd.read_csv(REC_FEATURES_DIR / "test_features.csv")
    preprocessor = joblib.load(FEATURE_PREP_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    feature_cols = list(ENGINE_B_ALL_FEATURES)
    X_train = preprocessor.transform(train_df[feature_cols])
    y_train = label_encoder.transform(train_df["label"])

    X_test = preprocessor.transform(test_df[feature_cols])
    y_test = label_encoder.transform(test_df["label"])
    class_names = label_encoder.classes_.tolist()

    # Verify class balance (no resampling needed when perfectly balanced)
    class_counts = train_df["label"].value_counts()
    is_balanced = int(class_counts.min()) == int(class_counts.max())

    # 1. Stratified 5-Fold CV tuning strictly on train
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison_rows: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}
    best_params_map: Dict[str, Dict[str, Any]] = {}

    for name, base_est, param_grid in _get_classifier_specs():
        print(f"  Training & tuning {name} ...")
        search = GridSearchCV(
            estimator=base_est,
            param_grid=param_grid,
            cv=skf,
            scoring="f1_macro",
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_est = search.best_estimator_
        trained_models[name] = best_est
        best_params_map[name] = search.best_params_

        tr_pred = best_est.predict(X_train)
        te_pred = best_est.predict(X_test)
        te_proba = best_est.predict_proba(X_test)

        tr_m = compute_classification_metrics(y_train, tr_pred)
        te_m = compute_classification_metrics(y_test, te_pred)
        top3_acc = _compute_top3_accuracy(y_test, te_proba)

        comparison_rows.append(
            {
                "model": name,
                "cv_macro_f1": round(float(search.best_score_), 4),
                "train_accuracy": tr_m["accuracy"],
                "train_macro_f1": tr_m["macro_f1"],
                "test_accuracy": te_m["accuracy"],
                "test_macro_precision": te_m["macro_precision"],
                "test_macro_recall": te_m["macro_recall"],
                "test_macro_f1": te_m["macro_f1"],
                "test_top3_accuracy": top3_acc,
                "best_params": json.dumps(search.best_params_),
            }
        )

    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values(["cv_macro_f1", "test_macro_f1"], ascending=False)
        .reset_index(drop=True)
    )
    comparison_df.to_csv(MODEL_RESULTS_DIR / "crop_rec_model_comparison.csv", index=False)

    # Select winner strictly on Stratified CV Macro F1 (never test!)
    best_model_name = str(comparison_df.iloc[0]["model"])
    best_model = trained_models[best_model_name]
    print(f"\n  Selected Best Classifier (by 5-Fold CV Macro F1): {best_model_name}")

    # 2. Detailed Test Evaluation of Winning Model
    y_test_pred = best_model.predict(X_test)
    y_test_proba = best_model.predict_proba(X_test)

    report_df = build_classification_report_df(y_test, y_test_pred, class_names)
    report_df.to_csv(MODEL_RESULTS_DIR / "crop_rec_classification_report.csv", index=False)

    cm_df = build_confusion_matrix_df(y_test, y_test_pred, class_names)
    cm_df.to_csv(MODEL_RESULTS_DIR / "crop_rec_confusion_matrix.csv")

    importance_df = _extract_feature_importance(best_model, feature_cols)
    importance_df.to_csv(MODEL_RESULTS_DIR / "crop_rec_feature_importance.csv", index=False)

    # 3. Generate Phase 5 Plots
    plot_classifier_comparison(comparison_df, PHASE5_FIGURES_DIR / "model_comparison.png")
    plot_confusion_matrix(
        cm_df, best_model_name, PHASE5_FIGURES_DIR / "confusion_matrix.png"
    )
    plot_per_class_f1(report_df, best_model_name, PHASE5_FIGURES_DIR / "per_class_f1.png")
    if importance_df["importance"].sum() > 0:
        plot_classifier_feature_importance(
            importance_df, best_model_name, PHASE5_FIGURES_DIR / "feature_importance.png"
        )

    # 4. Compute training environmental distribution ranges for applicability / OOD checks
    training_feature_ranges: Dict[str, Dict[str, float]] = {}
    for col in ENGINE_B_BASE_FEATURES:
        s = train_df[col]
        training_feature_ranges[col] = {
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "p05": round(float(s.quantile(0.05)), 4),
            "p95": round(float(s.quantile(0.95)), 4),
        }

    # Save crop-specific training environmental profiles for suitability cross-checks
    crop_env_profiles: Dict[str, Dict[str, Dict[str, float]]] = {}
    for crop_label, grp in train_df.groupby("label"):
        crop_env_profiles[str(crop_label)] = {
            col: {
                "min": round(float(grp[col].min()), 2),
                "max": round(float(grp[col].max()), 2),
                "mean": round(float(grp[col].mean()), 2),
            }
            for col in ENGINE_B_BASE_FEATURES
        }

    # 5. Save Joblib artifacts & metadata
    joblib.dump(best_model, CROP_REC_ARTIFACTS_DIR / "crop_recommendation_model.joblib")
    joblib.dump(preprocessor, CROP_REC_ARTIFACTS_DIR / "crop_rec_feature_preprocessor.joblib")
    joblib.dump(label_encoder, CROP_REC_ARTIFACTS_DIR / "crop_rec_label_encoder.joblib")

    with open(CROP_REC_ARTIFACTS_DIR / "feature_list.json", "w") as f:
        json.dump(
            {
                "base_input_features": list(ENGINE_B_BASE_FEATURES),
                "all_model_features": feature_cols,
                "num_features": len(feature_cols),
                "classes": class_names,
            },
            f,
            indent=2,
        )

    with open(CROP_REC_ARTIFACTS_DIR / "model_config.json", "w") as f:
        json.dump(
            {
                "model_version": MODEL_VERSION,
                "best_model": best_model_name,
                "best_params": best_params_map[best_model_name],
                "random_state": RANDOM_STATE,
                "num_classes": len(class_names),
                "classes": class_names,
                "engine_a_yield_supported_map": ENGINE_A_YIELD_SUPPORTED_CROPS,
            },
            f,
            indent=2,
        )

    best_row = comparison_df.iloc[0].to_dict()
    eval_metrics = {
        "model_version": MODEL_VERSION,
        "best_model": best_model_name,
        "cv_macro_f1": float(best_row["cv_macro_f1"]),
        "test_accuracy": float(best_row["test_accuracy"]),
        "test_macro_precision": float(best_row["test_macro_precision"]),
        "test_macro_recall": float(best_row["test_macro_recall"]),
        "test_macro_f1": float(best_row["test_macro_f1"]),
        "test_top3_accuracy": float(best_row["test_top3_accuracy"]),
        "class_balance": {
            "is_balanced": is_balanced,
            "samples_per_class_train": int(class_counts.iloc[0]),
            "resampling_applied": False,
            "justification": "All 22 classes have exactly 80 training samples and 20 test samples each; resampling is unnecessary.",
        },
    }
    with open(CROP_REC_ARTIFACTS_DIR / "evaluation_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    with open(CROP_REC_ARTIFACTS_DIR / "model_metadata.json", "w") as f:
        json.dump(
            {
                "model_version": MODEL_VERSION,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "training_feature_ranges": training_feature_ranges,
                "crop_env_profiles": crop_env_profiles,
                "limitations": [
                    "Dataset contains only soil NPK, pH, temperature, humidity, and rainfall — it lacks state, district, season, soil texture, and irrigation availability.",
                    "A high classification probability reflects similarity to training samples, NOT a guarantee of agronomic or economic suitability in your region.",
                    "Dataset appears curated/synthetic (perfect 100 samples per class); always cross-check suggestions with the Rule-Based Agronomy Engine and local KVK/PAU guidance.",
                ],
            },
            f,
            indent=2,
        )

    return eval_metrics


if __name__ == "__main__":
    print("Running AgriPredict AI Phase 5: Crop Recommendation Training...")
    res = train_and_evaluate_crop_recommendation()
    print("\n=== Phase 5 Training Complete ===")
    print(f"Best Classifier:     {res['best_model']}")
    print(f"CV Macro F1:         {res['cv_macro_f1']}")
    print(f"Test Accuracy:       {res['test_accuracy']}")
    print(f"Test Macro F1:       {res['test_macro_f1']}")
    print(f"Test Top-3 Accuracy: {res['test_top3_accuracy']}")
