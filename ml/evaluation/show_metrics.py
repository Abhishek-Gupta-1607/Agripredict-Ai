"""
Print clean, formatted tables for all AgriPredict AI evaluation metrics:
  - Engine B (Crop Recommendation): Accuracy, Precision, Recall, Macro F1, Top-3 Acc
  - Engine A (Yield Prediction): MAE, MSE, RMSE, R2, WAPE (all 8 models + summary + per-crop)

Usage:
    python -m ml.evaluation.show_metrics
"""

import json
import pandas as pd
from tabulate import tabulate
from ml.configs.yield_model_config import BASE_DIR


def _fmt_table(df: pd.DataFrame) -> str:
    return tabulate(df, headers="keys", tablefmt="fancy_grid", showindex=False, floatfmt=".4f")


def main() -> None:
    results_dir = BASE_DIR / "reports" / "model_results"
    yield_eval_path = BASE_DIR / "ml" / "artifacts" / "yield_model" / "evaluation_metrics.json"
    rec_eval_path = BASE_DIR / "ml" / "artifacts" / "crop_recommendation_model" / "evaluation_metrics.json"

    print("\n================ AGRIPREDICT AI — MODEL EVALUATION TABLES ================\n")

    # 1. Engine B: Crop Recommendation Classifier
    if rec_eval_path.exists():
        rec = json.loads(rec_eval_path.read_text())
        summary_b = pd.DataFrame(
            [
                {
                    "Best Model": rec["best_model"],
                    "Version": rec["model_version"],
                    "CV Macro F1": rec["cv_macro_f1"],
                    "Test Accuracy": rec["test_accuracy"],
                    "Macro Precision": rec["test_macro_precision"],
                    "Macro Recall": rec["test_macro_recall"],
                    "Macro F1-Score": rec["test_macro_f1"],
                    "Top-3 Accuracy": rec["test_top3_accuracy"],
                }
            ]
        )
        print("1. ENGINE B — CROP RECOMMENDATION SUMMARY (22 Crops, 440 Test Samples)")
        print(_fmt_table(summary_b))

        comp_csv = results_dir / "crop_rec_model_comparison.csv"
        if comp_csv.exists():
            df_c = pd.read_csv(comp_csv)[
                [
                    "model",
                    "cv_macro_f1",
                    "test_accuracy",
                    "test_macro_precision",
                    "test_macro_recall",
                    "test_macro_f1",
                    "test_top3_accuracy",
                ]
            ].rename(
                columns={
                    "model": "Model",
                    "cv_macro_f1": "CV Macro F1",
                    "test_accuracy": "Accuracy",
                    "test_macro_precision": "Precision",
                    "test_macro_recall": "Recall",
                    "test_macro_f1": "F1-Score",
                    "test_top3_accuracy": "Top-3 Acc",
                }
            )
            print("\n2. ENGINE B — ALL 7 CLASSIFIERS COMPARISON")
            print(_fmt_table(df_c))

    # 2. Engine A: Yield Prediction Regressor
    if yield_eval_path.exists():
        ym = json.loads(yield_eval_path.read_text())
        gv = ym["global_val_metrics"]
        gt = ym["global_test_metrics"]
        cs = ym["crop_specific_test_metrics"]
        geo = ym["geographic_generalization_unseen_districts"]

        summary_a = pd.DataFrame(
            [
                {
                    "Evaluation Split": f"Global {ym['best_global_model']} (Val 2016-17)",
                    "MAE": gv["mae"],
                    "MSE": round(gv["rmse"] ** 2, 4),
                    "RMSE": gv["rmse"],
                    "R2": gv["r2"],
                    "WAPE (%)": gv["wape_pct"],
                },
                {
                    "Evaluation Split": f"Global {ym['best_global_model']} (Test 2018-19)",
                    "MAE": gt["mae"],
                    "MSE": round(gt["rmse"] ** 2, 4),
                    "RMSE": gt["rmse"],
                    "R2": gt["r2"],
                    "WAPE (%)": gt["wape_pct"],
                },
                {
                    "Evaluation Split": "Crop-Specific XGBoost x10 (Test 2018-19)",
                    "MAE": cs["mae"],
                    "MSE": round(cs["rmse"] ** 2, 4),
                    "RMSE": cs["rmse"],
                    "R2": cs["r2"],
                    "WAPE (%)": cs["wape_pct"],
                },
                {
                    "Evaluation Split": f"Unseen Districts Hold-Out ({geo['heldout_districts']} districts)",
                    "MAE": geo["mae"],
                    "MSE": round(geo["rmse"] ** 2, 4),
                    "RMSE": geo["rmse"],
                    "R2": geo["r2"],
                    "WAPE (%)": geo["wape_pct"],
                },
            ]
        )
        print("\n3. ENGINE A — YIELD PREDICTION SUMMARY (10 Target Crops)")
        print(_fmt_table(summary_a))

        y_comp_csv = results_dir / "yield_model_comparison.csv"
        if y_comp_csv.exists():
            df_y = pd.read_csv(y_comp_csv).copy()
            df_y["MSE"] = (df_y["rmse"] ** 2).round(4)
            df_y = df_y[["model", "mae", "MSE", "rmse", "r2", "wape_pct"]].rename(
                columns={
                    "model": "Model",
                    "mae": "Val MAE",
                    "MSE": "Val MSE",
                    "rmse": "Val RMSE",
                    "r2": "Val R2",
                    "wape_pct": "Val WAPE (%)",
                }
            )
            print("\n4. ENGINE A — ALL 8 REGRESSORS COMPARISON (Validation 2016-2017)")
            print(_fmt_table(df_y))

        crop_csv = results_dir / "yield_crop_wise_eval.csv"
        if crop_csv.exists():
            df_cw = pd.read_csv(crop_csv)
            df_cw = df_cw[df_cw["strategy"].str.startswith("Global")].copy()
            df_cw["MSE"] = (df_cw["rmse"] ** 2).round(4)
            df_cw = df_cw[["crop", "n_samples", "mae", "MSE", "rmse", "r2", "wape_pct"]].rename(
                columns={
                    "crop": "Crop",
                    "n_samples": "Test Samples",
                    "mae": "MAE",
                    "rmse": "RMSE",
                    "r2": "R2",
                    "wape_pct": "WAPE (%)",
                }
            )
            print("\n5. ENGINE A — PER-CROP TEST METRICS (2018-2019)")
            print(_fmt_table(df_cw))

    print()


if __name__ == "__main__":
    main()
