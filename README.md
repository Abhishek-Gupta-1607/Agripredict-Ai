# 🌾 AgriPredict AI
## AI-Based Crop Yield Prediction & Hybrid Farm Advisory System

**AgriPredict AI** is an end-to-end agricultural decision-support web platform combining **Machine Learning (XGBoost & Random Forest)**, **Explainable AI (SHAP)**, **Agronomy Rules**, **PAU Document RAG (PyMuPDF + FAISS)**, **Weather Risk Alerts**, **FastAPI + SQLAlchemy**, **ReportLab PDF Reports**, and a **React + TypeScript (English / हिंदी)** dashboard.

---

## 1. System Architecture & Workflow

```mermaid
flowchart TB
    UI["Frontend (React + TypeScript + Tailwind + Recharts)"]
    API["Backend API (FastAPI + JWT Auth + Pydantic)"]
    DB["Database (SQLite Dev / PostgreSQL Prod + Alembic)"]

    ML["ML & Explainability (XGBoost Yield + RandomForest Crop Rec + SHAP)"]
    ADV["Advisory & Weather (YAML Rules + FAISS PAU RAG + OpenWeather + ReportLab PDF)"]

    UI -- "Axios + Bearer JWT" --> API
    API --> DB
    API --> ML
    API --> ADV
```

```mermaid
flowchart LR
    S1["1. Register / Login"] --> S2["2. Register Farm & Soil"]
    S2 --> S3["3. Predict Yield + SHAP"]
    S3 --> S4["4. Crop Recommendation"]
    S4 --> S5["5. Weather Alerts"]
    S5 --> S6["6. Hybrid Advisory & PAU Chat"]
    S6 --> S7["7. Download PDF & Log Harvest"]
```

---

## 2. Mandatory Requirements

Install these before starting:
- **Python 3.11** (recommended for `xgboost`, `lightgbm`, `shap`, `faiss-cpu`, `torch`)
- **Node.js 20+** and **npm 10+**
- **macOS OpenMP** (required by XGBoost/FAISS): run `brew install libomp` once *(or use the `DYLD_LIBRARY_PATH` flag shown below)*
- **Optional**: PostgreSQL 14+ (uses local SQLite automatically if not set), OpenWeatherMap API key, OpenAI-compatible LLM API key

---

## 3. Stepwise Setup Guide

### Step 1: Clone & Create Python Virtual Environment
```bash
cd AgriPredict-AI
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Configure Environment File
```bash
cp .env.example .env
```
- Change `SECRET_KEY` in `.env` to a random string.
- Leave `DATABASE_URL` default for SQLite (`data/interim/agripredict.db`), or set your PostgreSQL URI.
- Leave `LLM_API_KEY` blank for safe offline grounded advisory mode, or add an API key.
- Add `OPENWEATHER_API_KEY` for live weather (manual weather fallback works without it).

### Step 3: Initialize Database Schema
```bash
alembic upgrade head
```

### Step 4: Install Frontend Packages
```bash
cd frontend
npm install
cd ..
```

*(Only needed if trained artifacts in `ml/artifacts/` or `advisory/rag/index/` are missing:)*
```bash
python -m ml.preprocessing.run_preprocessing
python -m ml.feature_engineering.run_feature_engineering
python -m ml.training.train_yield_model
python -m ml.training.train_crop_recommendation
python -m ml.explainability.run_shap_analysis
python -m advisory.rag.build_knowledge_base
```

---

## 4. Run the Application (2 Terminals)

### Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`)
```bash
source .venv/bin/activate
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib" uvicorn backend.app.main:app --reload --port 8000
```

### Terminal 2 — Start React Frontend (`http://localhost:5173`)
```bash
cd frontend
npm run dev
```

### How to Log In First Time
1. Open **`http://localhost:5173`**, go to **Sign In / Register**, and click the **Register** tab.
2. Enter your Name, Email, and Password (minimum 6 characters) to create your account and enter the Dashboard.

---

## 5. Check Model Accuracy, F1-Score, MSE & All Metrics (Stepwise)

Follow these steps to print all metrics in clean **formatted tables** or recompute them:

### Step 1: Activate the Python Environment
```bash
cd AgriPredict-AI
source .venv/bin/activate
```

### Step 2: Print All 5 Bordered Evaluation Tables
Prints **Accuracy, Precision, Recall, Macro F1, Top-3 Accuracy** (7 classifiers) and **MAE, MSE, RMSE, R², WAPE** (8 regressors + per-crop breakdown):
```bash
python -m ml.evaluation.show_metrics
```

### Step 3: View Per-Crop Classification Report & Confusion Matrix (Optional)
```bash
cat reports/model_results/crop_rec_classification_report.csv
cat reports/model_results/crop_rec_confusion_matrix.csv
```

### Step 4: View Evaluation Plots (Optional)
- **Yield Model Plots**: `reports/figures/phase4/` (`model_comparison.png`, `actual_vs_predicted.png`, `residuals_plot.png`, `learning_curves.png`, `crop_wise_performance.png`)
- **Classifier Plots**: `reports/figures/phase5/` (`model_comparison.png`, `confusion_matrix.png`, `per_class_f1.png`, `feature_importance.png`)
- **SHAP Plots**: `reports/figures/phase6/` (`shap_summary.png`, `shap_feature_importance.png`, `shap_individual_explanation.png`)

### Step 5: Recompute Metrics from Scratch (Only if Re-Training Models)
```bash
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib" python -m ml.training.train_crop_recommendation
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib" python -m ml.training.train_yield_model
```

### Verified Results Snapshot
| Engine | Best Model | Key Metrics |
|--------|------------|-------------|
| **Crop Recommendation (22 crops)** | `RandomForest` (`v1.0.0`) | Accuracy: `0.9955` \| Precision: `0.9957` \| Recall: `0.9955` \| Macro F1: `0.9955` \| Top-3 Acc: `1.0000` |
| **Yield Prediction — Global (10 crops)** | `XGBoost` (`v1.0.0`) | MAE: `1.1621` \| MSE: `16.4528` \| RMSE: `4.0562` \| R²: `0.9509` \| WAPE: `17.15%` |
| **Yield Prediction — Crop-Specific** | `XGBoost × 10` | MAE: `1.1521` \| MSE: `15.9209` \| RMSE: `3.9901` \| R²: `0.9525` \| WAPE: `17.01%` |

---

## 6. Run All Tests

```bash
source .venv/bin/activate
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib" pytest -v
```

---

## 7. Project Folder Overview

- `ml/` — Preprocessing, leakage-free feature engineering, training, SHAP explainability, inference, and saved `.joblib` artifacts
- `advisory/` — YAML agronomy rules, PyMuPDF + FAISS PAU RAG index (`1,612` chunks), and LLM provider abstraction
- `backend/` — FastAPI routes, JWT auth, 12 SQLAlchemy ORM entities, Alembic migrations, weather & ReportLab PDF services
- `frontend/` — React + TypeScript + Tailwind + Recharts UI (`EN / हिंदी`)
- `reports/` — EDA charts, model comparison CSVs, SHAP outputs, and sample PDFs
- `tests/` — Unit, advisory, API integration, and PDF tests

---

## 8. Common Troubleshooting

- **`libomp.dylib` / FAISS symbol error on macOS**: Run `brew install libomp`, or prefix commands with `DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib"`.
- **Login says server unreachable**: Make sure Terminal 1 (`uvicorn`) is running on port `8000`.
- **Authentication failed on first visit**: Use the **Register** tab before **Sign In**.
- **AI Assistant refuses a question**: The RAG assistant only answers verified agricultural questions from PAU Kharif/Rabi manuals and refuses off-topic queries safely.
