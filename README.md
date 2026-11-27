# 🌾 AgriPredict AI
## AI-Based Crop Yield Prediction and Hybrid Farm Advisory System

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB.svg)](https://react.dev/)
[![XGBoost + SHAP](https://img.shields.io/badge/ML-XGBoost%20%2B%20SHAP-orange.svg)](https://xgboost.readthedocs.io/)

**AgriPredict AI** is an end-to-end agricultural decision-support platform combining **Machine Learning (XGBoost & Random Forest)**, **Explainable AI (SHAP)**, **Rule-Based Agronomy**, **Retrieval-Augmented Generation (PyMuPDF + FAISS over PAU agricultural manuals)**, **Weather Risk Integration**, **FastAPI + SQLAlchemy/Alembic**, **ReportLab PDF Reports**, and a **bilingual (English / हिंदी) React + TypeScript dashboard**.

> [!IMPORTANT]
> **Scientific Transparency & Safety First**:
> - SHAP explanations describe **ML model behavior** relative to its training baseline — **not** proven causal agronomic relationships.
> - The Hybrid Advisory Engine **never** invents fertilizer/pesticide dosages, **never** recommends lime or gypsum from pH alone without laboratory buffer-pH/EC verification, and explicitly refuses off-topic or unsupported questions (`INSUFFICIENT_EVIDENCE`).
> - Farmer-reported actual harvests are stored for evaluation only and **never** automatically retrain production models without offline validation.

---

## 📋 Table of Contents

1. [Core Capabilities](#-core-capabilities)
2. [System Architecture](#-system-architecture)
3. [End-to-End Workflow](#-end-to-end-workflow)
4. [Tech Stack](#-tech-stack)
5. [Project Structure](#-project-structure)
6. [Datasets & Verified Model Performance](#-datasets--verified-model-performance)
7. [Prerequisites & System Requirements](#-prerequisites--system-requirements)
8. [Stepwise Setup Guide (macOS / Linux)](#-stepwise-setup-guide-macos--linux)
9. [Running the Application (Backend + Frontend)](#-running-the-application-backend--frontend)
10. [Reproducing the ML & RAG Pipelines](#-reproducing-the-ml--rag-pipelines)
11. [REST API Reference](#-rest-api-reference)
12. [Database Storage & Inspection](#-database-storage--inspection)
13. [Running Tests](#-running-tests)
14. [Troubleshooting (macOS / Common Errors)](#-troubleshooting-macos--common-errors)

---

## 🚀 Core Capabilities

### Engine A — Crop Yield Prediction & Explainability
- Predicts **expected crop yield (`tonnes/hectare`)** and **estimated total production (`Yield × Area`)** across **10 major Indian crops**: `Wheat`, `Rice`, `Maize`, `Cotton`, `Sugarcane`, `Soybean`, `Groundnut`, `Mustard`, `Chickpea`, and `Pigeon Pea`.
- Provides historical district yield trends, regional & national crop averages, crop-specific test RMSE uncertainty bands, and **SHAP TreeSHAP** top-3 plain-English feature drivers.

### Engine B — Crop Recommendation Classification
- Suggests **Top-3 crops with probabilities** from soil `N, P, K, pH` and `temperature, humidity, rainfall` across **22 crops**.
- Includes built-in **Out-of-Distribution (OOD) range checks**, confidence tiers (`HIGH`, `MODERATE`, `LOW`), Engine A yield-support flags, and location/season disclaimers.

### Hybrid Farm Advisory, Weather Alerts & RAG Assistant
- **Rule-Based Agronomy Engine** (`advisory/configs/agronomy_rules.yaml`): 19 deterministic rules covering soil test verification, NPK splits, pH reclamation safety, irrigation timing, growth stages, and weather thresholds.
- **FAISS RAG Knowledge System**: Indexes all **392 pages (1,612 chunks)** of *PAU Package of Practices (Kharif 2026 & Rabi 2025-26)* with page-level citations and an OOV relevance gate that rejects off-topic queries.
- **Provider-Independent LLM Layer**: Supports any OpenAI-compatible API via `.env` (`LLM_API_KEY`) or runs 100% offline using `GroundedDeterministicProvider`.
- **Weather Service**: Supports OpenWeatherMap live current/5-day forecast with TTL caching, automatic metric normalization, explicit `data_nature` tagging (`observed`, `forecast`, `manual`, `historical`), and manual fallback.
- **ReportLab PDF Export**: Generates downloadable 9-section A4 advisory reports via `/api/v1/reports/{prediction_id}`.

---

## 🏗 System Architecture

```mermaid
flowchart TB
    User["Farmer / User Browser (React + TypeScript + Tailwind + Recharts)"]
    API["FastAPI Backend (/api/v1/* + JWT Auth + Pydantic)"]
    DB["Database (SQLite Dev / PostgreSQL Prod + SQLAlchemy + Alembic)"]

    subgraph ML["Machine Learning & Explainability Layer"]
        EA["Engine A: XGBoost Yield Regressor (v1.0.0)"]
        SHAP["SHAP TreeSHAP Explainer (sparse CSR pred_contribs)"]
        EB["Engine B: RandomForest Crop Classifier (v1.0.0)"]
    end

    subgraph Advisory["Hybrid Farm Advisory & Weather Layer"]
        Rules["YAML Agronomy Rule Engine (19 Verified Rules)"]
        RAG["PyMuPDF + FAISS Vector Store (1,612 PAU Chunks)"]
        LLM["LLM Provider Abstraction (OpenAI-Compatible / Grounded Fallback)"]
        WX["WeatherService (OpenWeatherMap + TTL Cache + Manual Fallback)"]
        PDF["ReportLab PDF Report Generator"]
    end

    User -- "Axios + Bearer JWT (Vite Proxy :5173 -> :8000)" --> API
    API --> DB
    API --> EA
    API --> SHAP
    API --> EB
    API --> Rules
    API --> RAG
    API --> LLM
    API --> WX
    API --> PDF
```

---

## 🔄 End-to-End Workflow

```mermaid
flowchart LR
    A["1. Register / Sign In (JWT)"] --> B["2. Register Farm & Soil Profile"]
    B --> C["3. Run Yield Prediction + SHAP"]
    B --> D["4. Run Top-3 Crop Recommendation"]
    C --> E["5. Check Weather & Risk Alerts"]
    D --> E
    E --> F["6. Generate Hybrid Farm Advisory (Rules + PAU RAG)"]
    F --> G["7. Ask Follow-Up Q&A in AI Assistant"]
    F --> H["8. Download 9-Section PDF Report"]
    C --> I["9. Log Actual Harvest (Evaluation Only)"]
```

---

## 🛠 Tech Stack

| Layer | Technologies |
|-------|-------------|
| **ML & Data Science** | Python 3.11+, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, SHAP, Joblib, Matplotlib, Seaborn |
| **Backend & Database** | FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0, Alembic, PostgreSQL (`psycopg`) / SQLite, PyJWT, bcrypt |
| **Advisory & RAG** | PyYAML, PyMuPDF (`pymupdf`), FAISS (`faiss-cpu`), SentenceTransformers / `TfidfSVDEmbedder` |
| **Weather & Reporting** | OpenWeatherMap REST API, ReportLab |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, React Router, Axios, Recharts, Lucide Icons (`EN` & `हिंदी`) |
| **Testing** | Pytest, FastAPI `TestClient` |

---

## 📁 Project Structure

```text
AgriPredict-AI/
├── advisory/
│   ├── configs/               # agronomy_rules.yaml, weather_thresholds.yaml
│   ├── prompts/               # Grounded advisory & RAG Q&A prompt builders
│   ├── rag/                   # document_processor.py, build_knowledge_base.py, llm_provider.py, advisory_service.py, index/
│   ├── retrieval/             # vector_store.py (FAISS), retriever.py
│   └── rules/                 # rule_engine.py
├── backend/
│   ├── app/
│   │   ├── api/v1/            # REST API endpoints (routes.py)
│   │   ├── core/              # config.py, security.py (JWT/bcrypt), logging_config.py
│   │   ├── db/                # session.py, seed.py
│   │   ├── models/            # 12 SQLAlchemy ORM entities (entities.py)
│   │   ├── repositories/      # User-scoped repository queries
│   │   ├── schemas/           # Pydantic v2 schemas
│   │   └── services/          # ml_service.py, weather_service.py, report_service.py, generate_sample_report.py
│   ├── migrations/            # Alembic migrations (0001_initial_schema.py)
│   └── tests/                 # FastAPI end-to-end API integration tests
├── data/
│   ├── raw/                   # Original untouched CSVs (crop_production.csv, Crop_recommendation.csv, weather/nasa_power_daily.csv)
│   ├── interim/               # Local SQLite database (agripredict.db)
│   ├── processed/             # Cleaned splits & engineered feature CSVs
│   └── external/              # PAU agricultural PDFs (pau_kharif.pdf, pau_rabi.pdf)
├── frontend/
│   ├── src/
│   │   ├── components/        # ShapChart.tsx, YieldTrendChart.tsx
│   │   ├── hooks/             # useAuth.tsx, useLanguage.tsx (EN/HI)
│   │   ├── layouts/           # AppLayout.tsx
│   │   ├── pages/             # Landing, Auth, Dashboard, Farms, YieldPredict, CropRecommend, Advisory, Assistant, Weather, HistoryHarvest
│   │   ├── services/          # Typed Axios API client (api.ts)
│   │   └── types/             # TypeScript API contracts
│   └── package.json
├── ml/
│   ├── artifacts/             # Saved Joblib pipelines, models, metadata JSONs
│   ├── configs/               # Preprocessing, yield & crop recommendation configs
│   ├── evaluation/            # Metrics & evaluation plot scripts
│   ├── explainability/        # SHAP explainer & explain_prediction()
│   ├── feature_engineering/   # Strictly causal yield features, NPK ratios, weather aggregator
│   ├── inference/             # YieldPredictor & CropRecommender
│   ├── preprocessing/         # Validation, auditable cleaning & ColumnTransformers
│   └── training/              # Model training & CV tuning scripts
├── notebooks/                 # Phase 1–6 exploration & training scripts/notebooks
├── reports/
│   ├── figures/               # Phase 1 SVG charts & Phase 4–6 PNG evaluation plots
│   ├── model_results/         # Model comparison & SHAP CSVs
│   └── pdf/                   # Sample generated ReportLab PDFs
├── tests/
│   ├── advisory/              # Rule engine, RAG & safety tests
│   └── unit/                  # Preprocessing, feature leakage, ML, SHAP, weather & PDF tests
├── .env.example
├── alembic.ini
├── pytest.ini
└── requirements.txt
```

---

## 📊 Datasets & Verified Model Performance

### Datasets Used
1. `data/raw/crop_production.csv` (`345,407` rows, India 1997–2021) → Scoped & cleaned to **`119,257` rows** across 10 target crops (`Cotton(lint)` converted from Bales to Tonnes at `0.17 t/bale`, `2020-21` excluded, masked `Production=NaN` rows dropped, 63 extreme data-entry outliers removed).
2. `data/raw/Crop_recommendation.csv` (`2,200` balanced rows across `22` crops, `100` samples/crop).
3. `data/raw/weather/nasa_power_daily.csv` (`17,532` daily rows for Punjab: Ludhiana & Amritsar, 1997–2020) → Used for climatology EDA and seasonal weather aggregation module.
4. `data/external/agricultural_documents/pau_kharif.pdf` (`208` pages) & `pau_rabi.pdf` (`184` pages) → Indexed into **1,612 FAISS chunks**.

### Model Evaluation Summary (Strictly Chronological / Stratified Splits)
- **Engine A (Yield Regression — Chronological Split: Train `1997–2015`, Val `2016–2017`, Test `2018–2019`)**:
  - **Best Global Model**: `XGBRegressor` (`n_estimators=200, lr=0.05, max_depth=4`) → **Test MAE: `1.1621 t/ha`**, **RMSE: `4.0562 t/ha`**, **R²: `0.9509`**, **WAPE: `17.15%`**.
  - **Crop-Specific XGBoost Ensemble (10 models)**: **Test MAE: `1.1521 t/ha`**, **RMSE: `3.9901 t/ha`**, **R²: `0.9525`**, **WAPE: `17.01%`** (notably improves Cotton $R^2$ from `-0.719` to `+0.3489`).
  - **Geographic Generalization (`133` unseen held-out districts)**: **R²: `0.9503`**, **WAPE: `15.80%`**.
- **Engine B (Crop Recommendation — Stratified 80/20 Split across 22 Crops)**:
  - **Best Classifier**: `RandomForestClassifier` (`n_estimators=150`) → **5-Fold CV Macro F1: `0.9914`**, **Test Accuracy: `99.55%`**, **Test Macro F1: `0.9955`**, **Top-3 Accuracy: `100.0%`**.

---

## 💻 Prerequisites & System Requirements

- **Operating System**: macOS (Apple Silicon / Intel) or Linux
- **Python**: `3.11` recommended (verified on `Python 3.11.5`; avoids build issues with `shap`, `faiss-cpu`, `torch`)
- **Node.js & npm**: `Node.js 20+` (`v22.14.0` verified) & `npm 10+`
- **OpenMP (macOS only)**: Required by `xgboost`, `lightgbm`, and `faiss-cpu`. Either install globally via Homebrew (`brew install libomp`) OR pass `DYLD_LIBRARY_PATH` to `.venv`'s `torch/lib` (shown below).
- **Optional**:
  - **PostgreSQL 14+** (if not using the built-in local SQLite dev database)
  - **OpenWeatherMap API Key** (free tier for live current & 5-day forecast; manual fallback works without it)
  - **OpenAI-compatible LLM API Key** (optional; works offline without a key via `GroundedDeterministicProvider`)

---

## ⚙️ Stepwise Setup Guide (macOS / Linux)

### Step 1: Clone & Enter Repository
```bash
git clone <your-repo-url> AgriPredict-AI
cd AgriPredict-AI
```

### Step 2: Create Python 3.11 Virtual Environment & Install Dependencies
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(macOS only — install OpenMP once so `xgboost`, `lightgbm`, and `faiss` load without setting `DYLD_LIBRARY_PATH`:)*
```bash
brew install libomp
```

### Step 3: Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` as needed:
- **`SECRET_KEY`**: Set a long random string for JWT signing.
- **`DATABASE_URL`**:
  - For **zero-setup local demo** (SQLite): leave commented out or omit (defaults to `data/interim/agripredict.db`).
  - For **PostgreSQL**: `DATABASE_URL=postgresql+psycopg://username:password@localhost:5432/agripredict`
- **`OPENWEATHER_API_KEY`**: Add your OpenWeatherMap key (or leave blank to use manual weather fallback).
- **`LLM_API_KEY`**: Leave blank for safe offline grounded mode, or add an OpenAI/Groq/Ollama-compatible key.

### Step 4: Initialize Database Schema via Alembic
```bash
source .venv/bin/activate
alembic upgrade head
```

### Step 5: Place Raw Datasets & Build Artifacts (if not already present)
Ensure the raw files exist in:
- `data/raw/crop_production.csv`
- `data/raw/Crop_recommendation.csv`
- `data/raw/weather/nasa_power_daily.csv`
- `data/external/agricultural_documents/pau_kharif.pdf` & `pau_rabi.pdf`

Then run the pipeline scripts in order (skip if `data/processed/`, `ml/artifacts/`, and `advisory/rag/index/` are already populated):
```bash
python -m ml.preprocessing.run_preprocessing
python -m ml.feature_engineering.run_feature_engineering
python -m ml.training.train_yield_model
python -m ml.training.train_crop_recommendation
python -m ml.explainability.run_shap_analysis
python -m advisory.rag.build_knowledge_base
```

### Step 6: Install Frontend Dependencies
```bash
cd frontend
npm install
npm run build   # Optional: verify TypeScript + Vite production bundle
cd ..
```

---

## ▶️ Running the Application (Backend + Frontend)

Open **two terminal tabs** from the project root (`AgriPredict-AI/`):

### Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`)
```bash
cd /Users/abhishekgupta/Music/AgriPredict-AI
source .venv/bin/activate
# If `brew install libomp` is not installed, prefix with DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib"
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib" uvicorn backend.app.main:app --reload --port 8000
```
Verify backend health: open `http://127.0.0.1:8000/health` or interactive Swagger docs at `http://127.0.0.1:8000/docs`.

### Terminal 2 — Start React Frontend (`http://localhost:5173`)
```bash
cd /Users/abhishekgupta/Music/AgriPredict-AI/frontend
npm run dev
```

### First Login Instructions
1. Open **`http://localhost:5173`** in your browser and click **Sign In / Register**.
2. Click the **Register** tab (no user accounts are pre-created by default).
3. Enter your **Full Name**, **Email**, and **Password** (`>= 6` characters) → click **Register**.
4. You will be logged in automatically and redirected to the **Dashboard**!

---

## 🧪 Reproducing the ML & RAG Pipelines

| Phase | Command | Output Location |
|-------|---------|-----------------|
| **Phase 1: EDA** | `python notebooks/phase1_dataset_inspection.py` | `reports/phase1_dataset_inspection_report.txt`, `reports/figures/` |
| **Phase 2: Preprocessing** | `python -m ml.preprocessing.run_preprocessing` | `data/processed/{yield,recommendation}/`, `ml/artifacts/preprocessing/` |
| **Phase 3: Features** | `python -m ml.feature_engineering.run_feature_engineering` | `data/processed/{yield_features,recommendation_features,weather_features}/` |
| **Phase 4: Yield Model** | `python -m ml.training.train_yield_model` | `ml/artifacts/yield_model/`, `reports/figures/phase4/` |
| **Phase 5: Crop Classifier** | `python -m ml.training.train_crop_recommendation` | `ml/artifacts/crop_recommendation_model/`, `reports/figures/phase5/` |
| **Phase 6: SHAP** | `python -m ml.explainability.run_shap_analysis` | `reports/figures/phase6/`, `reports/model_results/shap_*.csv` |
| **Phase 7: PAU RAG Index** | `python -m advisory.rag.build_knowledge_base` | `advisory/rag/index/` |
| **Phase 11: Sample PDF** | `python -m backend.app.services.generate_sample_report` | `reports/pdf/sample_wheat_ludhiana_report.pdf` |

---

## 🔌 REST API Reference

All protected routes require `Authorization: Bearer <jwt_token>`.

| Group | Method & Endpoint | Description |
|-------|------------------|-------------|
| **Health** | `GET /health` | Service health check |
| **Auth** | `POST /api/v1/auth/register` | Create farmer account & return JWT |
| | `POST /api/v1/auth/login` | Authenticate & return JWT |
| | `GET /api/v1/auth/me` | Current user profile |
| **Farms & Lookups** | `POST /api/v1/farms` / `GET /api/v1/farms` | Register & list user-owned farms |
| | `GET /api/v1/farms/{farm_id}` / `PUT /api/v1/farms/{farm_id}` | Read / update user-owned farm |
| | `GET /api/v1/crops` / `GET /api/v1/locations` | Supported crops & state/district lookups |
| **ML Predictions** | `POST /api/v1/predictions/yield` | Yield + total production + SHAP + uncertainty (persisted) |
| | `GET /api/v1/predictions/history` | List user's saved predictions |
| | `GET /api/v1/predictions/{prediction_id}` | Full saved prediction & SHAP details |
| | `POST /api/v1/recommendations/crop` | Top-3 crops + OOD & suitability disclaimers |
| **Advisory & RAG** | `POST /api/v1/advisories/generate` | Hybrid advisory (ML + SHAP + Rules + Weather + RAG) |
| | `GET /api/v1/advisories/history` | List user's saved advisories |
| | `POST /api/v1/assistant/chat` | PAU document-grounded RAG Q&A with page citations |
| **Weather, Harvest & PDF** | `GET /api/v1/weather/{district_id}` | Live/cached/manual weather + crop risk alerts |
| | `POST /api/v1/harvests` | Log actual harvest yield (evaluation only) |
| | `GET /api/v1/reports/{prediction_id}` | Download ReportLab A4 PDF advisory report |

---

## 🗄 Database Storage & Inspection

By default, records persist in `data/interim/agripredict.db` (or PostgreSQL if `DATABASE_URL` is configured). Key tables:
- `users`, `farms`, `locations`, `crops`, `seasons`
- `soil_records`, `weather_records`, `model_versions`, `knowledge_documents`
- `predictions` (inputs, yield, SHAP JSON, recommendations, model version)
- `advisories` (hybrid output, triggered rules, PAU citations, weather alerts)
- `actual_harvests` (farmer harvest feedback; never triggers automatic retraining)

Inspect local SQLite records anytime:
```bash
sqlite3 data/interim/agripredict.db "SELECT prediction_type, predicted_yield_t_ha, model_version_tag, created_at FROM predictions;"
sqlite3 data/interim/agripredict.db "SELECT harvest_year, actual_area_hectares, actual_production_tonnes, actual_yield_t_ha FROM actual_harvests;"
```

---

## ✅ Running Tests

Run the complete test suite (`35` tests covering preprocessing, anti-leakage, ML models, SHAP additivity, hybrid advisory safety, RAG off-topic refusal, weather fallbacks, PDF generation, and FastAPI user-isolation integration):

```bash
cd /Users/abhishekgupta/Music/AgriPredict-AI
source .venv/bin/activate
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib" pytest -v
```

---

## 🔧 Troubleshooting (macOS / Common Errors)

| Issue | Cause | Solution |
|-------|-------|----------|
| `Library not loaded: @rpath/libomp.dylib` or `Symbol not found: ___kmpc_dispatch_deinit` | Missing OpenMP or `sklearn` older `libomp` loaded instead of `torch`/`faiss` OpenMP | Run `brew install libomp`, **or** prefix Python/uvicorn/pytest commands with `DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib"` |
| `Cannot reach backend API on port 8000` on login page | Only frontend (`npm run dev`) was started without `uvicorn` | Start FastAPI backend on port `8000` in Terminal 1 |
| `Authentication failed` when clicking Sign In | No account created yet (`farmer@example.com` is placeholder text) | Click the **Register** tab first to create an account |
| `MPLCONFIGDIR` warning on matplotlib | Non-writable `~/.matplotlib` in restricted shells | Prefix with `MPLCONFIGDIR=/tmp/matplotlib_cache` |
| Off-topic question in AI Assistant | RAG Assistant only answers verified agricultural queries from PAU PDFs | Ask crop, fertilizer, irrigation, or soil-test questions; off-topic queries safely return `INSUFFICIENT_EVIDENCE` |
