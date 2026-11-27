"""
Idempotent database seeder for reference lookup tables:
Crops, Seasons, ModelVersions, KnowledgeDocuments, and Locations.
"""

import json
from pathlib import Path
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import BASE_DIR
from backend.app.models.entities import (
    Crop,
    KnowledgeDocument,
    Location,
    ModelVersion,
    Season,
)


SUPPORTED_CROPS_SEED = [
    ("Wheat", True, False, "Rabi"),
    ("Rice", True, True, "Kharif"),
    ("Maize", True, True, "Kharif"),
    ("Cotton", True, True, "Kharif"),
    ("Sugarcane", True, False, "Whole Year"),
    ("Soybean", True, False, "Kharif"),
    ("Groundnut", True, False, "Kharif"),
    ("Mustard", True, False, "Rabi"),
    ("Chickpea", True, True, "Rabi"),
    ("Pigeon Pea", True, True, "Kharif"),
]

SEASONS_SEED = [
    ("Kharif", "June - October"),
    ("Rabi", "November - April"),
    ("Summer", "March - June"),
    ("Whole Year", "January - December"),
    ("Autumn", "September - November"),
    ("Winter", "December - February"),
]


def seed_reference_data(db: Session) -> None:
    """Populate reference lookup tables safely without duplicating rows."""
    # 1. Crops
    existing_crops = set(db.scalars(select(Crop.name)).all())
    for name, y_sup, r_sup, season_name in SUPPORTED_CROPS_SEED:
        if name not in existing_crops:
            db.add(
                Crop(
                    name=name,
                    yield_model_supported=y_sup,
                    recommendation_supported=r_sup,
                    typical_season=season_name,
                )
            )

    # 2. Seasons
    existing_seasons = set(db.scalars(select(Season.name)).all())
    for name, months in SEASONS_SEED:
        if name not in existing_seasons:
            db.add(Season(name=name, typical_months=months))

    # 3. Model Versions
    existing_models = {
        (m.engine_type, m.version) for m in db.scalars(select(ModelVersion)).all()
    }
    yield_eval_path = BASE_DIR / "ml" / "artifacts" / "yield_model" / "evaluation_metrics.json"
    rec_eval_path = BASE_DIR / "ml" / "artifacts" / "crop_recommendation_model" / "evaluation_metrics.json"

    if ("yield_regression", "v1.0.0") not in existing_models:
        metrics = json.loads(yield_eval_path.read_text()) if yield_eval_path.exists() else {}
        db.add(
            ModelVersion(
                engine_type="yield_regression",
                version="v1.0.0",
                algorithm="XGBRegressor",
                metrics_json=metrics,
                is_active=True,
            )
        )
    if ("crop_recommendation", "v1.0.0") not in existing_models:
        metrics = json.loads(rec_eval_path.read_text()) if rec_eval_path.exists() else {}
        db.add(
            ModelVersion(
                engine_type="crop_recommendation",
                version="v1.0.0",
                algorithm="RandomForestClassifier",
                metrics_json=metrics,
                is_active=True,
            )
        )

    # 4. Knowledge Documents
    existing_docs = set(db.scalars(select(KnowledgeDocument.document_id)).all())
    for doc_id, title, pub_date, season_name in [
        (
            "PAU_KHARIF_2026",
            "Package of Practices for Crops of Punjab - Kharif 2026 (Vol. 43, No. 1)",
            "2026-03",
            "Kharif",
        ),
        (
            "PAU_RABI_2025_26",
            "Package of Practices for Crops of Punjab - Rabi 2025-26 (Vol. 42, No. 2)",
            "2025-08",
            "Rabi",
        ),
    ]:
        if doc_id not in existing_docs:
            db.add(
                KnowledgeDocument(
                    document_id=doc_id,
                    title=title,
                    source_institution="Punjab Agricultural University (PAU), Ludhiana",
                    publication_date=pub_date,
                    region="Punjab",
                    season=season_name,
                    chunk_count=806,
                )
            )

    # 5. Seed core Locations (if empty)
    if db.scalars(select(Location.id).limit(1)).first() is None:
        hist_ref = BASE_DIR / "ml" / "artifacts" / "yield_model" / "historical_reference.csv"
        if hist_ref.exists():
            import pandas as pd

            locs = pd.read_csv(hist_ref, usecols=["state", "district"]).drop_duplicates()
            for r in locs.itertuples():
                db.add(Location(state=str(r.state), district=str(r.district)))
        else:
            db.add(Location(state="Punjab", district="Ludhiana", latitude=30.9, longitude=75.85))
            db.add(Location(state="Punjab", district="Amritsar", latitude=31.63, longitude=74.87))

    db.commit()
