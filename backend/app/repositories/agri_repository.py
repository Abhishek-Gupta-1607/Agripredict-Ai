"""
Repository layer for AgriPredict AI database operations.
Enforces strict user-ownership isolation for all protected resources.
"""

from typing import List, Optional
import uuid
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from backend.app.models.entities import (
    ActualHarvest,
    Advisory,
    Crop,
    Farm,
    Location,
    ModelVersion,
    Prediction,
    Season,
    SoilRecord,
    User,
)


def get_or_create_location(
    db: Session, state: str, district: str
) -> Location:
    st = state.strip().title()
    dist = district.strip().title()
    loc = db.scalar(
        select(Location).where(Location.state == st, Location.district == dist)
    )
    if loc is None:
        loc = Location(state=st, district=dist)
        db.add(loc)
        db.flush()
    return loc


def get_crop_by_name(db: Session, crop_name: str) -> Optional[Crop]:
    return db.scalar(select(Crop).where(Crop.name.ilike(crop_name.strip())))


def get_season_by_name(db: Session, season_name: str) -> Optional[Season]:
    return db.scalar(select(Season).where(Season.name.ilike(season_name.strip())))


def get_active_model_version(
    db: Session, engine_type: str
) -> Optional[ModelVersion]:
    return db.scalar(
        select(ModelVersion).where(
            ModelVersion.engine_type == engine_type,
            ModelVersion.is_active.is_(True),
        )
    )


def get_user_farm_or_none(
    db: Session, farm_id: uuid.UUID, user_id: uuid.UUID
) -> Optional[Farm]:
    """Fetch a farm ONLY if owned by `user_id`."""
    return db.scalar(
        select(Farm)
        .options(joinedload(Farm.location))
        .where(Farm.id == farm_id, Farm.user_id == user_id)
    )


def list_user_farms(db: Session, user_id: uuid.UUID) -> List[Farm]:
    return list(
        db.scalars(
            select(Farm)
            .options(joinedload(Farm.location))
            .where(Farm.user_id == user_id)
            .order_by(desc(Farm.created_at))
        ).all()
    )


def get_user_prediction_or_none(
    db: Session, prediction_id: uuid.UUID, user_id: uuid.UUID
) -> Optional[Prediction]:
    """Fetch a prediction ONLY if owned by `user_id`."""
    return db.scalar(
        select(Prediction).where(
            Prediction.id == prediction_id, Prediction.user_id == user_id
        )
    )


def list_user_predictions(
    db: Session, user_id: uuid.UUID, limit: int = 50
) -> List[Prediction]:
    return list(
        db.scalars(
            select(Prediction)
            .where(Prediction.user_id == user_id)
            .order_by(desc(Prediction.created_at))
            .limit(limit)
        ).all()
    )


def list_user_advisories(
    db: Session, user_id: uuid.UUID, limit: int = 50
) -> List[Advisory]:
    return list(
        db.scalars(
            select(Advisory)
            .where(Advisory.user_id == user_id)
            .order_by(desc(Advisory.created_at))
            .limit(limit)
        ).all()
    )
