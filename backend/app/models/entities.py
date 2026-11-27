"""
SQLAlchemy 2.0 ORM Models for all 12 AgriPredict AI Entities.

Entities:
  1. User
  2. Location
  3. Farm
  4. Crop
  5. Season
  6. SoilRecord
  7. WeatherRecord
  8. ModelVersion
  9. Prediction
 10. Advisory
 11. KnowledgeDocument
 12. ActualHarvest
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    preferred_language: Mapped[str] = mapped_column(String(10), default="en", nullable=False)
    role: Mapped[str] = mapped_column(String(30), default="farmer", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    farms: Mapped[List["Farm"]] = relationship("Farm", back_populates="owner", cascade="all, delete-orphan")
    predictions: Mapped[List["Prediction"]] = relationship("Prediction", back_populates="user")
    advisories: Mapped[List["Advisory"]] = relationship("Advisory", back_populates="user")


class Location(Base, TimestampMixin):
    __tablename__ = "locations"
    __table_args__ = (UniqueConstraint("state", "district", name="uq_location_state_district"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    state: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    district: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    farms: Mapped[List["Farm"]] = relationship("Farm", back_populates="location")
    weather_records: Mapped[List["WeatherRecord"]] = relationship("WeatherRecord", back_populates="location")


class Farm(Base, TimestampMixin):
    __tablename__ = "farms"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    location_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("locations.id"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    area_hectares: Mapped[float] = mapped_column(Float, nullable=False)
    irrigation_type: Mapped[str] = mapped_column(String(60), default="irrigated", nullable=False)
    soil_type: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)

    owner: Mapped["User"] = relationship("User", back_populates="farms")
    location: Mapped["Location"] = relationship("Location", back_populates="farms")
    soil_records: Mapped[List["SoilRecord"]] = relationship("SoilRecord", back_populates="farm", cascade="all, delete-orphan")
    predictions: Mapped[List["Prediction"]] = relationship("Prediction", back_populates="farm")
    advisories: Mapped[List["Advisory"]] = relationship("Advisory", back_populates="farm")
    harvests: Mapped[List["ActualHarvest"]] = relationship("ActualHarvest", back_populates="farm")


class Crop(Base, TimestampMixin):
    __tablename__ = "crops"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    yield_model_supported: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    recommendation_supported: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    typical_season: Mapped[str] = mapped_column(String(40), default="Kharif", nullable=False)


class Season(Base, TimestampMixin):
    __tablename__ = "seasons"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(50), unique=True, index=True, nullable=False)
    typical_months: Mapped[str] = mapped_column(String(80), nullable=False)


class SoilRecord(Base, TimestampMixin):
    __tablename__ = "soil_records"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    farm_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("farms.id", ondelete="CASCADE"), index=True, nullable=False)
    nitrogen_kg_ha: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    phosphorus_kg_ha: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    potassium_kg_ha: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    n_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    p_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    k_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    ph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ec_ds_m: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    organic_carbon_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lab_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    farm: Mapped["Farm"] = relationship("Farm", back_populates="soil_records")


class WeatherRecord(Base, TimestampMixin):
    __tablename__ = "weather_records"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    location_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("locations.id"), index=True, nullable=False)
    data_nature: Mapped[str] = mapped_column(String(20), nullable=False)  # observed | forecast | historical | manual
    temp_c: Mapped[float] = mapped_column(Float, nullable=False)
    temp_min_c: Mapped[float] = mapped_column(Float, nullable=False)
    temp_max_c: Mapped[float] = mapped_column(Float, nullable=False)
    humidity_pct: Mapped[float] = mapped_column(Float, nullable=False)
    rainfall_mm_24h: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    source_provider: Mapped[str] = mapped_column(String(80), nullable=False)

    location: Mapped["Location"] = relationship("Location", back_populates="weather_records")


class ModelVersion(Base, TimestampMixin):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("engine_type", "version", name="uq_model_engine_version"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    engine_type: Mapped[str] = mapped_column(String(40), index=True, nullable=False)  # yield_regression | crop_recommendation
    version: Mapped[str] = mapped_column(String(30), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(80), nullable=False)
    metrics_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Prediction(Base, TimestampMixin):
    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_user_created", "user_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    farm_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("farms.id", ondelete="SET NULL"), index=True, nullable=True)
    crop_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("crops.id"), nullable=True)
    season_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("seasons.id"), nullable=True)
    soil_record_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("soil_records.id"), nullable=True)
    weather_record_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("weather_records.id"), nullable=True)
    model_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("model_versions.id"), nullable=True)

    prediction_type: Mapped[str] = mapped_column(String(30), default="yield", nullable=False)
    input_payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    predicted_yield_t_ha: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    estimated_production_tonnes: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    shap_explanation_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    crop_recommendation_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    uncertainty_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    model_version_tag: Mapped[str] = mapped_column(String(30), default="v1.0.0", nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="predictions")
    farm: Mapped[Optional["Farm"]] = relationship("Farm", back_populates="predictions")
    advisories: Mapped[List["Advisory"]] = relationship("Advisory", back_populates="prediction")
    actual_harvest: Mapped[Optional["ActualHarvest"]] = relationship("ActualHarvest", back_populates="prediction", uselist=False)


class Advisory(Base, TimestampMixin):
    __tablename__ = "advisories"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    farm_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("farms.id", ondelete="SET NULL"), index=True, nullable=True)
    prediction_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("predictions.id", ondelete="SET NULL"), nullable=True)

    crop_name: Mapped[str] = mapped_column(String(80), nullable=False)
    season_name: Mapped[str] = mapped_column(String(50), nullable=False)
    advisory_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    rules_triggered_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    rag_citations_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    weather_alerts_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="advisories")
    farm: Mapped[Optional["Farm"]] = relationship("Farm", back_populates="advisories")
    prediction: Mapped[Optional["Prediction"]] = relationship("Prediction", back_populates="advisories")


class KnowledgeDocument(Base, TimestampMixin):
    __tablename__ = "knowledge_documents"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    source_institution: Mapped[str] = mapped_column(String(200), nullable=False)
    publication_date: Mapped[str] = mapped_column(String(40), nullable=False)
    region: Mapped[str] = mapped_column(String(80), nullable=False)
    season: Mapped[str] = mapped_column(String(40), nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class ActualHarvest(Base, TimestampMixin):
    """
    Stores farmer-reported actual harvest for comparison & audit.
    NEVER triggers automatic model retraining.
    """

    __tablename__ = "actual_harvests"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    farm_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("farms.id", ondelete="CASCADE"), index=True, nullable=False)
    prediction_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("predictions.id", ondelete="SET NULL"), nullable=True)
    crop_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("crops.id"), nullable=True)
    season_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True), ForeignKey("seasons.id"), nullable=True)

    harvest_year: Mapped[int] = mapped_column(Integer, nullable=False)
    actual_area_hectares: Mapped[float] = mapped_column(Float, nullable=False)
    actual_production_tonnes: Mapped[float] = mapped_column(Float, nullable=False)
    actual_yield_t_ha: Mapped[float] = mapped_column(Float, nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    farm: Mapped["Farm"] = relationship("Farm", back_populates="harvests")
    prediction: Mapped[Optional["Prediction"]] = relationship("Prediction", back_populates="actual_harvest")
