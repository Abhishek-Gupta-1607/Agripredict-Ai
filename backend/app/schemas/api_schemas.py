"""Pydantic v2 API Request and Response Schemas."""

from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, ConfigDict, EmailStr, Field


# =========================================================================
# Auth Schemas
# =========================================================================
class UserRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)
    preferred_language: str = Field(default="en", pattern="^(en|hi)$")


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    full_name: str
    email: EmailStr
    preferred_language: str
    role: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


# =========================================================================
# Farm & Lookup Schemas
# =========================================================================
class FarmCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=150)
    state: str = Field(..., min_length=2, max_length=100)
    district: str = Field(..., min_length=2, max_length=120)
    area_hectares: float = Field(..., gt=0)
    irrigation_type: str = Field(default="irrigated", max_length=60)
    soil_type: Optional[str] = Field(default=None, max_length=80)
    # Optional initial soil test values
    soil_n_status: Optional[str] = None
    soil_p_status: Optional[str] = None
    soil_k_status: Optional[str] = None
    soil_ph: Optional[float] = Field(default=None, ge=0.0, le=14.0)
    lab_verified: bool = False


class FarmUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=150)
    area_hectares: Optional[float] = Field(default=None, gt=0)
    irrigation_type: Optional[str] = Field(default=None, max_length=60)
    soil_type: Optional[str] = Field(default=None, max_length=80)


class LocationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    state: str
    district: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class FarmResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    area_hectares: float
    irrigation_type: str
    soil_type: Optional[str]
    location: LocationResponse
    created_at: datetime


class CropResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    name: str
    yield_model_supported: bool
    recommendation_supported: bool
    typical_season: str


# =========================================================================
# Prediction & Recommendation Schemas
# =========================================================================
class YieldPredictionRequest(BaseModel):
    farm_id: Optional[uuid.UUID] = None
    state: str = Field(..., min_length=2)
    district: str = Field(..., min_length=2)
    crop: str = Field(..., min_length=2)
    season: str = Field(..., min_length=2)
    area_hectares: float = Field(..., gt=0)
    prediction_year: int = Field(default=2026, ge=1997, le=2035)


class CropRecommendationRequest(BaseModel):
    farm_id: Optional[uuid.UUID] = None
    n: float = Field(..., ge=0.0, le=500.0)
    p: float = Field(..., ge=0.0, le=500.0)
    k: float = Field(..., ge=0.0, le=500.0)
    temperature: float = Field(..., ge=-10.0, le=60.0)
    humidity: float = Field(..., ge=0.0, le=100.0)
    ph: float = Field(..., ge=0.0, le=14.0)
    rainfall: float = Field(..., ge=0.0, le=5000.0)
    state: Optional[str] = None
    season: Optional[str] = None


# =========================================================================
# Advisory, Chat, Weather, Harvest Schemas
# =========================================================================
class AdvisoryGenerateRequest(BaseModel):
    farm_id: Optional[uuid.UUID] = None
    prediction_id: Optional[uuid.UUID] = None
    state: str
    district: str
    crop: str
    season: str
    area_hectares: float = Field(..., gt=0)
    growth_stage: Optional[str] = None
    soil_n_status: Optional[str] = None
    soil_p_status: Optional[str] = None
    soil_k_status: Optional[str] = None
    soil_ph: Optional[float] = Field(default=None, ge=0.0, le=14.0)
    soil_ec_ds_m: Optional[float] = None
    soil_test_verified: bool = False
    temp_max_c: Optional[float] = None
    temp_min_c: Optional[float] = None
    rainfall_mm_24h: Optional[float] = None
    rainfall_mm_7d: Optional[float] = None
    humidity_pct: Optional[float] = None
    weather_source_type: str = "manual"
    include_yield_prediction: bool = True


class AssistantChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    crop: Optional[str] = None
    season: Optional[str] = None
    top_k: int = Field(default=4, ge=1, le=8)


class HarvestCreateRequest(BaseModel):
    farm_id: uuid.UUID
    prediction_id: Optional[uuid.UUID] = None
    crop: str
    season: str
    harvest_year: int = Field(..., ge=1997, le=2035)
    actual_area_hectares: float = Field(..., gt=0)
    actual_production_tonnes: float = Field(..., ge=0)
    notes: Optional[str] = None
