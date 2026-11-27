"""
Lazy singleton service registry for ML Predictors, SHAP, Hybrid Advisory, and Weather.
"""

from functools import lru_cache
from advisory.rag.advisory_service import HybridFarmAdvisoryService
from backend.app.core.config import get_settings
from backend.app.services.weather_service import WeatherService
from ml.inference.crop_recommender import CropRecommender
from ml.inference.yield_predictor import YieldPredictor


@lru_cache
def get_yield_predictor() -> YieldPredictor:
    return YieldPredictor()


@lru_cache
def get_crop_recommender() -> CropRecommender:
    return CropRecommender()


@lru_cache
def get_advisory_service() -> HybridFarmAdvisoryService:
    return HybridFarmAdvisoryService(
        yield_predictor=get_yield_predictor(),
        crop_recommender=get_crop_recommender(),
    )


@lru_cache
def get_weather_service() -> WeatherService:
    settings = get_settings()
    return WeatherService(api_key=settings.OPENWEATHER_API_KEY)
