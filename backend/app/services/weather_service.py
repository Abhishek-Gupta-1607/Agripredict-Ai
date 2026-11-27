"""
Phase 8: Weather Integration Service (`weather_service.py`).

Capabilities:
  - Fetch current (observed) weather and 5-day forecast from OpenWeatherMap
  - Support city, district, or latitude/longitude lookup
  - Normalize all measurements to metric units (°C, %, mm, m/s)
  - In-memory TTL cache + graceful API failure handling
  - Explicit manual fallback when API key is missing or provider fails
  - Crop-specific weather-risk alerts (heat stress, heavy rain, frost, drought, unusual swing)
  - Strict separation and labeling of `observed`, `forecast`, `historical`, and `manual` values
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request
import yaml


WeatherDataNature = Literal["observed", "forecast", "historical", "manual"]

BASE_DIR = Path(__file__).resolve().parents[3]
DEFAULT_THRESHOLDS_PATH = BASE_DIR / "advisory" / "configs" / "weather_thresholds.yaml"
DEFAULT_HISTORICAL_WEATHER_PATH = BASE_DIR / "data" / "raw" / "weather" / "nasa_power_daily.csv"


@dataclass
class WeatherObservation:
    """Normalized weather snapshot clearly labeled as observed, forecast, historical, or manual."""

    location_label: str
    latitude: Optional[float]
    longitude: Optional[float]
    temp_c: float
    temp_min_c: float
    temp_max_c: float
    humidity_pct: float
    rainfall_mm_24h: float
    rainfall_mm_7d_est: Optional[float]
    wind_speed_mps: Optional[float]
    condition: str
    data_nature: WeatherDataNature
    source_provider: str
    fetched_at_utc: str
    is_cached: bool = False
    is_fallback: bool = False
    fallback_reason: Optional[str] = None


@dataclass
class WeatherRiskAlert:
    """Single crop-specific weather risk alert."""

    alert_type: str  # "HEAT_STRESS" | "HEAVY_RAINFALL" | "FROST_RISK" | "DROUGHT_RISK" | "UNUSUAL_TEMPERATURE" | "HIGH_HUMIDITY"
    severity: str    # "high" | "warning"
    crop: str
    message: str
    threshold_used: str
    data_nature: WeatherDataNature
    source_reference: str


class WeatherService:
    """
    Production-style weather integration service with caching, unit normalization,
    manual fallback, and crop-specific alert generation.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openweathermap.org/data/2.5",
        cache_ttl_seconds: int = 900,
        thresholds_path: Path = DEFAULT_THRESHOLDS_PATH,
        timeout_seconds: int = 10,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("OPENWEATHER_API_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self.cache_ttl_seconds = cache_ttl_seconds
        self.timeout_seconds = timeout_seconds
        self._cache: Dict[str, Tuple[float, Any]] = {}

        with open(thresholds_path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        self.default_thresholds: Dict[str, float] = cfg.get("default_thresholds", {})
        self.crop_thresholds: Dict[str, Dict[str, Any]] = cfg.get("crop_specific_thresholds", {})

    def _get_cached(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if entry is None:
            return None
        ts, payload = entry
        if (time.monotonic() - ts) > self.cache_ttl_seconds:
            self._cache.pop(key, None)
            return None
        return payload

    def _set_cached(self, key: str, payload: Any) -> None:
        self._cache[key] = (time.monotonic(), payload)

    def _http_get_json(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        query_str = urllib.parse.urlencode(params)
        url = f"{self.base_url}/{endpoint}?{query_str}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _build_query_params(
        api_key: str,
        city_or_district: Optional[str] = None,
        state: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if latitude is not None and longitude is not None:
            cache_key = f"lat={latitude:.4f},lon={longitude:.4f}"
            params = {"lat": latitude, "lon": longitude, "appid": api_key, "units": "metric"}
            return cache_key, params
        if city_or_district:
            q = f"{city_or_district.strip()},IN" if not state else f"{city_or_district.strip()},{state.strip()},IN"
            cache_key = f"q={q.lower()}"
            params = {"q": q, "appid": api_key, "units": "metric"}
            return cache_key, params
        raise ValueError("Provide either (latitude, longitude) or city_or_district.")

    @staticmethod
    def _normalize_openweather_current(payload: Dict[str, Any]) -> WeatherObservation:
        main = payload.get("main", {})
        rain = payload.get("rain", {})
        wind = payload.get("wind", {})
        coord = payload.get("coord", {})
        weather_list = payload.get("weather", [{}])

        rain_1h = float(rain.get("1h", 0.0) or 0.0)
        rain_3h = float(rain.get("3h", 0.0) or 0.0)
        rain_24h = rain_3h if rain_3h > 0 else rain_1h

        return WeatherObservation(
            location_label=str(payload.get("name", "Unknown")),
            latitude=coord.get("lat"),
            longitude=coord.get("lon"),
            temp_c=round(float(main["temp"]), 2),
            temp_min_c=round(float(main.get("temp_min", main["temp"])), 2),
            temp_max_c=round(float(main.get("temp_max", main["temp"])), 2),
            humidity_pct=round(float(main["humidity"]), 2),
            rainfall_mm_24h=round(rain_24h, 2),
            rainfall_mm_7d_est=None,
            wind_speed_mps=round(float(wind.get("speed", 0.0)), 2),
            condition=str(weather_list[0].get("description", "clear")),
            data_nature="observed",
            source_provider="openweathermap_current",
            fetched_at_utc=datetime.now(timezone.utc).isoformat(),
            is_cached=False,
            is_fallback=False,
        )

    @staticmethod
    def build_manual_observation(
        location_label: str,
        temp_c: float,
        temp_min_c: Optional[float] = None,
        temp_max_c: Optional[float] = None,
        humidity_pct: float = 60.0,
        rainfall_mm_24h: float = 0.0,
        rainfall_mm_7d_est: Optional[float] = None,
        reason: str = "Manual user-supplied weather observation",
    ) -> WeatherObservation:
        """Create a clearly labeled manual fallback WeatherObservation."""
        t_min = temp_min_c if temp_min_c is not None else temp_c
        t_max = temp_max_c if temp_max_c is not None else temp_c
        if t_min > t_max:
            raise ValueError("temp_min_c cannot exceed temp_max_c.")
        if not (0.0 <= humidity_pct <= 100.0):
            raise ValueError("humidity_pct must be between 0 and 100.")
        if rainfall_mm_24h < 0.0:
            raise ValueError("rainfall_mm_24h cannot be negative.")

        return WeatherObservation(
            location_label=location_label,
            latitude=None,
            longitude=None,
            temp_c=round(float(temp_c), 2),
            temp_min_c=round(float(t_min), 2),
            temp_max_c=round(float(t_max), 2),
            humidity_pct=round(float(humidity_pct), 2),
            rainfall_mm_24h=round(float(rainfall_mm_24h), 2),
            rainfall_mm_7d_est=round(float(rainfall_mm_7d_est), 2) if rainfall_mm_7d_est is not None else None,
            wind_speed_mps=None,
            condition="manual_entry",
            data_nature="manual",
            source_provider="manual_input",
            fetched_at_utc=datetime.now(timezone.utc).isoformat(),
            is_cached=False,
            is_fallback=True,
            fallback_reason=reason,
        )

    def get_current_weather(
        self,
        city_or_district: Optional[str] = None,
        state: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        manual_fallback: Optional[Dict[str, Any]] = None,
    ) -> WeatherObservation:
        """Fetch live observed weather with caching and explicit manual fallback on error."""
        cache_key, params = self._build_query_params(
            self.api_key or "no_key",
            city_or_district=city_or_district,
            state=state,
            latitude=latitude,
            longitude=longitude,
        )
        full_cache_key = f"current::{cache_key}"
        cached = self._get_cached(full_cache_key)
        if cached is not None:
            obs_copy = WeatherObservation(**asdict(cached))
            obs_copy.is_cached = True
            return obs_copy

        loc_label = city_or_district or f"({latitude}, {longitude})"

        if not self.api_key:
            if manual_fallback is not None:
                return self.build_manual_observation(
                    location_label=loc_label,
                    reason="OPENWEATHER_API_KEY not configured; using manual input.",
                    **manual_fallback,
                )
            raise RuntimeError(
                "OPENWEATHER_API_KEY is not configured and no manual_fallback was supplied."
            )

        try:
            payload = self._http_get_json("weather", params)
            obs = self._normalize_openweather_current(payload)
            self._set_cached(full_cache_key, obs)
            return obs
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
            if manual_fallback is not None:
                return self.build_manual_observation(
                    location_label=loc_label,
                    reason=f"Weather API error ({exc}); using manual fallback.",
                    **manual_fallback,
                )
            raise RuntimeError(f"Failed to fetch live weather for '{loc_label}': {exc}") from exc

    def get_forecast(
        self,
        city_or_district: Optional[str] = None,
        state: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Fetch 5-day / 3-hour forecast from OpenWeatherMap and summarize into daily outlook.
        Every item is explicitly labeled `data_nature="forecast"`.
        """
        if not self.api_key:
            return {
                "location": city_or_district or f"({latitude}, {longitude})",
                "data_nature": "forecast",
                "status": "UNAVAILABLE_NO_API_KEY",
                "daily_forecast": [],
                "next_5d_total_rainfall_mm": None,
                "message": "OPENWEATHER_API_KEY not set; live forecast unavailable.",
            }

        cache_key, params = self._build_query_params(
            self.api_key,
            city_or_district=city_or_district,
            state=state,
            latitude=latitude,
            longitude=longitude,
        )
        full_cache_key = f"forecast::{cache_key}"
        cached = self._get_cached(full_cache_key)
        if cached is not None:
            cached_copy = dict(cached)
            cached_copy["is_cached"] = True
            return cached_copy

        try:
            payload = self._http_get_json("forecast", params)
        except Exception as exc:
            return {
                "location": city_or_district or f"({latitude}, {longitude})",
                "data_nature": "forecast",
                "status": "API_ERROR",
                "daily_forecast": [],
                "next_5d_total_rainfall_mm": None,
                "message": f"Forecast API error: {exc}",
            }

        # Aggregate 3-hour slots into daily forecast summaries
        by_day: Dict[str, Dict[str, Any]] = {}
        for slot in payload.get("list", []):
            day = str(slot.get("dt_txt", ""))[:10]
            if not day:
                continue
            main = slot.get("main", {})
            rain_3h = float(slot.get("rain", {}).get("3h", 0.0) or 0.0)
            entry = by_day.setdefault(
                day,
                {
                    "date": day,
                    "temps": [],
                    "t_mins": [],
                    "t_maxs": [],
                    "humidities": [],
                    "rainfall_mm": 0.0,
                    "data_nature": "forecast",
                },
            )
            entry["temps"].append(float(main["temp"]))
            entry["t_mins"].append(float(main.get("temp_min", main["temp"])))
            entry["t_maxs"].append(float(main.get("temp_max", main["temp"])))
            entry["humidities"].append(float(main["humidity"]))
            entry["rainfall_mm"] += rain_3h

        daily = []
        total_rain = 0.0
        for day in sorted(by_day.keys()):
            d = by_day[day]
            day_rain = round(d["rainfall_mm"], 2)
            total_rain += day_rain
            daily.append(
                {
                    "date": day,
                    "temp_avg_c": round(sum(d["temps"]) / len(d["temps"]), 2),
                    "temp_min_c": round(min(d["t_mins"]), 2),
                    "temp_max_c": round(max(d["t_maxs"]), 2),
                    "humidity_avg_pct": round(sum(d["humidities"]) / len(d["humidities"]), 2),
                    "rainfall_mm": day_rain,
                    "data_nature": "forecast",
                }
            )

        result = {
            "location": str(payload.get("city", {}).get("name", city_or_district or "Unknown")),
            "data_nature": "forecast",
            "status": "OK",
            "source_provider": "openweathermap_5d_3h",
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "is_cached": False,
            "daily_forecast": daily,
            "next_5d_total_rainfall_mm": round(total_rain, 2),
        }
        self._set_cached(full_cache_key, result)
        return result

    def evaluate_weather_risks(
        self,
        observation: WeatherObservation,
        crop: str,
    ) -> List[WeatherRiskAlert]:
        """
        Generate crop-specific weather alerts from an observation or forecast snapshot.
        """
        crop_n = crop.strip().title()
        crop_cfg = self.crop_thresholds.get(crop_n, {})
        source_ref = str(
            crop_cfg.get("source", "IMD / Agromet General Weather Thresholds")
        )

        heat_thresh = float(crop_cfg.get("heat_stress_c", self.default_thresholds.get("heat_stress_c", 40.0)))
        frost_thresh = float(crop_cfg.get("frost_min_c", self.default_thresholds.get("frost_min_c", 2.0)))
        rain_thresh = float(crop_cfg.get("heavy_rain_24h_mm", self.default_thresholds.get("heavy_rain_24h_mm", 50.0)))
        drought_rain = float(self.default_thresholds.get("drought_7d_max_rain_mm", 2.0))
        drought_temp = float(self.default_thresholds.get("drought_temp_min_c", 32.0))
        hum_thresh = float(self.default_thresholds.get("high_humidity_pct", 85.0))
        swing_thresh = float(self.default_thresholds.get("unusual_diurnal_swing_c", 18.0))

        alerts: List[WeatherRiskAlert] = []

        if observation.temp_max_c >= heat_thresh:
            alerts.append(
                WeatherRiskAlert(
                    alert_type="HEAT_STRESS",
                    severity="high",
                    crop=crop_n,
                    message=(
                        f"Max temperature {observation.temp_max_c}°C exceeds {crop_n} heat-stress "
                        f"threshold ({heat_thresh}°C). Irrigate lightly during cool evening hours if moisture is low."
                    ),
                    threshold_used=f"temp_max_c >= {heat_thresh}°C",
                    data_nature=observation.data_nature,
                    source_reference=source_ref,
                )
            )

        if observation.temp_min_c <= frost_thresh:
            alerts.append(
                WeatherRiskAlert(
                    alert_type="FROST_RISK",
                    severity="high",
                    crop=crop_n,
                    message=(
                        f"Min temperature {observation.temp_min_c}°C is at or below frost threshold "
                        f"({frost_thresh}°C) for {crop_n}. Consider light protective irrigation before cold nights."
                    ),
                    threshold_used=f"temp_min_c <= {frost_thresh}°C",
                    data_nature=observation.data_nature,
                    source_reference=source_ref,
                )
            )

        if observation.rainfall_mm_24h >= rain_thresh:
            alerts.append(
                WeatherRiskAlert(
                    alert_type="HEAVY_RAINFALL",
                    severity="high",
                    crop=crop_n,
                    message=(
                        f"24h rainfall ({observation.rainfall_mm_24h} mm) exceeds {crop_n} heavy-rain "
                        f"threshold ({rain_thresh} mm). Clear field drainage and postpone fertilizer/sprays."
                    ),
                    threshold_used=f"rainfall_mm_24h >= {rain_thresh} mm",
                    data_nature=observation.data_nature,
                    source_reference=source_ref,
                )
            )

        if (
            observation.rainfall_mm_7d_est is not None
            and observation.rainfall_mm_7d_est <= drought_rain
            and observation.temp_max_c >= drought_temp
        ):
            alerts.append(
                WeatherRiskAlert(
                    alert_type="DROUGHT_RISK",
                    severity="warning",
                    crop=crop_n,
                    message=(
                        f"Dry spell detected ({observation.rainfall_mm_7d_est} mm rain in 7d, "
                        f"Tmax {observation.temp_max_c}°C). Check root-zone moisture for supplemental irrigation."
                    ),
                    threshold_used=f"rainfall_7d <= {drought_rain} mm & Tmax >= {drought_temp}°C",
                    data_nature=observation.data_nature,
                    source_reference=source_ref,
                )
            )

        if observation.humidity_pct >= hum_thresh:
            alerts.append(
                WeatherRiskAlert(
                    alert_type="HIGH_HUMIDITY",
                    severity="warning",
                    crop=crop_n,
                    message=(
                        f"High relative humidity ({observation.humidity_pct}% >= {hum_thresh}%) elevates "
                        f"fungal/blight risk in {crop_n}. Scout field leaves closely."
                    ),
                    threshold_used=f"humidity_pct >= {hum_thresh}%",
                    data_nature=observation.data_nature,
                    source_reference=source_ref,
                )
            )

        diurnal_swing = observation.temp_max_c - observation.temp_min_c
        if diurnal_swing >= swing_thresh:
            alerts.append(
                WeatherRiskAlert(
                    alert_type="UNUSUAL_TEMPERATURE",
                    severity="warning",
                    crop=crop_n,
                    message=(
                        f"Large diurnal temperature swing ({diurnal_swing:.1f}°C >= {swing_thresh}°C) "
                        "can increase crop thermal stress and dew-related disease pressure."
                    ),
                    threshold_used=f"Tmax - Tmin >= {swing_thresh}°C",
                    data_nature=observation.data_nature,
                    source_reference="Agromet Thermal Variability Guideline",
                )
            )

        return alerts
