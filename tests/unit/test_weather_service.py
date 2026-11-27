"""
Unit tests for Phase 8: Weather Integration (`weather_service.py`).
Tests unit normalization, caching, API failure fallback, forecast aggregation,
data_nature labeling, and crop-specific weather-risk alerts.
"""

from unittest.mock import patch
import pytest

from backend.app.services.weather_service import WeatherService


def _mock_current_payload():
    return {
        "name": "Ludhiana",
        "coord": {"lat": 30.9, "lon": 75.85},
        "main": {"temp": 36.2, "temp_min": 21.0, "temp_max": 37.5, "humidity": 42.0},
        "rain": {"1h": 0.0},
        "wind": {"speed": 3.4},
        "weather": [{"description": "clear sky"}],
    }


def _mock_forecast_payload():
    return {
        "city": {"name": "Ludhiana"},
        "list": [
            {
                "dt_txt": "2026-04-01 09:00:00",
                "main": {"temp": 34.0, "temp_min": 20.0, "temp_max": 36.0, "humidity": 40.0},
                "rain": {"3h": 2.5},
            },
            {
                "dt_txt": "2026-04-01 15:00:00",
                "main": {"temp": 38.0, "temp_min": 22.0, "temp_max": 39.0, "humidity": 35.0},
                "rain": {"3h": 0.0},
            },
            {
                "dt_txt": "2026-04-02 12:00:00",
                "main": {"temp": 31.0, "temp_min": 19.0, "temp_max": 33.0, "humidity": 65.0},
                "rain": {"3h": 12.0},
            },
        ],
    }


def test_current_weather_observed_and_cached():
    svc = WeatherService(api_key="dummy_key", cache_ttl_seconds=600)
    with patch.object(svc, "_http_get_json", return_value=_mock_current_payload()) as mock_get:
        obs1 = svc.get_current_weather(city_or_district="Ludhiana", state="Punjab")
        obs2 = svc.get_current_weather(city_or_district="Ludhiana", state="Punjab")

    assert mock_get.call_count == 1  # Second call served from TTL cache
    assert obs1.data_nature == "observed"
    assert obs1.is_cached is False
    assert obs2.is_cached is True
    assert obs1.temp_max_c == 37.5


def test_forecast_aggregation_and_data_nature():
    svc = WeatherService(api_key="dummy_key")
    with patch.object(svc, "_http_get_json", return_value=_mock_forecast_payload()):
        fc = svc.get_forecast(latitude=30.9, longitude=75.85)

    assert fc["status"] == "OK"
    assert fc["data_nature"] == "forecast"
    assert len(fc["daily_forecast"]) == 2
    assert fc["next_5d_total_rainfall_mm"] == pytest.approx(14.5)
    assert fc["daily_forecast"][0]["data_nature"] == "forecast"


def test_api_failure_falls_back_to_manual():
    svc = WeatherService(api_key="dummy_key")
    with patch.object(svc, "_http_get_json", side_effect=TimeoutError("timed out")):
        obs = svc.get_current_weather(
            city_or_district="Ludhiana",
            manual_fallback={"temp_c": 26.0, "humidity_pct": 55.0, "rainfall_mm_24h": 0.0},
        )
    assert obs.data_nature == "manual"
    assert obs.is_fallback is True
    assert "timed out" in (obs.fallback_reason or "")


def test_missing_api_key_without_manual_raises():
    svc = WeatherService(api_key="")
    with pytest.raises(RuntimeError):
        svc.get_current_weather(city_or_district="Ludhiana")


def test_crop_specific_weather_alerts():
    svc = WeatherService(api_key="")
    # 36°C triggers HEAT_STRESS for Wheat (>=35°C) but NOT for Cotton (>=42°C)
    obs_hot = svc.build_manual_observation(
        location_label="Ludhiana",
        temp_c=30.0,
        temp_min_c=16.0,
        temp_max_c=36.0,
        humidity_pct=45.0,
        rainfall_mm_24h=0.0,
    )
    wheat_alerts = {a.alert_type for a in svc.evaluate_weather_risks(obs_hot, "Wheat")}
    cotton_alerts = {a.alert_type for a in svc.evaluate_weather_risks(obs_hot, "Cotton")}
    assert "HEAT_STRESS" in wheat_alerts
    assert "UNUSUAL_TEMPERATURE" in wheat_alerts  # 36 - 16 = 20°C >= 18°C
    assert "HEAT_STRESS" not in cotton_alerts

    # Frost + heavy rain test for Chickpea
    obs_extreme = svc.build_manual_observation(
        location_label="Bathinda",
        temp_c=10.0,
        temp_min_c=1.0,
        temp_max_c=18.0,
        humidity_pct=90.0,
        rainfall_mm_24h=40.0,
    )
    chickpea_alerts = {a.alert_type for a in svc.evaluate_weather_risks(obs_extreme, "Chickpea")}
    assert {"FROST_RISK", "HEAVY_RAINFALL", "HIGH_HUMIDITY"}.issubset(chickpea_alerts)
