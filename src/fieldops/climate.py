"""Recent weather per region (Open-Meteo, no API key) and a simple climate-suitability indicator.

The suitability indicator is NOT a prediction model. It combines three well-known drivers of malaria
transmission (temperature close to 26 C, recent rainfall that fills breeding sites, humidity) into a 0-100
score so that coordinators can see where the weather currently favours transmission.
"""
from __future__ import annotations

import time
from typing import Any

import httpx
from loguru import logger

API_URL = "https://api.open-meteo.com/v1/forecast"
PAST_DAYS = 28
FORECAST_DAYS = 7
CACHE_TTL_SECONDS = 3 * 3600

_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def http_client() -> httpx.AsyncClient:
    """Overridable in tests."""
    return httpx.AsyncClient(timeout=12.0)


def _clean(values: list[Any]) -> list[float]:
    return [float(v) for v in values if v is not None]


def _mean(values: list[Any]) -> float | None:
    vals = _clean(values)
    return sum(vals) / len(vals) if vals else None


def _sum(values: list[Any]) -> float | None:
    vals = _clean(values)
    return sum(vals) if vals else None


def _r1(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


def suitability(temp_c: float | None, rain_week_mm: float | None, humidity_pct: float | None) -> float | None:
    """0-100 indicator. Temperature 50 percent, rainfall 30 percent, humidity 20 percent."""
    if temp_c is None:
        return None
    f_temp = max(0.0, 1.0 - ((temp_c - 26.0) / 9.0) ** 2)  # 0 below 17 C and above 35 C, 1 at 26 C
    f_rain = min(1.0, max(0.0, (rain_week_mm or 0.0) / 40.0))  # saturates at 40 mm per week
    f_hum = min(1.0, max(0.0, ((humidity_pct if humidity_pct is not None else 60.0) - 40.0) / 40.0))
    return round(100.0 * (0.5 * f_temp + 0.3 * f_rain + 0.2 * f_hum), 1)


def summarise(daily: dict[str, Any], past_days: int = PAST_DAYS) -> dict[str, Any] | None:
    """Turn the daily series (past days then forecast) into the figures used by the application."""
    times = daily.get("time") or []
    temps = daily.get("temperature_2m_mean") or []
    rain = daily.get("precipitation_sum") or []
    hum = daily.get("relative_humidity_2m_mean") or []
    if len(times) < past_days or len(temps) < past_days:
        return None
    p_temp, p_rain, p_hum = temps[:past_days], rain[:past_days], hum[:past_days]
    temp = _mean(p_temp[-14:])
    rain_28 = _sum(p_rain)
    humidity = _mean(p_hum[-14:])
    week_avg = rain_28 / 4.0 if rain_28 is not None else None
    return {
        "temp_mean_c": _r1(temp),
        "rain_7d_mm": _r1(_sum(p_rain[-7:])),
        "rain_28d_mm": _r1(rain_28),
        "rain_week_avg_mm": _r1(week_avg),
        "humidity_pct": _r1(humidity),
        "rain_forecast_7d_mm": _r1(_sum(rain[past_days:past_days + FORECAST_DAYS])),
        "observed_until": times[past_days - 1],
        "suitability": suitability(temp, week_avg, humidity),
        "source": "Open-Meteo",
    }


async def region_climate(region_id: str, latitude: float | None, longitude: float | None) -> dict[str, Any] | None:
    """Recent weather for one region. Cached for three hours; returns None when the service is unreachable."""
    if latitude is None or longitude is None:
        return None
    cached = _cache.get(region_id)
    if cached and time.time() - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]
    params = {
        "latitude": latitude, "longitude": longitude, "timezone": "auto",
        "daily": "temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean",
        "past_days": PAST_DAYS, "forecast_days": FORECAST_DAYS,
    }
    try:
        async with http_client() as client:
            response = await client.get(API_URL, params=params)
            response.raise_for_status()
            summary = summarise(response.json().get("daily", {}))
    except Exception as exc:  # noqa: BLE001 - never block a prediction run on the weather service
        logger.warning("Climate unavailable for {}: {}", region_id, exc)
        return None
    if summary is not None:
        _cache[region_id] = (time.time(), summary)
    return summary
