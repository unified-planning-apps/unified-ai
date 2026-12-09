"""Real weather data: Open-Meteo forecast and NASA POWER history (no API key needed)."""
from __future__ import annotations

import time
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import httpx

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
_cache: dict[str, tuple[float, Any]] = {}


def _get_cached(key: str, ttl: float) -> Any | None:
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    return None


def _put(key: str, value: Any) -> Any:
    _cache[key] = (time.time(), value)
    return value


async def fetch_forecast(lat: float, lon: float, days: int = 7) -> dict[str, Any]:
    key = f"fc:{lat:.2f}:{lon:.2f}:{days}"
    cached = _get_cached(key, 1800)
    if cached is not None:
        return cached
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
        "hourly": "relative_humidity_2m",
        "timezone": "Africa/Nairobi",
        "forecast_days": days,
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.get(FORECAST_URL, params=params)
        response.raise_for_status()
        data = response.json()
    return _put(key, parse_forecast(data))


def parse_forecast(data: dict[str, Any]) -> dict[str, Any]:
    daily = data.get("daily", {})
    humidity: dict[str, list[float]] = defaultdict(list)
    hourly = data.get("hourly", {})
    for stamp, value in zip(hourly.get("time", []), hourly.get("relative_humidity_2m", [])):
        if value is not None:
            humidity[stamp[:10]].append(float(value))
    days = []
    for idx, day in enumerate(daily.get("time", [])):
        def pick(name: str, i: int = idx) -> float | None:
            series = daily.get(name) or []
            return series[i] if i < len(series) else None

        hum = humidity.get(day)
        days.append(
            {
                "date": day,
                "temp_max_c": pick("temperature_2m_max"),
                "temp_min_c": pick("temperature_2m_min"),
                "precipitation_mm": pick("precipitation_sum"),
                "precipitation_probability_pct": pick("precipitation_probability_max"),
                "wind_max_kmh": pick("wind_speed_10m_max"),
                "humidity_mean_pct": round(sum(hum) / len(hum), 1) if hum else None,
            }
        )
    flags = []
    for item in days:
        if (item["precipitation_mm"] or 0) >= 50:
            flags.append({"date": item["date"], "type": "heavy_rain"})
        if (item["temp_max_c"] or 0) >= 38:
            flags.append({"date": item["date"], "type": "extreme_heat"})
        if (item["wind_max_kmh"] or 0) >= 60:
            flags.append({"date": item["date"], "type": "strong_wind"})
    return {"source": "Open-Meteo forecast", "days": days, "flags": flags}


async def fetch_history(lat: float, lon: float, days: int = 30) -> dict[str, Any]:
    key = f"hist:{lat:.2f}:{lon:.2f}:{days}"
    cached = _get_cached(key, 6 * 3600)
    if cached is not None:
        return cached
    end = date.today() - timedelta(days=3)
    start = end - timedelta(days=days - 1)
    params = {
        "parameters": "T2M,T2M_MIN,T2M_MAX,PRECTOTCORR,RH2M,WS2M",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON",
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(NASA_URL, params=params)
        response.raise_for_status()
        data = response.json()
    return _put(key, parse_history(data))


def parse_history(data: dict[str, Any]) -> dict[str, Any]:
    params = data.get("properties", {}).get("parameter", {})
    t_mean = params.get("T2M", {})
    records = []

    def val(name: str, stamp: str) -> float | None:
        raw = params.get(name, {}).get(stamp)
        return None if raw is None or raw == -999 else float(raw)

    for stamp in sorted(t_mean):
        tm = val("T2M", stamp)
        if tm is None:
            continue
        wind = val("WS2M", stamp)
        records.append(
            {
                "date": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}",
                "temp_mean_c": tm,
                "temp_min_c": val("T2M_MIN", stamp),
                "temp_max_c": val("T2M_MAX", stamp),
                "precipitation_mm": val("PRECTOTCORR", stamp),
                "humidity_pct": val("RH2M", stamp),
                "wind_kmh": round(wind * 3.6, 1) if wind is not None else None,
            }
        )
    return {"source": "NASA POWER daily reanalysis", "records": records}
