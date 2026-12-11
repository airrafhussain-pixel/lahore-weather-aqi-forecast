"""Normalized raw observation schemas and sensor bounds checks (R2, R3, Rule 5)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from src.config import is_within_valid_bounds

DEFAULT_STALE_THRESHOLD_HOURS: float = 3.0


def sanitize_sensor_metric(
    metric_name: str,
    raw_value: float | int | str | None,
) -> tuple[float | None, str | None]:
    """Validate an incoming sensor value against physical bounds (Rule 5).

    Returns `(cleaned_float_or_none, optional_warning)`. Physically impossible values
    (e.g. negative rain, humidity > 100, negative UV, NaN/Inf, or non-numeric strings
    such as AQICN '-') are rejected to `None` with a descriptive quality warning.
    """
    if raw_value is None or isinstance(raw_value, bool):
        return None, None

    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped or stripped == "-":
            return None, f"{metric_name}: missing placeholder {raw_value!r}"
        try:
            numeric = float(stripped)
        except ValueError:
            return None, f"{metric_name}: non-numeric sensor value {raw_value!r}"
    elif isinstance(raw_value, (int, float)):
        numeric = float(raw_value)
    else:
        return None, f"{metric_name}: unsupported value type {type(raw_value).__name__}"

    if not math.isfinite(numeric):
        return None, f"{metric_name}: non-finite value {numeric!r}"

    if not is_within_valid_bounds(metric_name, numeric):
        return None, f"{metric_name}: out-of-bounds reading {numeric!r} rejected"

    # Normalize 360.0 wind direction to 0.0 so all degrees live in [0, 360).
    if metric_name == "wind_dir_deg" and numeric == 360.0:
        numeric = 0.0

    return numeric, None


def check_is_stale(
    observed_at_utc: datetime,
    reference_utc: datetime,
    *,
    max_age_hours: float = DEFAULT_STALE_THRESHOLD_HOURS,
) -> bool:
    """Return True if an observation is older than `max_age_hours` relative to `reference_utc`."""
    return (reference_utc - observed_at_utc) > timedelta(hours=max_age_hours)


@dataclass(frozen=True)
class OpenWeatherRecord:
    """Normalized hourly observation from OpenWeather free endpoints."""

    timestamp_utc: datetime
    observed_at_utc: datetime
    temperature_c: float | None = None
    humidity_pct: float | None = None
    precip_mm: float | None = None
    rain_prob: float | None = None
    wind_speed_ms: float | None = None
    wind_dir_deg: float | None = None
    epa_aqi: float | None = None
    dominant_pollutant: str | None = None
    pm2_5: float | None = None
    pm10: float | None = None
    o3: float | None = None
    no2: float | None = None
    so2: float | None = None
    co: float | None = None
    is_stale: bool = False
    quality_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class AQICNRecord:
    """Normalized live air-quality observation from AQICN (US-EPA 0-500 scale)."""

    timestamp_utc: datetime
    observed_at_utc: datetime
    aqi: float | None = None
    dominant_pollutant: str | None = None
    pm2_5_iaqi: float | None = None
    pm10_iaqi: float | None = None
    o3_iaqi: float | None = None
    no2_iaqi: float | None = None
    so2_iaqi: float | None = None
    co_iaqi: float | None = None
    station_name: str = ""
    is_stale: bool = False
    quality_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpenMeteoRecord:
    """Normalized hourly weather and UV observation from Open-Meteo."""

    timestamp_utc: datetime
    observed_at_utc: datetime
    uv_index: float | None = None
    rain_prob: float | None = None
    precip_mm: float | None = None
    temperature_c: float | None = None
    humidity_pct: float | None = None
    wind_speed_ms: float | None = None
    wind_dir_deg: float | None = None
    is_stale: bool = False
    quality_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class LiveIngestionBundle:
    """Fault-isolated live fetch outcome across all three free sources."""

    fetched_at_utc: datetime
    openweather: OpenWeatherRecord | None = None
    aqicn: AQICNRecord | None = None
    open_meteo: OpenMeteoRecord | None = None
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def any_succeeded(self) -> bool:
        return any(
            rec is not None
            for rec in (self.openweather, self.aqicn, self.open_meteo)
        )

    @property
    def all_failed(self) -> bool:
        return not self.any_succeeded
