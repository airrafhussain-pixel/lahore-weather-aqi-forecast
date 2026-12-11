"""Central configuration, Lahore constants, timezone rules, and metric bounds (R1, R2, Rule 3)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pytz
from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

from src.security.redaction import REDACTED

# =============================================================================
# LAHORE GEOGRAPHY & TIMEZONE CONSTANTS (R1, R2, Rule 5)
# =============================================================================
LAHORE_CITY: str = "Lahore"
LAHORE_LAT: float = 31.5204
LAHORE_LON: float = 74.3587

UTC_TZ = timezone.utc
KARACHI_TZ_NAME: str = "Asia/Karachi"
KARACHI_TZ = pytz.timezone(KARACHI_TZ_NAME)

FORECAST_HORIZON_HOURS: int = 24


# =============================================================================
# TIMEZONE HELPERS: STORE UTC, DISPLAY ASIA/KARACHI (Rule 5)
# =============================================================================
def ensure_utc(
    value: datetime | str | int | float,
    *,
    assume_utc_if_naive: bool = False,
) -> datetime:
    """Normalize a timestamp into an aware UTC datetime.

    By default, naive datetimes raise ValueError so local-vs-UTC ambiguity never
    silently corrupts hourly alignment. Pass assume_utc_if_naive=True only when parsing
    upstream sources documented to emit naive UTC timestamps.
    """
    if isinstance(value, (int, float)):
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Invalid numeric epoch timestamp: {value!r}")
        return datetime.fromtimestamp(value, tz=UTC_TZ)

    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Empty timestamp string cannot be converted to UTC.")
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
    elif isinstance(value, datetime):
        dt = value
    else:
        raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        if not assume_utc_if_naive:
            raise ValueError(
                f"Naive datetime {dt!r} is ambiguous; supply timezone info or set "
                "assume_utc_if_naive=True for verified UTC sources."
            )
        return dt.replace(tzinfo=UTC_TZ)

    return dt.astimezone(UTC_TZ)


def floor_to_utc_hour(
    value: datetime | str | int | float,
    *,
    assume_utc_if_naive: bool = False,
) -> datetime:
    """Normalize a timestamp to UTC and floor to the start of the hour (MM:00:00)."""
    utc_dt = ensure_utc(value, assume_utc_if_naive=assume_utc_if_naive)
    return utc_dt.replace(minute=0, second=0, microsecond=0)


def to_karachi(
    value: datetime | str | int | float,
    *,
    assume_utc_if_naive: bool = False,
) -> datetime:
    """Convert any valid timestamp to Asia/Karachi (PKT, UTC+05:00) for display."""
    utc_dt = ensure_utc(value, assume_utc_if_naive=assume_utc_if_naive)
    return utc_dt.astimezone(KARACHI_TZ)


def format_karachi(
    value: datetime | str | int | float,
    fmt: str = "%Y-%m-%d %H:%M PKT",
    *,
    assume_utc_if_naive: bool = False,
) -> str:
    """Format a timestamp in Asia/Karachi time for dashboard, alerts, and reports."""
    return to_karachi(value, assume_utc_if_naive=assume_utc_if_naive).strftime(fmt)


# =============================================================================
# SIX METRIC GROUPS & EIGHT TARGET SERIES WITH PHYSICAL BOUNDS (R2, Rule 5)
# =============================================================================
METRIC_GROUPS: tuple[str, ...] = (
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "uv_index",
    "wind",
)


@dataclass(frozen=True)
class MetricSpec:
    """Metadata and valid physical bounds for each forecasted target series."""

    name: str
    group: str
    display_name: str
    unit: str
    min_value: float
    max_value: float
    circular: bool = False


METRIC_SPECS: dict[str, MetricSpec] = {
    "aqi": MetricSpec(
        name="aqi",
        group="aqi",
        display_name="Air Quality Index (US-EPA)",
        unit="AQI",
        min_value=0.0,
        max_value=1000.0,
    ),
    "temperature_c": MetricSpec(
        name="temperature_c",
        group="temperature",
        display_name="Temperature",
        unit="°C",
        min_value=-20.0,
        max_value=60.0,
    ),
    "precip_mm": MetricSpec(
        name="precip_mm",
        group="precipitation",
        display_name="Precipitation",
        unit="mm",
        min_value=0.0,
        max_value=500.0,
    ),
    "rain_prob": MetricSpec(
        name="rain_prob",
        group="precipitation",
        display_name="Rain Probability",
        unit="probability",
        min_value=0.0,
        max_value=1.0,
    ),
    "humidity_pct": MetricSpec(
        name="humidity_pct",
        group="humidity",
        display_name="Relative Humidity",
        unit="%",
        min_value=0.0,
        max_value=100.0,
    ),
    "uv_index": MetricSpec(
        name="uv_index",
        group="uv_index",
        display_name="UV Index",
        unit="UVI",
        min_value=0.0,
        max_value=18.0,
    ),
    "wind_speed_ms": MetricSpec(
        name="wind_speed_ms",
        group="wind",
        display_name="Wind Speed",
        unit="m/s",
        min_value=0.0,
        max_value=75.0,
    ),
    "wind_dir_deg": MetricSpec(
        name="wind_dir_deg",
        group="wind",
        display_name="Wind Direction",
        unit="°",
        min_value=0.0,
        max_value=360.0,
        circular=True,
    ),
}

TARGET_COLUMNS: tuple[str, ...] = tuple(METRIC_SPECS.keys())


def get_metric_spec(metric_name: str) -> MetricSpec:
    """Return the MetricSpec for metric_name or raise KeyError if unknown."""
    if metric_name not in METRIC_SPECS:
        raise KeyError(
            f"Unknown metric {metric_name!r}. Valid metrics: {list(TARGET_COLUMNS)}"
        )
    return METRIC_SPECS[metric_name]


def is_within_valid_bounds(metric_name: str, value: float | int | None) -> bool:
    """Return True if an incoming sensor observation is finite and within physical bounds."""
    spec = get_metric_spec(metric_name)
    if value is None or isinstance(value, bool):
        return False
    val = float(value)
    if not math.isfinite(val):
        return False
    if spec.circular:
        return 0.0 <= val <= 360.0
    return spec.min_value <= val <= spec.max_value


def clip_metric_value(metric_name: str, value: float | int) -> float:
    """Clamp model predictions to valid physical ranges (or wrap circular degrees to [0, 360)).

    NaN values are preserved as float('nan') so callers can explicitly detect missingness;
    infinite values raise ValueError.
    """
    spec = get_metric_spec(metric_name)
    if isinstance(value, bool):
        raise TypeError("Boolean is not a valid metric value.")
    val = float(value)
    if math.isnan(val):
        return float("nan")
    if math.isinf(val):
        raise ValueError(f"Infinite value {val!r} is invalid for metric {metric_name!r}.")

    if spec.circular:
        wrapped = val % 360.0
        # Guard against floating-point edge like -1e-16 % 360.0 == 360.0
        return 0.0 if wrapped >= 360.0 else wrapped

    return min(max(val, spec.min_value), spec.max_value)


# =============================================================================
# ENVIRONMENT SETTINGS WITH MASKED SECRETS (Rule 3)
# =============================================================================
def _mask_secret(secret: SecretStr | None) -> str:
    """Return REDACTED if a non-empty secret is configured, else '<unset>'."""
    if secret is None or not secret.get_secret_value():
        return "<unset>"
    return REDACTED


class Settings(BaseModel):
    """Runtime settings loaded from environment variables without exposing secret values."""

    target_city: str = Field(default=LAHORE_CITY)
    target_lat: float = Field(default=LAHORE_LAT)
    target_lon: float = Field(default=LAHORE_LON)
    display_timezone: str = Field(default=KARACHI_TZ_NAME)

    openweather_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    aqicn_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    hopsworks_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    hopsworks_project_name: str = Field(default="")
    hopsworks_host: str = Field(default="c.app.hopsworks.ai")
    groq_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    groq_model: str = Field(default="llama-3.3-70b-versatile")
    github_pat: SecretStr = Field(default_factory=lambda: SecretStr(""))
    github_repo: str = Field(default="airrafhussain-pixel/lahore-weather-aqi-forecast")

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "Settings":
        """Load settings from process environment (and local .env if present)."""
        if load_dotenv_file:
            load_dotenv(override=False)

        return cls(
            target_city=os.getenv("TARGET_CITY", LAHORE_CITY),
            target_lat=float(os.getenv("TARGET_LAT", str(LAHORE_LAT))),
            target_lon=float(os.getenv("TARGET_LON", str(LAHORE_LON))),
            display_timezone=os.getenv("DISPLAY_TIMEZONE", KARACHI_TZ_NAME),
            openweather_api_key=SecretStr(os.getenv("OPENWEATHER_API_KEY", "")),
            aqicn_api_key=SecretStr(os.getenv("AQICN_API_KEY", "")),
            hopsworks_api_key=SecretStr(os.getenv("HOPSWORKS_API_KEY", "")),
            hopsworks_project_name=os.getenv("HOPSWORKS_PROJECT_NAME", ""),
            hopsworks_host=os.getenv("HOPSWORKS_HOST", "c.app.hopsworks.ai"),
            groq_api_key=SecretStr(os.getenv("GROQ_API_KEY", "")),
            groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            github_pat=SecretStr(os.getenv("GITHUB_PAT", "")),
            github_repo=os.getenv(
                "GITHUB_REPO", "airrafhussain-pixel/lahore-weather-aqi-forecast"
            ),
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a dictionary safe for logging or UI inspection with all secrets masked."""
        return {
            "target_city": self.target_city,
            "target_lat": self.target_lat,
            "target_lon": self.target_lon,
            "display_timezone": self.display_timezone,
            "openweather_api_key": _mask_secret(self.openweather_api_key),
            "aqicn_api_key": _mask_secret(self.aqicn_api_key),
            "hopsworks_api_key": _mask_secret(self.hopsworks_api_key),
            "hopsworks_project_name": self.hopsworks_project_name,
            "hopsworks_host": self.hopsworks_host,
            "groq_api_key": _mask_secret(self.groq_api_key),
            "groq_model": self.groq_model,
            "github_pat": _mask_secret(self.github_pat),
            "github_repo": self.github_repo,
        }

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v!r}" for k, v in self.to_safe_dict().items())
        return f"Settings({fields})"

    def __str__(self) -> str:
        return self.__repr__()
