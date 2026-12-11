"""Multi-source hourly fusion and UTC grid alignment for Lahore (R2, R3, R4).

Documented Fusion Policy:
1. All timestamps are floored to hourly UTC (`timestamp_utc`). Duplicate timestamps
   keep the most recently observed record (`observed_at_utc`), making reruns idempotent.
2. AQI (US-EPA 0-500 scale):
   - Primary: non-stale AQICN US-EPA AQI (`aqicn_aqi`).
   - Fallback: non-stale OpenWeather EPA-converted AQI (`ow_epa_aqi`).
   - Last resort before causal imputation: stale AQICN, then stale OpenWeather EPA AQI.
   - Raw OpenWeather 1-5 index is NEVER stored or averaged. Both `aqicn_aqi` and
     `ow_epa_aqi` are preserved alongside fused `aqi` and raw pollutants (`pm2_5`..`co`).
3. Weather (`temperature_c`, `humidity_pct`, `precip_mm`, `wind_speed_ms`, `wind_dir_deg`):
   - Primary in live mode: non-stale OpenWeather.
   - Fallback / historical backfill: Open-Meteo hourly observation.
4. UV Index (`uv_index`):
   - Open-Meteo `uv_index`. During strict Lahore night hours (20:00-04:00 PKT,
     i.e. 15:00-23:00 UTC), missing solar UV deterministically resolves to `0.0`.
5. Rain Probability (`rain_prob` in [0, 1]):
   - Primary: OpenWeather `/forecast` `pop`, fallback Open-Meteo `rain_prob`.
   - Historical archive fallback when `precip_mm` is observed: empirical hourly rain
     occurrence `1.0 if precip_mm >= 0.1 else 0.0` (consistent with +24h target definition).
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.config import KARACHI_TZ, TARGET_COLUMNS, ensure_utc, floor_to_utc_hour
from src.ingestion.schemas import (
    AQICNRecord,
    LiveIngestionBundle,
    OpenMeteoRecord,
    OpenWeatherRecord,
)

RAIN_EVENT_MM: float = 0.1

RAW_OBSERVATION_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "observed_at_utc",
    "aqi",
    "temperature_c",
    "precip_mm",
    "rain_prob",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
    "wind_dir_deg",
    "aqicn_aqi",
    "ow_epa_aqi",
    "pm2_5",
    "pm10",
    "o3",
    "no2",
    "so2",
    "co",
    "aqi_source",
    "weather_source",
)

# Lahore strict night hours in Asia/Karachi local time where solar UV is physically zero.
_LAHORE_STRICT_NIGHT_HOURS_PKT: frozenset[int] = frozenset({20, 21, 22, 23, 0, 1, 2, 3, 4})


def _is_valid_num(val: float | int | None) -> bool:
    return val is not None and not isinstance(val, bool) and math.isfinite(float(val))


def _pick_first_valid(*candidates: tuple[float | None, str]) -> tuple[float, str]:
    """Return `(value, source_label)` for the first finite candidate, else `(np.nan, 'missing')`."""
    for val, label in candidates:
        if _is_valid_num(val):
            return float(val), label  # type: ignore[arg-type]
    return float("nan"), "missing"


def _resolve_uv(raw_uv: float | None, hour_utc: datetime) -> float:
    if _is_valid_num(raw_uv):
        return float(raw_uv)  # type: ignore[arg-type]
    hour_pkt = hour_utc.astimezone(KARACHI_TZ).hour
    if hour_pkt in _LAHORE_STRICT_NIGHT_HOURS_PKT:
        return 0.0
    return float("nan")


def _fuse_single_hour(
    hour_utc: datetime,
    ow: OpenWeatherRecord | None,
    aqicn: AQICNRecord | None,
    om: OpenMeteoRecord | None,
) -> dict[str, Any]:
    """Fuse available per-source observations at `hour_utc` into one canonical record."""
    aqicn_fresh = (
        aqicn.aqi if (aqicn is not None and not aqicn.is_stale) else None
    )
    ow_aqi_fresh = (
        ow.epa_aqi if (ow is not None and not ow.is_stale) else None
    )
    aqicn_stale = aqicn.aqi if (aqicn is not None and aqicn.is_stale) else None
    ow_aqi_stale = ow.epa_aqi if (ow is not None and ow.is_stale) else None

    fused_aqi, aqi_source = _pick_first_valid(
        (aqicn_fresh, "aqicn"),
        (ow_aqi_fresh, "openweather_epa"),
        (aqicn_stale, "aqicn_stale"),
        (ow_aqi_stale, "openweather_epa_stale"),
    )

    ow_fresh = ow if (ow is not None and not ow.is_stale) else None
    om_fresh = om if (om is not None and not om.is_stale) else None
    ow_stale = ow if (ow is not None and ow.is_stale) else None
    om_stale = om if (om is not None and om.is_stale) else None

    temp_c, temp_src = _pick_first_valid(
        (ow_fresh.temperature_c if ow_fresh else None, "openweather"),
        (om_fresh.temperature_c if om_fresh else None, "open_meteo"),
        (ow_stale.temperature_c if ow_stale else None, "openweather_stale"),
        (om_stale.temperature_c if om_stale else None, "open_meteo_stale"),
    )
    humidity_pct, _ = _pick_first_valid(
        (ow_fresh.humidity_pct if ow_fresh else None, "openweather"),
        (om_fresh.humidity_pct if om_fresh else None, "open_meteo"),
        (ow_stale.humidity_pct if ow_stale else None, "openweather_stale"),
        (om_stale.humidity_pct if om_stale else None, "open_meteo_stale"),
    )
    precip_mm, _ = _pick_first_valid(
        (ow_fresh.precip_mm if ow_fresh else None, "openweather"),
        (om_fresh.precip_mm if om_fresh else None, "open_meteo"),
        (ow_stale.precip_mm if ow_stale else None, "openweather_stale"),
        (om_stale.precip_mm if om_stale else None, "open_meteo_stale"),
    )
    wind_speed_ms, _ = _pick_first_valid(
        (ow_fresh.wind_speed_ms if ow_fresh else None, "openweather"),
        (om_fresh.wind_speed_ms if om_fresh else None, "open_meteo"),
        (ow_stale.wind_speed_ms if ow_stale else None, "openweather_stale"),
        (om_stale.wind_speed_ms if om_stale else None, "open_meteo_stale"),
    )
    wind_dir_deg, _ = _pick_first_valid(
        (ow_fresh.wind_dir_deg if ow_fresh else None, "openweather"),
        (om_fresh.wind_dir_deg if om_fresh else None, "open_meteo"),
        (ow_stale.wind_dir_deg if ow_stale else None, "openweather_stale"),
        (om_stale.wind_dir_deg if om_stale else None, "open_meteo_stale"),
    )

    empirical_rain_prob = (
        (1.0 if precip_mm >= RAIN_EVENT_MM else 0.0)
        if math.isfinite(precip_mm)
        else None
    )
    rain_prob, _ = _pick_first_valid(
        (ow_fresh.rain_prob if ow_fresh else None, "openweather"),
        (om_fresh.rain_prob if om_fresh else None, "open_meteo"),
        (ow_stale.rain_prob if ow_stale else None, "openweather_stale"),
        (om_stale.rain_prob if om_stale else None, "open_meteo_stale"),
        (empirical_rain_prob, "observed_precip_indicator"),
    )

    raw_uv = om.uv_index if om is not None else None
    uv_index = _resolve_uv(raw_uv, hour_utc)

    observed_candidates = [
        rec.observed_at_utc
        for rec in (ow, aqicn, om)
        if rec is not None and rec.observed_at_utc is not None
    ]
    observed_at = max(observed_candidates) if observed_candidates else hour_utc

    return {
        "timestamp_utc": hour_utc,
        "observed_at_utc": observed_at,
        "aqi": fused_aqi,
        "temperature_c": temp_c,
        "precip_mm": precip_mm,
        "rain_prob": rain_prob,
        "humidity_pct": humidity_pct,
        "uv_index": uv_index,
        "wind_speed_ms": wind_speed_ms,
        "wind_dir_deg": wind_dir_deg,
        "aqicn_aqi": float(aqicn.aqi) if (aqicn and _is_valid_num(aqicn.aqi)) else float("nan"),
        "ow_epa_aqi": float(ow.epa_aqi) if (ow and _is_valid_num(ow.epa_aqi)) else float("nan"),
        "pm2_5": float(ow.pm2_5) if (ow and _is_valid_num(ow.pm2_5)) else float("nan"),
        "pm10": float(ow.pm10) if (ow and _is_valid_num(ow.pm10)) else float("nan"),
        "o3": float(ow.o3) if (ow and _is_valid_num(ow.o3)) else float("nan"),
        "no2": float(ow.no2) if (ow and _is_valid_num(ow.no2)) else float("nan"),
        "so2": float(ow.so2) if (ow and _is_valid_num(ow.so2)) else float("nan"),
        "co": float(ow.co) if (ow and _is_valid_num(ow.co)) else float("nan"),
        "aqi_source": aqi_source,
        "weather_source": temp_src,
    }


def fuse_live_bundle(
    bundle: LiveIngestionBundle,
    *,
    target_hour_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fuse a `LiveIngestionBundle` into a single canonical hourly row dict."""
    hour_utc = (
        floor_to_utc_hour(target_hour_utc)
        if target_hour_utc is not None
        else floor_to_utc_hour(bundle.fetched_at_utc)
    )
    return _fuse_single_hour(
        hour_utc=hour_utc,
        ow=bundle.openweather,
        aqicn=bundle.aqicn,
        om=bundle.open_meteo,
    )


def deduplicate_and_align_hourly_grid(
    raw_df: pd.DataFrame,
    *,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> pd.DataFrame:
    """Deduplicate `timestamp_utc` idempotently and reindex onto a strict 1-hour UTC grid."""
    if raw_df.empty and (start_utc is None or end_utc is None):
        return pd.DataFrame(columns=list(RAW_OBSERVATION_COLUMNS))

    df = raw_df.copy()
    if not df.empty:
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True).dt.floor("1h")
        if "observed_at_utc" in df.columns:
            df["observed_at_utc"] = pd.to_datetime(df["observed_at_utc"], utc=True)
        else:
            df["observed_at_utc"] = df["timestamp_utc"]

        # Sort by timestamp_utc then observed_at_utc so keep='last' preserves the newest reading.
        df = (
            df.sort_values(["timestamp_utc", "observed_at_utc"], kind="mergesort")
            .drop_duplicates(subset=["timestamp_utc"], keep="last")
            .reset_index(drop=True)
        )

    grid_start = (
        floor_to_utc_hour(start_utc)
        if start_utc is not None
        else ensure_utc(df["timestamp_utc"].min().to_pydatetime())
    )
    grid_end = (
        floor_to_utc_hour(end_utc)
        if end_utc is not None
        else ensure_utc(df["timestamp_utc"].max().to_pydatetime())
    )
    if grid_end < grid_start:
        raise ValueError("end_utc must be >= start_utc")

    full_index = pd.date_range(start=grid_start, end=grid_end, freq="1h", tz="UTC")

    if df.empty:
        aligned = pd.DataFrame({"timestamp_utc": full_index})
    else:
        aligned = (
            df.set_index("timestamp_utc")
            .reindex(full_index)
            .rename_axis("timestamp_utc")
            .reset_index()
        )

    if "observed_at_utc" not in aligned.columns:
        aligned["observed_at_utc"] = aligned["timestamp_utc"]
    else:
        aligned["observed_at_utc"] = aligned["observed_at_utc"].fillna(
            aligned["timestamp_utc"]
        )

    for col in RAW_OBSERVATION_COLUMNS:
        if col not in aligned.columns:
            if col in ("aqi_source", "weather_source"):
                aligned[col] = "missing"
            else:
                aligned[col] = np.nan

    aligned["aqi_source"] = aligned["aqi_source"].fillna("missing").astype(str)
    aligned["weather_source"] = aligned["weather_source"].fillna("missing").astype(str)

    for col in TARGET_COLUMNS:
        aligned[col] = pd.to_numeric(aligned[col], errors="coerce")

    # Apply deterministic nighttime UV=0.0 on any newly inserted missing grid hours at night.
    pkt_hours = aligned["timestamp_utc"].dt.tz_convert(KARACHI_TZ).dt.hour
    night_missing_uv = aligned["uv_index"].isna() & pkt_hours.isin(
        _LAHORE_STRICT_NIGHT_HOURS_PKT
    )
    aligned.loc[night_missing_uv, "uv_index"] = 0.0

    ordered_cols = list(RAW_OBSERVATION_COLUMNS) + [
        c for c in aligned.columns if c not in RAW_OBSERVATION_COLUMNS
    ]
    return aligned[ordered_cols].reset_index(drop=True)


def fuse_historical_records(
    ow_air_records: list[OpenWeatherRecord],
    om_weather_records: list[OpenMeteoRecord],
    *,
    aqicn_records: list[AQICNRecord] | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> pd.DataFrame:
    """Fuse historical air-pollution and weather/UV lists onto a continuous 1-hour UTC grid."""
    ow_by_hour: dict[datetime, OpenWeatherRecord] = {}
    for rec in ow_air_records:
        h = floor_to_utc_hour(rec.timestamp_utc)
        prev = ow_by_hour.get(h)
        if prev is None or rec.observed_at_utc >= prev.observed_at_utc:
            ow_by_hour[h] = rec

    om_by_hour: dict[datetime, OpenMeteoRecord] = {}
    for rec in om_weather_records:
        h = floor_to_utc_hour(rec.timestamp_utc)
        prev = om_by_hour.get(h)
        if prev is None or rec.observed_at_utc >= prev.observed_at_utc:
            om_by_hour[h] = rec

    aq_by_hour: dict[datetime, AQICNRecord] = {}
    for rec in aqicn_records or ():
        h = floor_to_utc_hour(rec.timestamp_utc)
        prev = aq_by_hour.get(h)
        if prev is None or rec.observed_at_utc >= prev.observed_at_utc:
            aq_by_hour[h] = rec

    all_hours = sorted(set(ow_by_hour) | set(om_by_hour) | set(aq_by_hour))
    if not all_hours and (start_utc is None or end_utc is None):
        return pd.DataFrame(columns=list(RAW_OBSERVATION_COLUMNS))

    rows = [
        _fuse_single_hour(
            hour_utc=h,
            ow=ow_by_hour.get(h),
            aqicn=aq_by_hour.get(h),
            om=om_by_hour.get(h),
        )
        for h in all_hours
    ]
    raw_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(RAW_OBSERVATION_COLUMNS))
    return deduplicate_and_align_hourly_grid(
        raw_df, start_utc=start_utc, end_utc=end_utc
    )
