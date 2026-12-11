"""Zero-leakage 3-tier causal missing-value imputation for Lahore hourly series (R3, Rule 5).

Documented Imputation Strategy (Strictly Causal - NO Future Data Allowed):
- Tier 1 (Short gaps):
  * Forward-fill (`ffill`) up to `SHORT_GAP_LIMIT_HOURS = 6` hours (`limit=2` for
    `precip_mm` so brief rain bursts are not smeared across half a day).
  * For circular `wind_dir_deg`, Tier 1 & Tier 2 operate on `(sin(theta), cos(theta))`
    components so North-crossing directions (e.g. 355 deg / 5 deg) never average to 180 deg.
- Tier 2 (Extended API/sensor outages > 6h):
  * Strictly past-only (`tau < t`) expanding median grouped by `Asia/Karachi` local
    hour-of-day (`hour_pkt`), falling back to overall past-only expanding median.
- Tier 3 (Cold start / first run with no prior history):
  * Documented Lahore climatological neutral defaults (`LAHORE_COLD_START_DEFAULTS`),
    with nighttime `uv_index = 0.0`.
- Provenance & Safety:
  * Adds binary `is_imputed_<metric>` indicator columns (`0` or `1`) for all 8 targets.
  * Clamps all imputed outputs through `clip_metric_value` to enforce physical bounds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import KARACHI_TZ, TARGET_COLUMNS, clip_metric_value

SHORT_GAP_LIMIT_HOURS: int = 6
PRECIP_SHORT_GAP_LIMIT_HOURS: int = 2

LAHORE_COLD_START_DEFAULTS: dict[str, float] = {
    "aqi": 120.0,
    "temperature_c": 24.0,
    "precip_mm": 0.0,
    "rain_prob": 0.0,
    "humidity_pct": 55.0,
    "uv_index": 2.0,
    "wind_speed_ms": 2.0,
    "wind_dir_deg": 0.0,
}

_AUX_POLLUTANT_COLUMNS: tuple[str, ...] = ("pm2_5", "pm10", "o3", "no2", "so2", "co")


def _past_only_hourly_median(series: pd.Series, hour_pkt: pd.Series) -> pd.Series:
    """Compute strictly past-only (`tau < t`) same-hour-of-day expanding median."""
    by_hour_past_median = series.groupby(hour_pkt).transform(
        lambda s: s.expanding(min_periods=1).median().shift(1)
    )
    overall_past_median = series.expanding(min_periods=1).median().shift(1)
    return by_hour_past_median.fillna(overall_past_median)


def _impute_scalar_series(
    series: pd.Series,
    hour_pkt: pd.Series,
    *,
    ffill_limit: int,
    cold_default: float,
) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    # Tier 1: causal forward-fill up to ffill_limit hours.
    filled = s.ffill(limit=ffill_limit)
    # Tier 2: past-only same-hour-of-day expanding median (computed on observed `s`).
    if filled.isna().any():
        past_med = _past_only_hourly_median(s, hour_pkt)
        filled = filled.fillna(past_med)
    # Tier 3: cold-start default when zero prior history exists.
    if filled.isna().any():
        filled = filled.fillna(cold_default)
    return filled


def _impute_circular_wind_dir(
    wind_dir_series: pd.Series,
    hour_pkt: pd.Series,
    *,
    ffill_limit: int = SHORT_GAP_LIMIT_HOURS,
    cold_default_deg: float = LAHORE_COLD_START_DEFAULTS["wind_dir_deg"],
) -> pd.Series:
    """Causally impute circular degrees via unit-circle `(sin, cos)` components."""
    raw_deg = pd.to_numeric(wind_dir_series, errors="coerce")
    rad = np.deg2rad(raw_deg)
    raw_sin = pd.Series(np.sin(rad), index=raw_deg.index, dtype="float64")
    raw_cos = pd.Series(np.cos(rad), index=raw_deg.index, dtype="float64")

    sin_filled = raw_sin.ffill(limit=ffill_limit)
    cos_filled = raw_cos.ffill(limit=ffill_limit)

    if sin_filled.isna().any() or cos_filled.isna().any():
        sin_filled = sin_filled.fillna(_past_only_hourly_median(raw_sin, hour_pkt))
        cos_filled = cos_filled.fillna(_past_only_hourly_median(raw_cos, hour_pkt))

    default_rad = np.deg2rad(cold_default_deg)
    sin_filled = sin_filled.fillna(float(np.sin(default_rad)))
    cos_filled = cos_filled.fillna(float(np.cos(default_rad)))

    # If opposing past vectors cancel near (0, 0), fall back cleanly to cold_default_deg.
    norm = np.hypot(sin_filled.to_numpy(), cos_filled.to_numpy())
    angles = (np.rad2deg(np.arctan2(sin_filled.to_numpy(), cos_filled.to_numpy()))) % 360.0
    angles = np.where(norm < 1e-8, cold_default_deg % 360.0, angles)
    angles = np.where(angles >= 360.0, 0.0, angles)

    # Preserve exact non-missing observed values untouched (modulo 360).
    observed_mask = raw_deg.notna().to_numpy()
    exact_obs = np.where(observed_mask, raw_deg.fillna(0.0).to_numpy() % 360.0, angles)
    exact_obs = np.where(exact_obs >= 360.0, 0.0, exact_obs)
    return pd.Series(exact_obs, index=raw_deg.index, dtype="float64")


def impute_causal(aligned_df: pd.DataFrame) -> pd.DataFrame:
    """Apply strictly causal 3-tier imputation across all 8 target metrics and pollutants."""
    if aligned_df.empty:
        out = aligned_df.copy()
        for metric in TARGET_COLUMNS:
            out[f"is_imputed_{metric}"] = pd.Series(dtype="int64")
        return out

    df = aligned_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    hour_pkt = df["timestamp_utc"].dt.tz_convert(KARACHI_TZ).dt.hour
    is_night_pkt = (hour_pkt >= 20) | (hour_pkt <= 4)

    for metric in TARGET_COLUMNS:
        if metric not in df.columns:
            df[metric] = np.nan

        raw_col = pd.to_numeric(df[metric], errors="coerce")
        df[f"is_imputed_{metric}"] = raw_col.isna().astype("int64")

        if metric == "wind_dir_deg":
            imputed = _impute_circular_wind_dir(
                raw_col,
                hour_pkt,
                ffill_limit=SHORT_GAP_LIMIT_HOURS,
                cold_default_deg=LAHORE_COLD_START_DEFAULTS["wind_dir_deg"],
            )
        else:
            limit = (
                PRECIP_SHORT_GAP_LIMIT_HOURS
                if metric == "precip_mm"
                else SHORT_GAP_LIMIT_HOURS
            )
            imputed = _impute_scalar_series(
                raw_col,
                hour_pkt,
                ffill_limit=limit,
                cold_default=LAHORE_COLD_START_DEFAULTS[metric],
            )
            if metric == "uv_index":
                # Guarantee night cold-start imputed UV is 0.0 during Lahore night hours.
                imputed = imputed.mask(raw_col.isna() & is_night_pkt, 0.0)

        df[metric] = imputed.map(lambda v, m=metric: clip_metric_value(m, v)).astype(
            "float64"
        )

    # Also causally impute optional auxiliary pollutant columns if present so ML features have zero NaNs.
    for p_col in _AUX_POLLUTANT_COLUMNS:
        if p_col in df.columns:
            df[p_col] = _impute_scalar_series(
                df[p_col],
                hour_pkt,
                ffill_limit=SHORT_GAP_LIMIT_HOURS,
                cold_default=0.0,
            ).clip(lower=0.0)

    return df
