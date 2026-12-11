"""Time-based, circular wind, lag, rate-of-change, and causal rolling features (R2, R3, Rule 5).

Strict Anti-Leakage Rules:
- All lags use positive `.shift(k)` (`t - k`), never negative shifts.
- Cold-start lag values on the earliest `k` rows fall back to the first causal value
  observed up to time `t` (`series.expanding().agg(first)` == `df[col].iloc[0]`), NEVER
  peeking ahead at `t + 1`.
- All rolling windows are backward-looking (`<= t`, standard right-closed pandas rolling
  with `min_periods=1` and population `ddof=0` so cold-start std is `0.0` rather than `NaN`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import KARACHI_TZ

SCALAR_FEATURE_METRICS: tuple[str, ...] = (
    "aqi",
    "temperature_c",
    "precip_mm",
    "rain_prob",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
)

LAG_HOURS: tuple[int, ...] = (1, 3, 6, 24)
ROLLING_MEAN_WINDOWS: tuple[int, ...] = (3, 6, 12, 24)
ROLLING_STD_WINDOWS: tuple[int, ...] = (6, 24)


def wrapped_angle_diff_deg(
    current_deg: pd.Series | np.ndarray | float,
    previous_deg: pd.Series | np.ndarray | float,
) -> pd.Series | np.ndarray | float:
    """Compute shortest signed angular difference `current - previous` in `[-180, 180)` degrees."""
    return ((current_deg - previous_deg + 180.0) % 360.0) - 180.0


def _causal_lag(series: pd.Series, hours: int) -> pd.Series:
    """Shift series back by `hours`, filling initial cold-start slots with `series.iloc[0]`."""
    shifted = series.shift(hours)
    if len(series) > 0 and shifted.isna().any():
        shifted = shifted.fillna(series.iloc[0])
    return shifted


def engineer_features(imputed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute time, cyclical, circular wind, lag, rate-of-change, and rolling features."""
    if imputed_df.empty:
        return imputed_df.copy()

    df = imputed_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    new_cols: dict[str, pd.Series | np.ndarray] = {}

    # 1. Time & cyclical features in Lahore local solar time (Asia/Karachi).
    pkt_dt = df["timestamp_utc"].dt.tz_convert(KARACHI_TZ)
    hour_pkt = pkt_dt.dt.hour.astype("int64")
    day_of_month = pkt_dt.dt.day.astype("int64")
    day_of_week = pkt_dt.dt.dayofweek.astype("int64")
    month = pkt_dt.dt.month.astype("int64")

    new_cols["hour_pkt"] = hour_pkt
    new_cols["day_of_month"] = day_of_month
    new_cols["day_of_week"] = day_of_week
    new_cols["month"] = month
    new_cols["is_weekend"] = (day_of_week >= 5).astype("int64")

    new_cols["hour_sin"] = np.sin(2.0 * np.pi * hour_pkt / 24.0)
    new_cols["hour_cos"] = np.cos(2.0 * np.pi * hour_pkt / 24.0)
    new_cols["month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0)
    new_cols["month_cos"] = np.cos(2.0 * np.pi * (month - 1) / 12.0)

    # 2. Circular wind unit-circle and meteorological vector (u, v) components (R2).
    wind_rad = np.deg2rad(df["wind_dir_deg"].to_numpy(dtype="float64"))
    wind_spd = df["wind_speed_ms"].to_numpy(dtype="float64")
    wind_sin = pd.Series(np.sin(wind_rad), index=df.index, dtype="float64")
    wind_cos = pd.Series(np.cos(wind_rad), index=df.index, dtype="float64")

    new_cols["wind_dir_sin"] = wind_sin
    new_cols["wind_dir_cos"] = wind_cos
    new_cols["wind_u"] = -wind_spd * wind_sin.to_numpy()
    new_cols["wind_v"] = -wind_spd * wind_cos.to_numpy()

    # Circular wind lags, wrapped angular rate of change, and rolling vector components.
    for h in LAG_HOURS:
        new_cols[f"wind_dir_sin_lag_{h}h"] = _causal_lag(wind_sin, h)
        new_cols[f"wind_dir_cos_lag_{h}h"] = _causal_lag(wind_cos, h)

    lag1_dir = _causal_lag(df["wind_dir_deg"], 1)
    lag3_dir = _causal_lag(df["wind_dir_deg"], 3)
    new_cols["wind_dir_roc_1h"] = wrapped_angle_diff_deg(df["wind_dir_deg"], lag1_dir)
    new_cols["wind_dir_roc_3h"] = (
        wrapped_angle_diff_deg(df["wind_dir_deg"], lag3_dir) / 3.0
    )

    for w in ROLLING_MEAN_WINDOWS:
        new_cols[f"wind_dir_sin_roll_mean_{w}h"] = wind_sin.rolling(
            window=w, min_periods=1
        ).mean()
        new_cols[f"wind_dir_cos_roll_mean_{w}h"] = wind_cos.rolling(
            window=w, min_periods=1
        ).mean()

    # 3. Scalar metrics: causal lags, rates of change, and right-closed rolling windows (R3).
    for metric in SCALAR_FEATURE_METRICS:
        s = df[metric].astype("float64")

        lags = {h: _causal_lag(s, h) for h in LAG_HOURS}
        for h, lag_s in lags.items():
            new_cols[f"{metric}_lag_{h}h"] = lag_s

        new_cols[f"{metric}_roc_1h"] = s - lags[1]
        new_cols[f"{metric}_roc_3h"] = (s - lags[3]) / 3.0
        new_cols[f"{metric}_roc_24h"] = s - lags[24]

        for w in ROLLING_MEAN_WINDOWS:
            new_cols[f"{metric}_roll_mean_{w}h"] = s.rolling(
                window=w, min_periods=1
            ).mean()

        for w in ROLLING_STD_WINDOWS:
            new_cols[f"{metric}_roll_std_{w}h"] = s.rolling(
                window=w, min_periods=1
            ).std(ddof=0)

    engineered_block = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, engineered_block], axis=1)
