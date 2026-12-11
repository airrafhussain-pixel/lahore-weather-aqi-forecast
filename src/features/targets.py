"""+24h target construction and training-vs-live-inference split (R4, Rule 5)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from src.config import FORECAST_HORIZON_HOURS

RAIN_OCCURRENCE_THRESHOLD_MM: float = 0.1

SUPERVISED_TARGET_COLUMNS: tuple[str, ...] = (
    "target_aqi",
    "target_temperature_c",
    "target_precip_mm",
    "target_rain_prob",
    "target_humidity_pct",
    "target_uv_index",
    "target_wind_speed_ms",
    "target_wind_dir_deg",
    "target_wind_dir_sin",
    "target_wind_dir_cos",
)


def add_24h_targets(
    features_df: pd.DataFrame,
    *,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
) -> pd.DataFrame:
    """Attach exact timestamp-matched `+24h` targets (`y_t = obs_{t + 24h}`).

    Uses an explicit `timestamp_utc + timedelta(hours=horizon_hours)` lookup rather than
    blind positional `.shift(-24)` so non-contiguous inputs can never pair `t` with the
    wrong future timestamp. The newest `horizon_hours` rows naturally receive `NaN` targets.
    """
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be >= 1")

    df = features_df.copy()
    if df.empty:
        for col in SUPERVISED_TARGET_COLUMNS:
            df[col] = pd.Series(dtype="float64")
        df["target_timestamp_utc"] = pd.Series(dtype="datetime64[ns, UTC]")
        return df

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    df["target_timestamp_utc"] = df["timestamp_utc"] + timedelta(hours=horizon_hours)

    future_lookup = df[
        [
            "timestamp_utc",
            "aqi",
            "temperature_c",
            "precip_mm",
            "humidity_pct",
            "uv_index",
            "wind_speed_ms",
            "wind_dir_deg",
        ]
    ].copy()
    future_lookup = future_lookup.rename(
        columns={
            "timestamp_utc": "target_timestamp_utc",
            "aqi": "target_aqi",
            "temperature_c": "target_temperature_c",
            "precip_mm": "target_precip_mm",
            "humidity_pct": "target_humidity_pct",
            "uv_index": "target_uv_index",
            "wind_speed_ms": "target_wind_speed_ms",
            "wind_dir_deg": "target_wind_dir_deg",
        }
    )

    merged = df.merge(future_lookup, on="target_timestamp_utc", how="left")

    # Rain probability ground truth at t+24h: binary rain occurrence (>= 0.1 mm), NaN if future unseen.
    has_future_precip = merged["target_precip_mm"].notna()
    merged["target_rain_prob"] = np.where(
        has_future_precip,
        (merged["target_precip_mm"] >= RAIN_OCCURRENCE_THRESHOLD_MM).astype("float64"),
        np.nan,
    )

    # Circular wind direction targets at t+24h: sin and cos components (NaN if future unseen).
    future_rad = np.deg2rad(merged["target_wind_dir_deg"].to_numpy(dtype="float64"))
    merged["target_wind_dir_sin"] = np.sin(future_rad)
    merged["target_wind_dir_cos"] = np.cos(future_rad)

    return merged


def split_training_and_live_inference(
    df_with_targets: pd.DataFrame,
    *,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate rows with observed `+24h` targets from the newest 24h forecast-only window (R4).

    Returns `(train_ready_df, forecast_only_df)`:
    - `train_ready_df`: timestamps `<= max_ts - 24h` with complete non-null targets.
    - `forecast_only_df`: newest `horizon_hours` window (`> max_ts - 24h`), which have no
      `+24h` target yet and must be used for forecasting only.
    """
    if df_with_targets.empty:
        return df_with_targets.copy(), df_with_targets.copy()

    df = df_with_targets.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    max_ts = df["timestamp_utc"].max()
    cutoff_ts = max_ts - timedelta(hours=horizon_hours)

    forecast_only_mask = df["timestamp_utc"] > cutoff_ts
    complete_targets_mask = df[list(SUPERVISED_TARGET_COLUMNS)].notna().all(axis=1)

    train_ready_df = df.loc[~forecast_only_mask & complete_targets_mask].reset_index(
        drop=True
    )
    forecast_only_df = df.loc[forecast_only_mask].reset_index(drop=True)
    return train_ready_df, forecast_only_df
