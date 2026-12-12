"""Strictly chronological train/validation splitting and leak-free feature selection (R5, Rule 5)."""

from __future__ import annotations

import pandas as pd

from src.config import FORECAST_HORIZON_HOURS


class InsufficientTrainingDataError(ValueError):
    """Raised when the Feature Store does not yet hold enough rows for chronological training."""


_EXCLUDED_EXACT_COLUMNS: frozenset[str] = frozenset(
    {
        "timestamp_str",
        "timestamp_utc",
        "observed_at_utc",
        "target_timestamp_utc",
        "aqi_source",
        "weather_source",
        # Raw per-source AQI diagnostic columns may be NaN during historical backfill;
        # fused `aqi` + pollutants `pm2_5`..`co` are always causally imputed and consistent.
        "aqicn_aqi",
        "ow_epa_aqi",
    }
)


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return deterministic, leak-free numeric input feature columns from `df`.

    Strictly excludes all `target_*` columns, timestamps, primary keys, and source strings.
    """
    selected: list[str] = []
    for col in df.columns:
        if col in _EXCLUDED_EXACT_COLUMNS or col.startswith("target_"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(
            df[col]
        ):
            selected.append(col)
    if not selected:
        raise InsufficientTrainingDataError("No numeric input feature columns found.")
    return selected


def chronological_train_val_split(
    train_ready_df: pd.DataFrame,
    *,
    val_fraction: float = 0.2,
    embargo_hours: int = FORECAST_HORIZON_HOURS,
    min_train_rows: int = 24,
    min_val_rows: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `train_ready_df` chronologically into `(train_df, val_df)` without shuffling (R5).

    Applies an `embargo_hours` gap (default 24h) between the last training row and first
    validation row so no training row's `+24h` target overlaps the validation feature period.
    """
    if not (0.05 <= val_fraction <= 0.5):
        raise ValueError("val_fraction must be between 0.05 and 0.50")
    if embargo_hours < 0:
        raise ValueError("embargo_hours must be >= 0")

    if train_ready_df is None or train_ready_df.empty:
        raise InsufficientTrainingDataError("Training dataset is empty.")

    df = train_ready_df.copy()
    if "timestamp_utc" not in df.columns:
        raise ValueError("train_ready_df must contain 'timestamp_utc'.")

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    n_total = len(df)
    min_required = min_train_rows + embargo_hours + min_val_rows
    if n_total < min_required:
        raise InsufficientTrainingDataError(
            f"Need at least {min_required} train-ready hourly rows "
            f"(min_train={min_train_rows} + embargo={embargo_hours} + min_val={min_val_rows}), "
            f"got {n_total}."
        )

    n_val = max(min_val_rows, int(round((n_total - embargo_hours) * val_fraction)))
    n_train = n_total - embargo_hours - n_val
    if n_train < min_train_rows:
        n_train = min_train_rows
        n_val = n_total - embargo_hours - n_train

    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train + embargo_hours :].reset_index(drop=True)

    return train_df, val_df
