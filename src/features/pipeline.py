"""End-to-end deterministic feature pipeline shared by hourly runs and backfill (R3, R4)."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.config import FORECAST_HORIZON_HOURS
from src.features.engineering import engineer_features
from src.features.fusion import (
    RAW_OBSERVATION_COLUMNS,
    deduplicate_and_align_hourly_grid,
    fuse_live_bundle,
)
from src.features.imputation import impute_causal
from src.features.targets import add_24h_targets
from src.ingestion.schemas import LiveIngestionBundle


def run_feature_pipeline(
    raw_df: pd.DataFrame,
    *,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run alignment, causal imputation, feature engineering, and +24h target attachment.

    Returns `(aligned_raw_df, engineered_features_with_targets_df)`:
    - `aligned_raw_df`: deduplicated 1-hour UTC raw observations (prior to imputation) for
      persisting raw observations in Hopsworks (`R3`).
    - `engineered_features_with_targets_df`: causally imputed + engineered features +
      `+24h` shifted targets (`NaN` on the newest 24h window per `R4`).
    """
    aligned_raw = deduplicate_and_align_hourly_grid(
        raw_df, start_utc=start_utc, end_utc=end_utc
    )
    if aligned_raw.empty:
        empty_feat = add_24h_targets(aligned_raw, horizon_hours=horizon_hours)
        return aligned_raw, empty_feat

    imputed = impute_causal(aligned_raw)
    engineered = engineer_features(imputed)
    with_targets = add_24h_targets(engineered, horizon_hours=horizon_hours)
    return aligned_raw, with_targets


def append_live_bundle_and_build_features(
    history_raw_df: pd.DataFrame | None,
    bundle: LiveIngestionBundle,
    *,
    target_hour_utc: datetime | None = None,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fuse a live hourly bundle, merge idempotently with recent raw history, and engineer features."""
    new_row = fuse_live_bundle(bundle, target_hour_utc=target_hour_utc)
    new_df = pd.DataFrame([new_row])

    if history_raw_df is None or history_raw_df.empty:
        combined_raw = new_df
    else:
        existing_cols = [c for c in RAW_OBSERVATION_COLUMNS if c in history_raw_df.columns]
        combined_raw = pd.concat(
            [history_raw_df[existing_cols], new_df], ignore_index=True
        )

    return run_feature_pipeline(combined_raw, horizon_hours=horizon_hours)
