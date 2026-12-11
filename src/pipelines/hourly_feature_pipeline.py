"""Hourly live ingestion, causal feature engineering, and Hopsworks upsert runner (R3, Rule 5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable
import time

import requests

from src.config import UTC_TZ, Settings, ensure_utc, floor_to_utc_hour
from src.feature_store.hopsworks_client import HopsworksFeatureStoreClient
from src.features.pipeline import append_live_bundle_and_build_features
from src.ingestion.clients import fetch_all_live_sources

# 72h lookback ensures 24h rolling windows, 24h lags, and +24h target maturation on the
# row from 24 hours ago are recomputed accurately and upserted idempotently every hour.
DEFAULT_LOOKBACK_HOURS: int = 72
DEFAULT_UPSERT_TAIL_HOURS: int = 48


@dataclass(frozen=True)
class HourlyPipelineSummary:
    """Structured result of an hourly ingestion + feature store upsert run."""

    target_hour_utc: datetime
    any_source_succeeded: bool
    source_errors: dict[str, str] = field(default_factory=dict)
    raw_rows_upserted: int = 0
    feature_rows_upserted: int = 0


def run_hourly_feature_pipeline(
    settings: Settings | None = None,
    *,
    store_client: HopsworksFeatureStoreClient | None = None,
    session: requests.Session | None = None,
    reference_utc: datetime | None = None,
    lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
    upsert_tail_hours: int = DEFAULT_UPSERT_TAIL_HOURS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> HourlyPipelineSummary:
    """Execute one hourly ingestion, causal feature update, and idempotent Hopsworks upsert."""
    cfg = settings if settings is not None else Settings.from_env()
    ref_utc = (
        ensure_utc(reference_utc)
        if reference_utc is not None
        else datetime.now(tz=UTC_TZ)
    )
    target_hour = floor_to_utc_hour(ref_utc)
    fs_client = (
        store_client
        if store_client is not None
        else HopsworksFeatureStoreClient(cfg)
    )

    bundle = fetch_all_live_sources(
        cfg,
        session=session,
        reference_utc=ref_utc,
        sleep_fn=sleep_fn,
    )

    history_raw = fs_client.read_raw_observations(
        lookback_hours=lookback_hours,
        reference_utc=target_hour,
    )

    aligned_raw, engineered_with_targets = append_live_bundle_and_build_features(
        history_raw,
        bundle,
        target_hour_utc=target_hour,
    )

    # Upsert the recent tail (covers current hour + row at t-24h whose +24h target just matured!).
    upsert_cutoff = target_hour - timedelta(hours=upsert_tail_hours)
    raw_to_upsert = aligned_raw.loc[
        aligned_raw["timestamp_utc"] >= upsert_cutoff
    ].reset_index(drop=True)
    feat_to_upsert = engineered_with_targets.loc[
        engineered_with_targets["timestamp_utc"] >= upsert_cutoff
    ].reset_index(drop=True)

    raw_count = fs_client.upsert_raw_observations(raw_to_upsert)
    feat_count = fs_client.upsert_hourly_features(feat_to_upsert)

    return HourlyPipelineSummary(
        target_hour_utc=target_hour,
        any_source_succeeded=bundle.any_succeeded,
        source_errors=dict(bundle.errors),
        raw_rows_upserted=raw_count,
        feature_rows_upserted=feat_count,
    )


def main() -> None:
    summary = run_hourly_feature_pipeline()
    print(
        f"[hourly_feature_pipeline] hour={summary.target_hour_utc.isoformat()} "
        f"any_source_ok={summary.any_source_succeeded} "
        f"raw_upserted={summary.raw_rows_upserted} "
        f"features_upserted={summary.feature_rows_upserted} "
        f"errors={list(summary.source_errors.keys())}"
    )


if __name__ == "__main__":
    main()
