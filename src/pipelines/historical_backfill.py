"""Historical backfill orchestrator reusing the shared feature pipeline (R4, Rule 5)."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

import requests

from src.config import FORECAST_HORIZON_HOURS, UTC_TZ, Settings, floor_to_utc_hour
from src.feature_store.hopsworks_client import HopsworksFeatureStoreClient
from src.features.fusion import fuse_historical_records
from src.features.pipeline import run_feature_pipeline
from src.features.targets import split_training_and_live_inference
from src.ingestion.clients import OpenMeteoClient, OpenWeatherClient

DEFAULT_BACKFILL_DAYS: int = 90


@dataclass(frozen=True)
class BackfillSummary:
    """Structured result of a historical backfill run."""

    start_utc: datetime
    end_utc: datetime
    total_hours: int
    train_ready_rows: int
    forecast_only_rows: int
    raw_rows_upserted: int
    feature_rows_upserted: int


def run_historical_backfill(
    start_utc: datetime,
    end_utc: datetime,
    *,
    settings: Settings | None = None,
    store_client: HopsworksFeatureStoreClient | None = None,
    ow_client: OpenWeatherClient | None = None,
    om_client: OpenMeteoClient | None = None,
    session: requests.Session | None = None,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> BackfillSummary:
    """Backfill historical Lahore raw observations, engineered features, and +24h targets (R4)."""
    cfg = settings if settings is not None else Settings.from_env()
    start = floor_to_utc_hour(start_utc)
    end = floor_to_utc_hour(end_utc)
    if end < start:
        raise ValueError("end_utc must be >= start_utc")

    fs_client = (
        store_client
        if store_client is not None
        else HopsworksFeatureStoreClient(cfg)
    )
    ow = (
        ow_client
        if ow_client is not None
        else OpenWeatherClient(
            cfg.openweather_api_key.get_secret_value(),
            lat=cfg.target_lat,
            lon=cfg.target_lon,
            sleep_fn=sleep_fn,
        )
    )
    om = (
        om_client
        if om_client is not None
        else OpenMeteoClient(
            lat=cfg.target_lat,
            lon=cfg.target_lon,
            sleep_fn=sleep_fn,
        )
    )

    ow_air = ow.fetch_historical_air_pollution(start, end, session=session)
    om_weather = om.fetch_historical_weather_and_uv(start, end, session=session)

    fused_raw = fuse_historical_records(
        ow_air,
        om_weather,
        start_utc=start,
        end_utc=end,
    )
    aligned_raw, engineered_with_targets = run_feature_pipeline(
        fused_raw,
        start_utc=start,
        end_utc=end,
        horizon_hours=horizon_hours,
    )
    train_df, forecast_only_df = split_training_and_live_inference(
        engineered_with_targets,
        horizon_hours=horizon_hours,
    )

    raw_count = fs_client.upsert_raw_observations(aligned_raw)
    feat_count = fs_client.upsert_hourly_features(engineered_with_targets)

    return BackfillSummary(
        start_utc=start,
        end_utc=end,
        total_hours=int(len(engineered_with_targets)),
        train_ready_rows=int(len(train_df)),
        forecast_only_rows=int(len(forecast_only_df)),
        raw_rows_upserted=raw_count,
        feature_rows_upserted=feat_count,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill historical Lahore weather & AQI features into Hopsworks."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_BACKFILL_DAYS,
        help="Number of past days ending at the latest completed UTC hour to backfill.",
    )
    args = parser.parse_args()

    # Archive APIs lag slightly behind current wall clock; default end_utc to 1 day ago
    # or exact floored UTC hour when combined with live tail.
    end_utc = floor_to_utc_hour(datetime.now(tz=UTC_TZ) - timedelta(days=2))
    start_utc = end_utc - timedelta(days=max(args.days, 3))
    summary = run_historical_backfill(start_utc=start_utc, end_utc=end_utc)
    print(
        f"[historical_backfill] range={summary.start_utc.isoformat()}..{summary.end_utc.isoformat()} "
        f"total_hours={summary.total_hours} train_ready={summary.train_ready_rows} "
        f"forecast_only={summary.forecast_only_rows}"
    )


if __name__ == "__main__":
    main()
