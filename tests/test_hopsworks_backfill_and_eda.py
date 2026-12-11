"""Mocked unit tests for Hopsworks Feature Store client, hourly/backfill pipelines, and EDA (R3, R4, R10)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from pydantic import SecretStr

from src.analytics.eda import (
    COMPASS_SECTORS,
    build_correlation_heatmap_figure,
    build_diurnal_profile_figure,
    build_metric_timeseries_figure,
    build_missingness_figure,
    build_wind_rose_figure,
    compute_eda_report,
)
from src.config import METRIC_GROUPS, TARGET_COLUMNS, Settings
from src.feature_store.hopsworks_client import (
    HOURLY_FEATURES_FG_NAME,
    RAW_OBSERVATIONS_FG_NAME,
    FeatureStoreError,
    HopsworksFeatureStoreClient,
)
from src.ingestion.schemas import OpenMeteoRecord, OpenWeatherRecord
from src.pipelines.historical_backfill import run_historical_backfill
from src.pipelines.hourly_feature_pipeline import run_hourly_feature_pipeline


# =============================================================================
# IN-MEMORY FAKE HOPSWORKS FEATURE STORE FOR DETERMINISTIC OFFLINE TESTS
# =============================================================================
class _InMemoryFeatureGroup:
    """Simulates Hopsworks FeatureGroup primary-key (`timestamp_str`) upsert semantics."""

    def __init__(self, name: str, version: int, primary_key: list[str]) -> None:
        self.name = name
        self.version = version
        self.primary_key = primary_key
        self._table: pd.DataFrame | None = None
        self.insert_calls: int = 0

    def insert(
        self,
        features: pd.DataFrame,
        overwrite: bool = False,
        operation: str = "upsert",
        wait: bool = True,
        write_options: dict[str, Any] | None = None,
    ) -> tuple[None, None]:
        self.insert_calls += 1
        incoming = features.copy()
        if overwrite or self._table is None or self._table.empty:
            self._table = incoming.reset_index(drop=True)
        elif operation == "upsert" and self.primary_key:
            combined = pd.concat([self._table, incoming], ignore_index=True)
            self._table = combined.drop_duplicates(
                subset=self.primary_key, keep="last"
            ).reset_index(drop=True)
        else:
            self._table = pd.concat([self._table, incoming], ignore_index=True)
        return None, None

    def read(self) -> pd.DataFrame:
        if self._table is None:
            raise RuntimeError("Feature group path does not exist yet (empty).")
        return self._table.copy()


class _InMemoryFeatureStore:
    def __init__(self) -> None:
        self.groups: dict[tuple[str, int], _InMemoryFeatureGroup] = {}

    def get_or_create_feature_group(
        self,
        name: str,
        version: int,
        description: str = "",
        primary_key: list[str] | None = None,
        event_time: str | None = None,
        online_enabled: bool = False,
    ) -> _InMemoryFeatureGroup:
        key = (name, version)
        if key not in self.groups:
            self.groups[key] = _InMemoryFeatureGroup(
                name=name, version=version, primary_key=primary_key or []
            )
        return self.groups[key]

    def get_feature_group(
        self, name: str, version: int
    ) -> _InMemoryFeatureGroup | None:
        return self.groups.get((name, version))


class _InMemoryHopsworksProject:
    def __init__(self) -> None:
        self.fs = _InMemoryFeatureStore()

    def get_feature_store(self) -> _InMemoryFeatureStore:
        return self.fs


class _FakeHTTPResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> Any:
        return self._payload


class _FakeHTTPSession:
    def __init__(self, router: Any) -> None:
        self._router = router

    def get(
        self, url: str, params: dict[str, Any] | None = None, timeout: float = 15.0
    ) -> _FakeHTTPResponse:
        return self._router(url, params)

    def close(self) -> None:
        pass


# =============================================================================
# 1. IDEMPOTENT FEATURE GROUP UPSERTS & MATURED +24H TARGET REFRESH (Rule 5)
# =============================================================================
def test_hopsworks_client_idempotent_upserts_and_no_duplicate_rows() -> None:
    project = _InMemoryHopsworksProject()
    client = HopsworksFeatureStoreClient(Settings(), project=project)

    # Cold-start read on empty store returns empty DataFrame without crashing.
    assert client.read_raw_observations().empty
    assert client.read_hourly_features().empty

    t0 = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    batch = pd.DataFrame(
        [
            {
                "timestamp_utc": t0 + timedelta(hours=i),
                "aqi": 150.0 + i,
                "temperature_c": 18.0,
                "aqi_source": "aqicn",
                "weather_source": "openweather",
                "is_imputed_aqi": 0,
            }
            for i in range(4)
        ]
    )

    assert client.upsert_raw_observations(batch) == 4
    # Re-upserting identical hours with updated AQI on hour 0 must NOT duplicate rows!
    updated = batch.copy()
    updated.loc[0, "aqi"] = 199.0
    assert client.upsert_raw_observations(updated) == 4

    stored = client.read_raw_observations()
    assert len(stored) == 4
    assert stored.loc[0, "aqi"] == 199.0
    assert stored.loc[0, "timestamp_str"] == "2026-12-10T00:00:00Z"


# =============================================================================
# 2. HOPSWORKS FAILURE SECRET REDACTION (Rule 3)
# =============================================================================
def test_hopsworks_failure_strips_api_key_from_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hw_secret = "HwSecretApiKey_LiveToken_987654"
    settings = Settings(
        hopsworks_api_key=SecretStr(hw_secret),
        hopsworks_project_name="lahore_forecast",
    )

    def _failing_login(**kwargs: Any) -> Any:
        raise RuntimeError(f"Unauthorized api_key_value={hw_secret} rejected by cluster")

    monkeypatch.setattr("hopsworks.login", _failing_login)

    client = HopsworksFeatureStoreClient(settings)
    with pytest.raises(FeatureStoreError) as exc_info:
        client.connect()

    assert hw_secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


# =============================================================================
# 3. HOURLY PIPELINE: COLD START, OVERLAPPING RERUN, AND TOTAL OUTAGE SURVIVAL
# =============================================================================
def test_hourly_pipeline_cold_start_idempotent_rerun_and_total_outage() -> None:
    project = _InMemoryHopsworksProject()
    settings = Settings(
        openweather_api_key=SecretStr("ow_fake_key_123456"),
        aqicn_api_key=SecretStr("aqi_fake_key_123456"),
    )
    store = HopsworksFeatureStoreClient(settings, project=project)
    t0 = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)

    def live_router(url: str, params: dict[str, Any] | None) -> _FakeHTTPResponse:
        if "waqi.info" in url:
            return _FakeHTTPResponse(
                200,
                {
                    "status": "ok",
                    "data": {
                        "aqi": 210,
                        "dominentpol": "pm25",
                        "time": {"iso": "2026-12-11T15:00:00+05:00"},
                        "iaqi": {"pm25": {"v": 210}},
                    },
                },
            )
        if "openweathermap.org" in url and url.endswith("/weather"):
            return _FakeHTTPResponse(
                200,
                {
                    "dt": int(t0.timestamp()),
                    "main": {"temp": 21.0, "humidity": 55},
                    "wind": {"speed": 2.4, "deg": 310},
                },
            )
        if "openweathermap.org" in url and url.endswith("/forecast"):
            return _FakeHTTPResponse(200, {"list": [{"pop": 0.10}]})
        if "openweathermap.org" in url and url.endswith("/air_pollution"):
            return _FakeHTTPResponse(200, {"list": [{"components": {"pm2_5": 120.0}}]})
        return _FakeHTTPResponse(
            200,
            {
                "hourly": {
                    "time": ["2026-12-11T10:00"],
                    "uv_index": [4.5],
                    "precipitation_probability": [10],
                    "precipitation": [0.0],
                    "temperature_2m": [21.2],
                    "relative_humidity_2m": [54],
                    "wind_speed_10m": [2.5],
                    "wind_direction_10m": [312],
                }
            },
        )

    session = _FakeHTTPSession(live_router)
    run1 = run_hourly_feature_pipeline(
        settings,
        store_client=store,
        session=session,  # type: ignore[arg-type]
        reference_utc=t0,
        sleep_fn=lambda _: None,
    )
    assert run1.any_source_succeeded is True
    assert run1.raw_rows_upserted == 1
    assert run1.feature_rows_upserted == 1

    # Overlapping rerun on the exact same hour t0 must NOT duplicate rows!
    run2 = run_hourly_feature_pipeline(
        settings,
        store_client=store,
        session=session,  # type: ignore[arg-type]
        reference_utc=t0 + timedelta(minutes=25),
        sleep_fn=lambda _: None,
    )
    assert len(store.read_raw_observations()) == 1
    assert len(store.read_hourly_features()) == 1
    assert run2.source_errors == {}

    # Next hour t0 + 1h with total external API outage still advances causally!
    outage_session = _FakeHTTPSession(lambda u, p: _FakeHTTPResponse(503, {"err": "down"}))
    run3 = run_hourly_feature_pipeline(
        settings,
        store_client=store,
        session=outage_session,  # type: ignore[arg-type]
        reference_utc=t0 + timedelta(hours=1),
        sleep_fn=lambda _: None,
    )
    assert run3.any_source_succeeded is False
    assert set(run3.source_errors.keys()) == {"openweather", "aqicn", "open_meteo"}
    feat_after = store.read_hourly_features()
    assert len(feat_after) == 2
    # Causal Tier-1 forward-fill carried AQI=210.0 from t0 to t0+1h with is_imputed_aqi=1!
    assert feat_after.loc[1, "aqi"] == 210.0
    assert feat_after.loc[1, "is_imputed_aqi"] == 1


# =============================================================================
# 4. HISTORICAL BACKFILL END-TO-END & NEWEST-24H FORECAST SPLIT (R4)
# =============================================================================
def test_historical_backfill_populates_feature_store_and_reserves_newest_24h() -> None:
    project = _InMemoryHopsworksProject()
    store = HopsworksFeatureStoreClient(Settings(), project=project)
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    hours = 72
    end = start + timedelta(hours=hours - 1)

    class _StubOW:
        def fetch_historical_air_pollution(
            self, s: datetime, e: datetime, session: Any = None
        ) -> list[OpenWeatherRecord]:
            return [
                OpenWeatherRecord(
                    timestamp_utc=start + timedelta(hours=i),
                    observed_at_utc=start + timedelta(hours=i),
                    epa_aqi=130.0 + 40.0 * math.sin(i / 12.0),
                    pm2_5=55.0,
                )
                for i in range(hours)
                if i != 15  # Simulate 1-hour historical sensor gap at i=15
            ]

    class _StubOM:
        def fetch_historical_weather_and_uv(
            self, s: datetime, e: datetime, session: Any = None
        ) -> list[OpenMeteoRecord]:
            return [
                OpenMeteoRecord(
                    timestamp_utc=start + timedelta(hours=i),
                    observed_at_utc=start + timedelta(hours=i),
                    temperature_c=18.0 + 5.0 * math.sin(i / 24.0 * 2 * math.pi),
                    humidity_pct=65.0 + 10.0 * math.cos(i / 24.0 * 2 * math.pi),
                    precip_mm=1.2 if i in (28, 52) else 0.0,
                    uv_index=max(0.0, 5.5 * math.sin((i - 4) / 24.0 * 2 * math.pi)),
                    wind_speed_ms=2.2 + (i % 5) * 0.4,
                    wind_dir_deg=(350.0 + i * 7.0) % 360.0,
                )
                for i in range(hours)
            ]

    summary = run_historical_backfill(
        start,
        end,
        store_client=store,
        ow_client=_StubOW(),  # type: ignore[arg-type]
        om_client=_StubOM(),  # type: ignore[arg-type]
    )

    assert summary.total_hours == 72
    assert summary.train_ready_rows == 48
    assert summary.forecast_only_rows == 24
    assert (RAW_OBSERVATIONS_FG_NAME, 1) in project.fs.groups
    assert (HOURLY_FEATURES_FG_NAME, 1) in project.fs.groups

    train_df, forecast_df = store.read_training_and_inference_splits()
    assert len(train_df) == 48
    assert len(forecast_df) == 24
    assert forecast_df["target_aqi"].isna().all()
    assert train_df["target_aqi"].notna().all()


# =============================================================================
# 5 & 6. THOROUGH PRE-MODELING EDA & EMPTY-SAFE PLOTLY CHARTS (R9, R10, Rule 5)
# =============================================================================
def test_eda_report_covers_all_six_metric_groups_and_plotly_empty_states() -> None:
    project = _InMemoryHopsworksProject()
    store = HopsworksFeatureStoreClient(Settings(), project=project)
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=59)

    class _StubOW:
        def fetch_historical_air_pollution(
            self, s: datetime, e: datetime, session: Any = None
        ) -> list[OpenWeatherRecord]:
            return [
                OpenWeatherRecord(
                    timestamp_utc=start + timedelta(hours=i),
                    observed_at_utc=start + timedelta(hours=i),
                    epa_aqi=160.0 + 25.0 * math.cos(i / 24.0 * 2 * math.pi),
                    pm2_5=75.0,
                )
                for i in range(60)
                if i not in (7, 8)
            ]

    class _StubOM:
        def fetch_historical_weather_and_uv(
            self, s: datetime, e: datetime, session: Any = None
        ) -> list[OpenMeteoRecord]:
            return [
                OpenMeteoRecord(
                    timestamp_utc=start + timedelta(hours=i),
                    observed_at_utc=start + timedelta(hours=i),
                    temperature_c=19.0 + 6.0 * math.sin(i / 24.0 * 2 * math.pi),
                    humidity_pct=62.0,
                    precip_mm=0.8 if i == 25 else 0.0,
                    uv_index=max(0.0, 6.0 * math.sin((i - 4) / 24.0 * 2 * math.pi)),
                    wind_speed_ms=3.2 if i % 2 == 0 else 1.8,
                    wind_dir_deg=(355.0 + (i % 4) * 5.0) % 360.0,
                )
                for i in range(60)
            ]

    run_historical_backfill(
        start,
        end,
        store_client=store,
        ow_client=_StubOW(),  # type: ignore[arg-type]
        om_client=_StubOM(),  # type: ignore[arg-type]
    )
    raw_df = store.read_raw_observations()
    feat_df = store.read_hourly_features()

    report = compute_eda_report(raw_df, feat_df)
    assert report["has_data"] is True
    assert report["quality_audit"]["total_hours"] == 60

    # All 8 target series and all 6 metric groups represented with full stats.
    assert set(report["metric_summaries"].keys()) == set(TARGET_COLUMNS)
    covered_groups = {v["group"] for v in report["metric_summaries"].values()}
    assert covered_groups == set(METRIC_GROUPS)

    # Verify missingness & imputation audit detected the 2-hour simulated AQI gap.
    assert report["metric_summaries"]["aqi"]["raw_missing_count"] == 2
    assert report["metric_summaries"]["aqi"]["imputed_count"] == 2

    # Verify 24h lag autocorrelation, precipitation base rate, and circular wind rose near North.
    assert report["autocorrelations"]["temperature_c"]["lag_24h"] is not None
    assert report["autocorrelations"]["temperature_c"]["lag_24h"] > 0.9
    assert report["precipitation_analysis"]["rainy_hours_count"] == 1
    assert set(report["wind_circular_analysis"]["sector_counts"].keys()) == set(
        COMPASS_SECTORS
    )
    # Winds at 355, 0, 5, 10 deg cluster near North (~2.5 deg), NOT 180 deg!
    mean_dir = report["wind_circular_analysis"]["circular_mean_deg"]
    assert mean_dir is not None and (mean_dir < 15.0 or mean_dir > 345.0)

    # All 5 Plotly builders return valid go.Figure on populated data AND on empty/None data (Rule 5).
    for builder_call in (
        build_metric_timeseries_figure(feat_df, "aqi"),
        build_diurnal_profile_figure(feat_df, "uv_index"),
        build_correlation_heatmap_figure(feat_df),
        build_wind_rose_figure(feat_df),
        build_missingness_figure(raw_df, feat_df),
        build_metric_timeseries_figure(pd.DataFrame(), "aqi"),
        build_diurnal_profile_figure(None, "temperature_c"),
        build_correlation_heatmap_figure(pd.DataFrame()),
        build_wind_rose_figure(None),
        build_missingness_figure(None, None),
    ):
        assert isinstance(builder_call, go.Figure)

    empty_report = compute_eda_report(None, pd.DataFrame())
    assert empty_report["has_data"] is False
