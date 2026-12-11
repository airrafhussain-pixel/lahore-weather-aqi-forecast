"""Comprehensive unit tests for multi-source fusion, zero-leakage imputation, features & +24h targets."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.config import TARGET_COLUMNS, is_within_valid_bounds
from src.features.engineering import wrapped_angle_diff_deg
from src.features.fusion import (
    deduplicate_and_align_hourly_grid,
    fuse_historical_records,
    fuse_live_bundle,
)
from src.features.pipeline import (
    append_live_bundle_and_build_features,
    run_feature_pipeline,
)
from src.features.targets import (
    SUPERVISED_TARGET_COLUMNS,
    split_training_and_live_inference,
)
from src.ingestion.schemas import (
    AQICNRecord,
    LiveIngestionBundle,
    OpenMeteoRecord,
    OpenWeatherRecord,
)


def _make_synthetic_raw_history(
    start_utc: datetime, hours: int
) -> pd.DataFrame:
    """Create realistic Lahore hourly raw history for testing."""
    rows = []
    for i in range(hours):
        ts = start_utc + timedelta(hours=i)
        rows.append(
            {
                "timestamp_utc": ts,
                "observed_at_utc": ts,
                "aqi": 140.0 + 30.0 * math.sin(i / 6.0),
                "temperature_c": 20.0 + 6.0 * math.sin((i - 8) / 24.0 * 2 * math.pi),
                "precip_mm": 0.4 if (i % 19 == 0 and i > 0) else 0.0,
                "rain_prob": 0.75 if (i % 19 == 0 and i > 0) else 0.05,
                "humidity_pct": 60.0 + 15.0 * math.cos(i / 12.0),
                "uv_index": max(0.0, 6.0 * math.sin((i - 4) / 24.0 * 2 * math.pi)),
                "wind_speed_ms": 2.5 + 0.8 * math.sin(i / 5.0),
                "wind_dir_deg": (350.0 + (i * 3.0)) % 360.0,
                "aqicn_aqi": 140.0,
                "ow_epa_aqi": 135.0,
                "pm2_5": 52.0,
                "pm10": 95.0,
                "o3": 30.0,
                "no2": 25.0,
                "so2": 10.0,
                "co": 600.0,
                "aqi_source": "aqicn",
                "weather_source": "openweather",
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# 1. SOURCE FUSION PRIORITY & AQI SCALE INTEGRITY (R2, R3)
# =============================================================================
def test_source_fusion_prioritizes_fresh_aqicn_and_falls_back_when_stale() -> None:
    t0 = datetime(2026, 12, 11, 8, 0, tzinfo=timezone.utc)
    ow = OpenWeatherRecord(
        timestamp_utc=t0,
        observed_at_utc=t0,
        temperature_c=22.0,
        humidity_pct=54.0,
        precip_mm=0.0,
        rain_prob=0.10,
        wind_speed_ms=3.1,
        wind_dir_deg=315.0,
        epa_aqi=155.0,
        pm2_5=62.0,
        is_stale=False,
    )
    aqicn_fresh = AQICNRecord(
        timestamp_utc=t0,
        observed_at_utc=t0,
        aqi=182.0,
        is_stale=False,
    )
    om = OpenMeteoRecord(
        timestamp_utc=t0,
        observed_at_utc=t0,
        uv_index=5.4,
        rain_prob=0.20,
        temperature_c=21.6,
        is_stale=False,
    )

    row_fresh = fuse_live_bundle(
        LiveIngestionBundle(fetched_at_utc=t0, openweather=ow, aqicn=aqicn_fresh, open_meteo=om)
    )
    assert row_fresh["aqi"] == 182.0
    assert row_fresh["aqi_source"] == "aqicn"
    assert row_fresh["aqicn_aqi"] == 182.0
    assert row_fresh["ow_epa_aqi"] == 155.0
    assert row_fresh["uv_index"] == 5.4
    assert row_fresh["temperature_c"] == 22.0

    # When AQICN is stale and OpenWeather fails, fallback to OpenWeather EPA AQI / Open-Meteo weather.
    aqicn_stale = AQICNRecord(
        timestamp_utc=t0 - timedelta(hours=5),
        observed_at_utc=t0 - timedelta(hours=5),
        aqi=182.0,
        is_stale=True,
    )
    row_stale_aqi = fuse_live_bundle(
        LiveIngestionBundle(fetched_at_utc=t0, openweather=ow, aqicn=aqicn_stale, open_meteo=om)
    )
    assert row_stale_aqi["aqi"] == 155.0
    assert row_stale_aqi["aqi_source"] == "openweather_epa"

    row_ow_down = fuse_live_bundle(
        LiveIngestionBundle(fetched_at_utc=t0, openweather=None, aqicn=None, open_meteo=om)
    )
    assert row_ow_down["temperature_c"] == 21.6
    assert row_ow_down["weather_source"] == "open_meteo"
    assert math.isnan(row_ow_down["aqi"])


# =============================================================================
# 2. DUPLICATE & MISSING UTC HOURS ALIGNMENT & IDEMPOTENT RERUNS (Rule 5)
# =============================================================================
def test_duplicate_hours_deduplicated_and_missing_hours_expanded_idempotently() -> None:
    t0 = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    t2 = t0 + timedelta(hours=2)  # t1 (01:00 UTC) is missing!

    raw = pd.DataFrame(
        [
            {
                "timestamp_utc": t0,
                "observed_at_utc": t0 + timedelta(minutes=5),
                "aqi": 110.0,
                "temperature_c": 15.0,
            },
            # Later rerun observation for the exact same hour t0 -> must win idempotently.
            {
                "timestamp_utc": t0,
                "observed_at_utc": t0 + timedelta(minutes=45),
                "aqi": 125.0,
                "temperature_c": 15.5,
            },
            {
                "timestamp_utc": t2,
                "observed_at_utc": t2 + timedelta(minutes=10),
                "aqi": 140.0,
                "temperature_c": 16.0,
            },
        ]
    )

    aligned_once = deduplicate_and_align_hourly_grid(raw)
    aligned_twice = deduplicate_and_align_hourly_grid(
        pd.concat([aligned_once, raw], ignore_index=True)
    )

    assert len(aligned_once) == 3
    assert aligned_once.loc[0, "aqi"] == 125.0
    assert math.isnan(aligned_once.loc[1, "aqi"])  # Missing middle hour 01:00 UTC
    # 01:00 UTC == 06:00 PKT (not strict night), whereas 00:00 UTC == 05:00 PKT; test night UV=0 at 18:00 UTC (23:00 PKT)
    pd.testing.assert_frame_equal(aligned_once, aligned_twice)


# =============================================================================
# 3. STRICT ANTI-LEAKAGE CANARY PROOF (Rule 5)
# =============================================================================
def test_strict_no_future_leakage_canary_across_imputation_and_rolling_features() -> None:
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    base_raw = _make_synthetic_raw_history(start, hours=80)

    # Introduce missing gaps before and after cutoff index 45 (both short and >6h gaps).
    base_raw.loc[10:12, "aqi"] = np.nan
    base_raw.loc[20:29, "temperature_c"] = np.nan
    base_raw.loc[43:44, "wind_dir_deg"] = np.nan
    base_raw.loc[46:55, "aqi"] = np.nan

    # Canary dataset: identical up to index 45 (t <= start + 45h), wildly mutated in future t >= 46!
    mutated_future_raw = base_raw.copy()
    mutated_future_raw.loc[46:, "aqi"] = 995.0
    mutated_future_raw.loc[46:, "temperature_c"] = 58.0
    mutated_future_raw.loc[46:, "humidity_pct"] = 99.0
    mutated_future_raw.loc[46:, "precip_mm"] = 120.0
    mutated_future_raw.loc[46:, "wind_speed_ms"] = 45.0
    mutated_future_raw.loc[46:, "wind_dir_deg"] = 180.0

    _, feat_base = run_feature_pipeline(base_raw)
    _, feat_mutated = run_feature_pipeline(mutated_future_raw)

    # Exclude `+24h` target columns (which legitimately look +24h ahead for training labels);
    # EVERY input feature, imputed metric, lag, rate-of-change, and rolling window at rows 0..45
    # MUST be 100% bit-for-bit identical!
    non_target_cols = [
        c
        for c in feat_base.columns
        if not c.startswith("target_")
    ]

    for col in non_target_cols:
        s1 = feat_base.loc[:45, col]
        s2 = feat_mutated.loc[:45, col]
        if pd.api.types.is_numeric_dtype(s1):
            np.testing.assert_allclose(
                s1.to_numpy(dtype="float64"),
                s2.to_numpy(dtype="float64"),
                rtol=0.0,
                atol=1e-12,
                err_msg=f"Future leakage detected in column {col!r}!",
            )
        else:
            assert s1.equals(s2), f"Future leakage detected in column {col!r}!"


# =============================================================================
# 4. SHORT GAP, LONG OUTAGE (>6H), AND FIRST-RUN COLD START (NO HISTORY)
# =============================================================================
def test_short_gap_long_gap_and_first_run_cold_start_with_no_history() -> None:
    start = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
    raw = _make_synthetic_raw_history(start, hours=60)

    # Day 1 at index 5 has temperature_c = X0; Day 2 at index 29 has temperature_c = X1.
    day1_val = float(raw.loc[5, "temperature_c"])
    day2_val = float(raw.loc[29, "temperature_c"])
    expected_past_median = float(np.median([day1_val, day2_val]))

    # Create a 10-hour outage from index 46 to 55 (spanning index 53 == 24h after index 29, same hour_pkt!).
    raw.loc[46:55, "temperature_c"] = np.nan

    _, engineered = run_feature_pipeline(raw)
    # First 6 hours of gap (46..51) use Tier 1 ffill from index 45.
    assert math.isclose(
        engineered.loc[51, "temperature_c"], float(raw.loc[45, "temperature_c"])
    )
    # Index 53 is hour 8 of the gap (> 6h limit) -> uses Tier 2 past-only same-hour-of-day median!
    assert math.isclose(
        engineered.loc[53, "temperature_c"], expected_past_median, rel_tol=1e-6
    )
    assert engineered.loc[53, "is_imputed_temperature_c"] == 1
    assert engineered.loc[45, "is_imputed_temperature_c"] == 0

    # Cold start: first run ever with zero history and total API outage (all NaNs on 1 row at 18:00 UTC / 23:00 PKT).
    t_night = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)
    empty_bundle = LiveIngestionBundle(
        fetched_at_utc=t_night,
        openweather=None,
        aqicn=None,
        open_meteo=None,
        errors={"all": "down"},
    )
    _, cold_feat = append_live_bundle_and_build_features(None, empty_bundle)
    assert len(cold_feat) == 1
    non_target_cols = [
        c
        for c in cold_feat.columns
        if not c.startswith("target_")
        and c not in ("aqicn_aqi", "ow_epa_aqi", "pm2_5", "pm10", "o3", "no2", "so2", "co")
    ]
    # Zero NaNs in any model feature on cold-start first run!
    assert cold_feat[non_target_cols].isna().sum().sum() == 0
    # At 23:00 PKT (night), UV index is deterministically 0.0.
    assert cold_feat.loc[0, "uv_index"] == 0.0


# =============================================================================
# 5 & 6. CIRCULAR WIND (359 <-> 1 DEG) & PHYSICAL BOUNDS INVARIANCE (R2, Rule 5)
# =============================================================================
def test_circular_wind_wrap_and_physical_bounds_invariance() -> None:
    assert math.isclose(float(wrapped_angle_diff_deg(1.0, 359.0)), 2.0)
    assert math.isclose(float(wrapped_angle_diff_deg(359.0, 1.0)), -2.0)

    t0 = datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)
    raw = _make_synthetic_raw_history(t0, hours=30)
    raw.loc[0, "wind_dir_deg"] = 359.0
    raw.loc[1, "wind_dir_deg"] = 1.0
    raw.loc[2, "wind_dir_deg"] = np.nan  # Imputed across North boundary

    _, feat = run_feature_pipeline(raw)
    assert math.isclose(feat.loc[1, "wind_dir_roc_1h"], 2.0, abs_tol=1e-6)
    # Forward-filled circular component from 1.0 deg stays 1.0 deg (near North, NOT 180 deg).
    assert math.isclose(feat.loc[2, "wind_dir_deg"], 1.0, abs_tol=1e-6)

    for metric in TARGET_COLUMNS:
        for val in feat[metric].tolist():
            assert is_within_valid_bounds(metric, val), f"{metric}={val} out of bounds"


# =============================================================================
# 7. +24H TARGET SHIFTING & NEWEST-24H FORECAST-ONLY SPLIT (R4)
# =============================================================================
def test_24h_target_alignment_historical_fusion_and_newest_24h_split() -> None:
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    ow_records = [
        OpenWeatherRecord(
            timestamp_utc=start + timedelta(hours=i),
            observed_at_utc=start + timedelta(hours=i),
            epa_aqi=100.0 + i,
            pm2_5=35.4,
        )
        for i in range(60)
    ]
    om_records = [
        OpenMeteoRecord(
            timestamp_utc=start + timedelta(hours=i),
            observed_at_utc=start + timedelta(hours=i),
            temperature_c=15.0 + 0.1 * i,
            humidity_pct=65.0,
            precip_mm=2.0 if i == 30 else 0.0,
            uv_index=3.0,
            wind_speed_ms=2.0,
            wind_dir_deg=(i * 10.0) % 360.0,
        )
        for i in range(60)
    ]

    fused_hist = fuse_historical_records(ow_records, om_records)
    _, full_df = run_feature_pipeline(fused_hist)
    train_df, forecast_only_df = split_training_and_live_inference(full_df)

    # 60 total hours -> 36 training hours (0..35) with observed t+24h, 24 forecast-only hours (36..59).
    assert len(train_df) == 36
    assert len(forecast_only_df) == 24

    # Hour 6 target (+24h = hour 30) has precip_mm=2.0 -> target_rain_prob == 1.0 and target_aqi == 130.0.
    assert train_df.loc[6, "target_aqi"] == 130.0
    assert train_df.loc[6, "target_precip_mm"] == 2.0
    assert train_df.loc[6, "target_rain_prob"] == 1.0
    assert train_df.loc[5, "target_rain_prob"] == 0.0

    # Zero NaNs in train_df targets; ALL rows in forecast_only_df have NaN targets (newest 24h).
    assert train_df[list(SUPERVISED_TARGET_COLUMNS)].isna().sum().sum() == 0
    assert forecast_only_df[list(SUPERVISED_TARGET_COLUMNS)].isna().all().all()
