"""Comprehensive offline unit tests for the 4-node LangGraph layer, logs, alerts, and drift (R6, R7, R10)."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests
from pydantic import SecretStr

from src.agents.drift import dispatch_github_retraining_workflow
from src.agents.graph import run_agentic_forecast_cycle
from src.agents.hazard_rules import (
    AUDIENCES,
    evaluate_24h_forecast_hazards,
    evaluate_single_hour_point,
)
from src.agents.ledger_and_logs import (
    AGENT_CALL_LOG_FG_NAME,
    AGENT_FAILURE_LOG_FG_NAME,
    DRIFT_LOG_FG_NAME,
    FORECAST_LEDGER_FG_NAME,
    HopsworksLogStore,
)
from src.agents.llm_client import (
    GroqReasoningClient,
    ReportContradictionError,
    validate_report_consistency,
)
from src.config import TARGET_COLUMNS, Settings
from src.feature_store.hopsworks_client import HopsworksFeatureStoreClient
from src.features.pipeline import run_feature_pipeline
from src.pipelines.training_pipeline import run_training_pipeline
from src.training.registry import HopsworksModelRegistryClient


# =============================================================================
# IN-MEMORY HOPSWORKS DOUBLE WITH PRIMARY-KEY UPSERT SEMANTICS
# =============================================================================
class _UpsertFeatureGroup:
    def __init__(self, primary_key: list[str]) -> None:
        self.primary_key = primary_key
        self._df: pd.DataFrame | None = None

    def insert(self, df: pd.DataFrame, **kwargs: Any) -> tuple[None, None]:
        incoming = df.copy()
        if self._df is None or self._df.empty:
            self._df = incoming.reset_index(drop=True)
        elif self.primary_key:
            merged = pd.concat([self._df, incoming], ignore_index=True)
            self._df = merged.drop_duplicates(
                subset=self.primary_key, keep="last"
            ).reset_index(drop=True)
        else:
            self._df = pd.concat([self._df, incoming], ignore_index=True)
        return None, None

    def read(self) -> pd.DataFrame:
        if self._df is None:
            raise RuntimeError("Feature group path does not exist yet")
        return self._df.copy()


class _UpsertFeatureStore:
    def __init__(self) -> None:
        self.groups: dict[tuple[str, int], _UpsertFeatureGroup] = {}

    def get_or_create_feature_group(
        self,
        name: str,
        version: int,
        primary_key: list[str] | None = None,
        **kwargs: Any,
    ) -> _UpsertFeatureGroup:
        key = (name, version)
        if key not in self.groups:
            self.groups[key] = _UpsertFeatureGroup(primary_key or [])
        return self.groups[key]

    def get_feature_group(
        self, name: str, version: int
    ) -> _UpsertFeatureGroup | None:
        return self.groups.get((name, version))


class _SavedModelArtifact:
    def __init__(
        self, name: str, version: int, metrics: dict[str, float], root: Path
    ) -> None:
        self.name = name
        self.version = version
        self.training_metrics = dict(metrics)
        self._dir = root / f"{name}_v{version}"

    def save(self, src_dir: str) -> "_SavedModelArtifact":
        if self._dir.exists():
            shutil.rmtree(self._dir)
        shutil.copytree(src_dir, self._dir)
        return self

    def download(self) -> str:
        return str(self._dir)


class _PythonMR:
    def __init__(self, mr: "_InMemMR") -> None:
        self._mr = mr

    def create_model(
        self, name: str, metrics: dict[str, float], description: str = ""
    ) -> _SavedModelArtifact:
        items = self._mr.models.setdefault(name, [])
        art = _SavedModelArtifact(name, len(items) + 1, metrics, self._mr.root)
        items.append(art)
        return art


class _InMemMR:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.models: dict[str, list[_SavedModelArtifact]] = {}
        self.python = _PythonMR(self)

    def get_best_model(
        self, name: str, metric: str = "val_rmse", direction: str = "min"
    ) -> _SavedModelArtifact | None:
        items = self.models.get(name) or []
        if not items:
            return None
        return min(items, key=lambda m: float(m.training_metrics.get(metric, 1e9)))


class _InMemProject:
    def __init__(self, root: Path) -> None:
        self.fs = _UpsertFeatureStore()
        self.mr = _InMemMR(root)

    def get_feature_store(self) -> _UpsertFeatureStore:
        return self.fs

    def get_model_registry(self) -> _InMemMR:
        return self.mr


def _build_lahore_features(
    hours: int = 150,
    *,
    aqi_base: float = 165.0,
) -> pd.DataFrame:
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(7)
    rows = []
    for i in range(hours):
        ts = start + timedelta(hours=i)
        diurnal = math.sin((i - 6) / 24.0 * 2.0 * math.pi)
        wave = math.cos(i / 48.0 * 2.0 * math.pi)
        rows.append(
            {
                "timestamp_utc": ts,
                "observed_at_utc": ts,
                "aqi": aqi_base - 20.0 * diurnal + 15.0 * wave + float(rng.normal(0, 5.0)),
                "temperature_c": 20.0 + 5.0 * diurnal + float(rng.normal(0, 0.5)),
                "precip_mm": 0.5 if (i % 31 == 0 and i > 0) else 0.0,
                "rain_prob": 0.60 if (i % 31 == 0 and i > 0) else 0.05,
                "humidity_pct": 58.0 - 10.0 * diurnal,
                "uv_index": max(0.0, 5.5 * diurnal),
                "wind_speed_ms": 2.8 + 0.7 * diurnal,
                "wind_dir_deg": (350.0 + 12.0 * math.sin(i / 10.0)) % 360.0,
                "pm2_5": 75.0,
                "pm10": 120.0,
                "o3": 28.0,
                "no2": 22.0,
                "so2": 9.0,
                "co": 550.0,
                "aqi_source": "aqicn",
                "weather_source": "openweather",
            }
        )
    _, feat_df = run_feature_pipeline(pd.DataFrame(rows))
    return feat_df


# =============================================================================
# 1. EXACT HAZARD THRESHOLD BOUNDARIES ACROSS ALL 6 METRICS & 3 AUDIENCES
# =============================================================================
def test_exact_hazard_threshold_boundaries_across_all_six_metrics() -> None:
    ts = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)

    # Just below every threshold -> ZERO hazards!
    below = {
        "aqi": 100.9,
        "temperature_c": 35.9,
        "precip_mm": 2.49,
        "rain_prob": 0.69,
        "humidity_pct": 79.9,
        "uv_index": 2.99,
        "wind_speed_ms": 7.99,
    }
    assert evaluate_single_hour_point(below, ts) == []

    # Exact lower-tier boundaries:
    # AQI 101 -> sensitive_groups only; AQI 151 -> all 3 audiences!
    ev_aqi_101 = evaluate_single_hour_point({"aqi": 101.0}, ts)
    assert {e.audience for e in ev_aqi_101} == {"sensitive_groups"}
    ev_aqi_151 = evaluate_single_hour_point({"aqi": 151.0}, ts)
    assert {e.audience for e in ev_aqi_151} == set(AUDIENCES)

    # Temp 36.0 -> outdoor_workers; 38.0 -> +sensitive_groups; 40.0 -> all 3; cold 2.0 -> all 3
    assert {e.audience for e in evaluate_single_hour_point({"temperature_c": 36.0}, ts)} == {
        "outdoor_workers"
    }
    assert {e.audience for e in evaluate_single_hour_point({"temperature_c": 38.0}, ts)} == {
        "outdoor_workers",
        "sensitive_groups",
    }
    assert {e.audience for e in evaluate_single_hour_point({"temperature_c": 40.0}, ts)} == set(
        AUDIENCES
    )
    assert {e.audience for e in evaluate_single_hour_point({"temperature_c": 2.0}, ts)} == set(
        AUDIENCES
    )

    # Precip 2.5 mm -> sensitive & outdoor; 7.6 mm -> all 3; rain_prob 0.80 -> all 3
    assert {e.audience for e in evaluate_single_hour_point({"precip_mm": 2.5}, ts)} == {
        "sensitive_groups",
        "outdoor_workers",
    }
    assert {e.audience for e in evaluate_single_hour_point({"precip_mm": 7.6}, ts)} == set(
        AUDIENCES
    )
    assert {e.audience for e in evaluate_single_hour_point({"rain_prob": 0.80}, ts)} == set(
        AUDIENCES
    )

    # Humidity: 80% + 32°C -> outdoor_workers; 90% -> all 3; <= 15% -> all 3
    assert {
        e.audience
        for e in evaluate_single_hour_point(
            {"humidity_pct": 80.0, "temperature_c": 32.0}, ts
        )
    } == {"outdoor_workers"}
    assert {e.audience for e in evaluate_single_hour_point({"humidity_pct": 90.0}, ts)} == set(
        AUDIENCES
    )
    assert {e.audience for e in evaluate_single_hour_point({"humidity_pct": 15.0}, ts)} == set(
        AUDIENCES
    )

    # UV Index: 3.0 -> sensitive; 6.0 -> sensitive + outdoor; 8.0 -> all 3
    assert {e.audience for e in evaluate_single_hour_point({"uv_index": 3.0}, ts)} == {
        "sensitive_groups"
    }
    assert {e.audience for e in evaluate_single_hour_point({"uv_index": 6.0}, ts)} == {
        "sensitive_groups",
        "outdoor_workers",
    }
    assert {e.audience for e in evaluate_single_hour_point({"uv_index": 8.0}, ts)} == set(
        AUDIENCES
    )

    # Wind speed: 8.0 -> sensitive; 10.8 -> sensitive + outdoor; 13.9 -> all 3
    assert {e.audience for e in evaluate_single_hour_point({"wind_speed_ms": 8.0}, ts)} == {
        "sensitive_groups"
    }
    assert {e.audience for e in evaluate_single_hour_point({"wind_speed_ms": 10.8}, ts)} == {
        "sensitive_groups",
        "outdoor_workers",
    }
    assert {e.audience for e in evaluate_single_hour_point({"wind_speed_ms": 13.9}, ts)} == set(
        AUDIENCES
    )


# =============================================================================
# 2 & 3. CONTRADICTORY LLM REPORTS, LLM OUTAGES, SECRET STRIPPING, & ALERT DEDUP
# =============================================================================
def test_report_consistency_validator_rejects_contradictions() -> None:
    dry_smoggy_summary = {
        "aqi": {"min": 190.0, "max": 245.0, "mean": 215.0},
        "temperature_c": {"min": 14.0, "max": 22.0, "mean": 18.0},
        "precip_mm": {"min": 0.0, "max": 0.0, "mean": 0.0},
        "rain_prob": {"min": 0.0, "max": 0.05, "mean": 0.02},
    }
    ts = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    hazards, _ = evaluate_24h_forecast_hazards(
        [
            {
                "target_timestamp_utc": ts,
                "metric_name": "aqi",
                "forecast_value": 245.0,
            }
        ]
    )

    # 1. Falsely claiming heavy rain on dry forecast -> rejected!
    with pytest.raises(ReportContradictionError, match="heavy rain"):
        validate_report_consistency(
            "Lahore braces for torrential heavy rain and flash flooding today at 18°C with AQI 240.",
            dry_smoggy_summary,
            hazards,
        )

    # 2. Falsely claiming clean air during AQI 245 smog -> rejected!
    with pytest.raises(ReportContradictionError, match="clean/good air"):
        validate_report_consistency(
            "Residents across Lahore will enjoy clean air and good air quality at 19°C today.",
            dry_smoggy_summary,
            hazards,
        )

    # 3. Hallucinating 48°C heatwave when forecast is 14-22°C -> rejected!
    with pytest.raises(ReportContradictionError, match="Celsius"):
        validate_report_consistency(
            "Lahore faces scorching temperatures of 48°C with unhealthy smog AQI 245 and dry skies.",
            dry_smoggy_summary,
            hazards,
        )


def test_langgraph_alert_deduplication_llm_failure_fallback_and_secret_redaction() -> None:
    fake_groq_secret = "gsk_" + "UnitTestGroqSecretKey99887766"
    settings = Settings(groq_api_key=SecretStr(fake_groq_secret))
    feat_df = _build_lahore_features(hours=140, aqi_base=195.0)
    origin_t1 = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)

    with tempfile.TemporaryDirectory() as tmp_dir:
        proj = _InMemProject(Path(tmp_dir))
        fs_client = HopsworksFeatureStoreClient(settings, project=proj)
        reg_client = HopsworksModelRegistryClient(settings, project=proj)
        log_store = HopsworksLogStore(settings, project=proj)
        fs_client.upsert_hourly_features(feat_df)

        # Run 1: LLM crashes on alerts AND returns contradictory rain report -> both fall back cleanly!
        def _flaky_llm(prompt: str) -> str:
            if "Return ONLY a valid JSON" in prompt:
                raise RuntimeError(f"Groq 503 outage key={fake_groq_secret}")
            # Contradictory heavy rain hallucination on dry Lahore winter forecast!
            return (
                "LAHORE BULLETIN: Expect heavy rain and thunderstorm flooding across Lahore "
                "all afternoon with temperatures near 20°C and smog AQI 195."
            )

        llm_flaky = GroqReasoningClient(settings, llm_invoke_fn=_flaky_llm)
        cycle1 = run_agentic_forecast_cycle(
            settings,
            store_client=fs_client,
            registry_client=reg_client,
            log_store=log_store,
            llm_client=llm_flaky,
            reference_utc=origin_t1,
        )

        assert cycle1.forecast_count == 24 * len(TARGET_COLUMNS)
        assert cycle1.hazard_count > 0
        assert cycle1.is_new_alert is True
        assert cycle1.report_regenerated is True
        assert cycle1.used_llm_fallback_count == 2
        assert "LAHORE 24-HOUR WEATHER & AIR-QUALITY DESK" in cycle1.weather_report

        # Verify Failure Log captured both failures with ZERO leaked secrets!
        failures_df = log_store.read_failure_logs()
        assert len(failures_df) >= 2
        dumped_failures = failures_df.to_json()
        assert fake_groq_secret not in dumped_failures
        assert "ReportContradictionError" in set(failures_df["error_type"])

        # Run 2 (1 hour later, identical hazard fingerprint, no daily flag):
        # Must recover SharedLedgerState from Forecast Ledger, set is_new_alert=False,
        # and SKIP weather_report_agent LLM regeneration!
        report_llm_calls = 0

        def _good_llm(prompt: str) -> str:
            nonlocal report_llm_calls
            if "Return ONLY a valid JSON" in prompt:
                return json.dumps(
                    {
                        "general_public": "Lahore smog advisory: wear N95 masks outdoors today.",
                        "sensitive_groups": "Stay indoors with air filtration due to elevated AQI.",
                        "outdoor_workers": "Use N95 PPE and take clean-air indoor breaks.",
                    }
                )
            report_llm_calls += 1
            return (
                "Lahore faces unhealthy winter smog over the next 24 hours with AQI near 195, "
                "dry skies, and mild temperatures around 20°C. Wear N95 masks outdoors."
            )

        llm_good = GroqReasoningClient(settings, llm_invoke_fn=_good_llm)
        cycle2 = run_agentic_forecast_cycle(
            settings,
            store_client=fs_client,
            registry_client=reg_client,
            log_store=log_store,
            llm_client=llm_good,
            reference_utc=origin_t1 + timedelta(hours=1),
            force_daily_report=False,
        )
        assert cycle2.is_new_alert is False
        assert cycle2.report_regenerated is False
        assert report_llm_calls == 0
        assert cycle2.weather_report == cycle1.weather_report

        # Run 3 with force_daily_report=True -> forces daily report regeneration!
        cycle3 = run_agentic_forecast_cycle(
            settings,
            store_client=fs_client,
            registry_client=reg_client,
            log_store=log_store,
            llm_client=llm_good,
            reference_utc=origin_t1 + timedelta(hours=2),
            force_daily_report=True,
        )
        assert cycle3.report_regenerated is True
        assert report_llm_calls == 1


# =============================================================================
# 4 & 5. DATA DRIFT + MODEL DRIFT + 24H COOLDOWN + LOG TABLE COMPLETENESS
# =============================================================================
def test_drift_agent_detects_data_and_model_drift_and_enforces_24h_cooldown() -> None:
    fake_pat = "github_pat_" + "0" * 24
    settings = Settings(github_pat=SecretStr(fake_pat))
    base_df = _build_lahore_features(hours=145, aqi_base=155.0)

    with tempfile.TemporaryDirectory() as tmp_dir:
        proj = _InMemProject(Path(tmp_dir))
        fs_client = HopsworksFeatureStoreClient(settings, project=proj)
        reg_client = HopsworksModelRegistryClient(settings, project=proj)
        log_store = HopsworksLogStore(settings, project=proj)
        fs_client.upsert_hourly_features(base_df)

        # Train & register baseline models on normal AQI (~155).
        run_training_pipeline(
            settings,
            store_client=fs_client,
            registry_client=reg_client,
            metrics_to_train=("aqi", "temperature_c"),
            embargo_hours=12,
            lstm_epochs=4,
        )

        # Seed past Forecast Ledger entries predicting AQI=150 for timestamps that actually turned out 420!
        recent_ts = base_df["timestamp_utc"].tail(12).tolist()
        bad_past_forecasts = [
            {
                "run_id": "seed_past",
                "forecast_origin_utc": ts - timedelta(hours=24),
                "target_timestamp_utc": ts,
                "horizon_hours": 24,
                "metric_name": "aqi",
                "forecast_value": 150.0,
                "model_family": "ridge",
                "model_version": 1,
            }
            for ts in recent_ts
        ]
        log_store.write_forecast_ledger(
            bad_past_forecasts, log_store.read_latest_shared_state()
        )

        # Shift live AQI features violently to ~430 (triggers BOTH data drift PSI>=0.25 & model drift ratio>=1.5)!
        shifted_df = _build_lahore_features(hours=145, aqi_base=430.0)
        fs_client.upsert_hourly_features(shifted_df)

        trigger_reasons: list[str] = []

        def _capture_retrain(reason: str) -> tuple[bool, str]:
            trigger_reasons.append(reason)
            return True, "mock_dispatched"

        t_check = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
        drift_run1 = run_agentic_forecast_cycle(
            settings,
            store_client=fs_client,
            registry_client=reg_client,
            log_store=log_store,
            retrain_trigger_fn=_capture_retrain,
            reference_utc=t_check,
        )
        assert drift_run1.retrain_triggered is True
        assert drift_run1.cooldown_skipped is False
        assert "aqi" in drift_run1.breached_drift_metrics
        assert len(trigger_reasons) == 1

        # 2 hours later (within 24h cooldown): drift still breached, but retraining MUST NOT re-trigger!
        drift_run2 = run_agentic_forecast_cycle(
            settings,
            store_client=fs_client,
            registry_client=reg_client,
            log_store=log_store,
            retrain_trigger_fn=_capture_retrain,
            reference_utc=t_check + timedelta(hours=2),
        )
        assert drift_run2.retrain_triggered is False
        assert drift_run2.cooldown_skipped is True
        assert len(trigger_reasons) == 1  # Still 1!

        # 25 hours later (after 24h cooldown expires): retraining triggers cleanly again!
        drift_run3 = run_agentic_forecast_cycle(
            settings,
            store_client=fs_client,
            registry_client=reg_client,
            log_store=log_store,
            retrain_trigger_fn=_capture_retrain,
            reference_utc=t_check + timedelta(hours=25),
        )
        assert drift_run3.retrain_triggered is True
        assert len(trigger_reasons) == 2

        # Verify all required Hopsworks log Feature Groups exist and contain records (R7).
        assert (FORECAST_LEDGER_FG_NAME, 1) in proj.fs.groups
        assert (AGENT_CALL_LOG_FG_NAME, 1) in proj.fs.groups
        assert (DRIFT_LOG_FG_NAME, 1) in proj.fs.groups
        drift_table = log_store.read_drift_logs()
        assert {"data", "model"}.issubset(set(drift_table["drift_type"]))
        assert "retrain_triggered" in set(drift_table["action_taken"])
        assert "cooldown_skipped" in set(drift_table["action_taken"])
        # Confirm AGENT_FAILURE_LOG_FG_NAME is also a valid constant
        assert AGENT_FAILURE_LOG_FG_NAME == "lahore_agent_failure_log"

    # Also verify GitHub dispatch redacts GITHUB_PAT on network failure (Rule 3).
    class _FailPostSession:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            raise requests.ConnectionError(f"Failed auth Bearer {fake_pat}")

        def close(self) -> None:
            pass

    ok, note = dispatch_github_retraining_workflow(
        settings, "aqi drift", session=_FailPostSession()  # type: ignore[arg-type]
    )
    assert ok is False
    assert fake_pat not in note
