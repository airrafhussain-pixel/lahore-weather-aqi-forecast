"""Comprehensive unit tests for multi-family training, circular metrics, Registry promotion, & SHAP."""

from __future__ import annotations

import math
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from pydantic import SecretStr

from src.analytics.explainability import (
    build_global_shap_bar_figure,
    build_local_shap_waterfall_figure,
    compute_shap_explanation,
)
from src.config import TARGET_COLUMNS, Settings, is_within_valid_bounds
from src.feature_store.hopsworks_client import HopsworksFeatureStoreClient
from src.features.pipeline import run_feature_pipeline
from src.features.targets import split_training_and_live_inference
from src.pipelines.training_pipeline import run_training_pipeline
from src.training.metrics import EvaluationMetrics, compute_regression_metrics
from src.training.models import (
    MODEL_FAMILIES,
    Naive24hBaseline,
    RidgeForecaster,
    build_candidate_forecasters,
)
from src.training.registry import (
    HopsworksModelRegistryClient,
    ModelRegistryError,
    compute_training_reference_stats,
)
from src.training.split import (
    InsufficientTrainingDataError,
    chronological_train_val_split,
    select_feature_columns,
)


# =============================================================================
# IN-MEMORY FAKE HOPSWORKS PROJECT (FEATURE STORE + MODEL REGISTRY)
# =============================================================================
class _FakeSavedModel:
    def __init__(
        self,
        name: str,
        version: int,
        metrics: dict[str, float],
        storage_root: Path,
    ) -> None:
        self.name = name
        self.version = version
        self.training_metrics = dict(metrics)
        self._artifact_dir = storage_root / f"{name}_v{version}"

    def save(self, model_path: str) -> "_FakeSavedModel":
        if self._artifact_dir.exists():
            shutil.rmtree(self._artifact_dir)
        shutil.copytree(model_path, self._artifact_dir)
        return self

    def download(self) -> str:
        return str(self._artifact_dir)


class _FakePythonRegistryNamespace:
    def __init__(self, registry: "_FakeModelRegistry") -> None:
        self._registry = registry

    def create_model(
        self,
        name: str,
        metrics: dict[str, float],
        description: str = "",
    ) -> _FakeSavedModel:
        versions = self._registry.models.setdefault(name, [])
        next_ver = len(versions) + 1
        entry = _FakeSavedModel(
            name=name,
            version=next_ver,
            metrics=metrics,
            storage_root=self._registry.root_dir,
        )
        versions.append(entry)
        return entry


class _FakeModelRegistry:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.models: dict[str, list[_FakeSavedModel]] = {}
        self.python = _FakePythonRegistryNamespace(self)

    def get_best_model(
        self, name: str, metric: str = "val_rmse", direction: str = "min"
    ) -> _FakeSavedModel | None:
        entries = self.models.get(name) or []
        if not entries:
            return None
        key_fn = lambda m: float(m.training_metrics.get(metric, float("inf")))
        return min(entries, key=key_fn) if direction == "min" else max(entries, key=key_fn)


class _FakeFeatureGroup:
    def __init__(self) -> None:
        self.df = pd.DataFrame()

    def insert(self, df: pd.DataFrame, **kwargs: Any) -> tuple[None, None]:
        self.df = df.copy()
        return None, None

    def read(self) -> pd.DataFrame:
        return self.df.copy()


class _FakeFeatureStore:
    def __init__(self) -> None:
        self.fgs: dict[tuple[str, int], _FakeFeatureGroup] = {}

    def get_or_create_feature_group(
        self, name: str, version: int, **kwargs: Any
    ) -> _FakeFeatureGroup:
        fg = self.fgs.setdefault((name, version), _FakeFeatureGroup())
        return fg

    def get_feature_group(
        self, name: str, version: int
    ) -> _FakeFeatureGroup | None:
        return self.fgs.get((name, version))


class _FakeFullHopsworksProject:
    def __init__(self, root_dir: Path) -> None:
        self.fs = _FakeFeatureStore()
        self.mr = _FakeModelRegistry(root_dir)

    def get_feature_store(self) -> _FakeFeatureStore:
        return self.fs

    def get_model_registry(self) -> _FakeModelRegistry:
        return self.mr


def _build_synthetic_engineered_dataset(hours: int = 160) -> pd.DataFrame:
    """Generate realistic diurnal + trend Lahore hourly observations and engineer +24h targets."""
    start = datetime(2026, 11, 25, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(42)
    rows = []
    for i in range(hours):
        ts = start + timedelta(hours=i)
        diurnal = math.sin((i - 6) / 24.0 * 2.0 * math.pi)
        slow_wave = math.cos(i / 48.0 * 2.0 * math.pi)
        rain_burst = 2.4 if (i % 29 in (0, 1)) else 0.0
        rows.append(
            {
                "timestamp_utc": ts,
                "observed_at_utc": ts,
                # Include mean-reverting shock component so learned models beat pure 24h persistence!
                "aqi": 170.0 - 35.0 * diurnal + 25.0 * slow_wave + float(rng.normal(0, 8.0)),
                "temperature_c": 21.0 + 6.5 * diurnal + 2.0 * slow_wave + float(rng.normal(0, 0.8)),
                "precip_mm": rain_burst,
                "rain_prob": 0.85 if rain_burst > 0 else 0.05,
                "humidity_pct": 62.0 - 14.0 * diurnal + float(rng.normal(0, 2.5)),
                "uv_index": max(0.0, 6.5 * diurnal),
                "wind_speed_ms": 3.0 + 1.2 * diurnal + float(rng.uniform(-0.4, 0.4)),
                "wind_dir_deg": (355.0 + 18.0 * math.sin(i / 12.0)) % 360.0,
                "pm2_5": 85.0 - 15.0 * diurnal,
                "pm10": 140.0,
                "o3": 32.0,
                "no2": 28.0,
                "so2": 11.0,
                "co": 640.0,
                "aqi_source": "aqicn",
                "weather_source": "openweather",
            }
        )
    _, full_df = run_feature_pipeline(pd.DataFrame(rows))
    return full_df


# =============================================================================
# 1. STANDARD & CIRCULAR WIND METRICS + ZERO-VARIANCE R2 STABILITY (R2, R5)
# =============================================================================
def test_standard_and_circular_wind_metrics_and_zero_variance_r2() -> None:
    # 359 deg vs 1 deg is 2 deg error, NOT 358 deg!
    circ = compute_regression_metrics(
        np.array([359.0, 1.0, 0.0]),
        np.array([1.0, 359.0, 358.0]),
        circular=True,
    )
    assert math.isclose(circ.rmse, 2.0, abs_tol=1e-6)
    assert math.isclose(circ.mae, 2.0, abs_tol=1e-6)
    assert math.isfinite(circ.r2)

    # Constant dry-spell ground truth (all zeros) produces finite R2 without division-by-zero NaN.
    dry_exact = compute_regression_metrics([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert dry_exact.r2 == 1.0
    dry_off = compute_regression_metrics([0.0, 0.0, 0.0], [0.0, 0.1, 0.0])
    assert dry_off.r2 == 0.0


# =============================================================================
# 2. CHRONOLOGICAL SPLIT, ANTI-LEAKAGE EMBARGO, & INSUFFICIENT DATA ERROR
# =============================================================================
def test_chronological_split_embargo_and_insufficient_data_handling() -> None:
    full_df = _build_synthetic_engineered_dataset(hours=140)
    train_ready, _ = split_training_and_live_inference(full_df)

    train_df, val_df = chronological_train_val_split(
        train_ready, val_fraction=0.2, embargo_hours=24
    )
    # Strictly chronological + 24h embargo gap between train end and validation start.
    gap = val_df["timestamp_utc"].min() - train_df["timestamp_utc"].max()
    assert gap >= timedelta(hours=25)

    feat_cols = select_feature_columns(train_df)
    assert all(not c.startswith("target_") for c in feat_cols)
    assert "timestamp_utc" not in feat_cols
    assert "aqi_source" not in feat_cols

    # Too little data raises InsufficientTrainingDataError cleanly (Rule 5).
    with pytest.raises(InsufficientTrainingDataError):
        chronological_train_val_split(train_ready.iloc[:20], embargo_hours=24)


# =============================================================================
# 3 & 4. ALL 4 FAMILIES + NAIVE BASELINE, NAN FEATURES, & VALID OUTPUT BOUNDS
# =============================================================================
@pytest.mark.parametrize("test_metric", ["aqi", "rain_prob", "wind_dir_deg", "humidity_pct"])
def test_all_four_model_families_handle_nans_and_respect_physical_bounds(
    test_metric: str,
) -> None:
    full_df = _build_synthetic_engineered_dataset(hours=130)
    train_ready, _ = split_training_and_live_inference(full_df)
    train_df, val_df = chronological_train_val_split(
        train_ready, val_fraction=0.2, embargo_hours=12
    )
    feat_cols = select_feature_columns(train_df)

    # Inject NaNs into validation features and extreme outliers to test imputer + clipping (Rule 5).
    dirty_val = val_df.copy()
    dirty_val.loc[dirty_val.index[0], feat_cols[0]] = np.nan
    dirty_val.loc[dirty_val.index[-1], "humidity_pct"] = 999.0

    naive = Naive24hBaseline(test_metric, feat_cols).fit(train_df)
    naive_preds = naive.predict(dirty_val)
    assert len(naive_preds) == len(dirty_val)
    assert all(is_within_valid_bounds(test_metric, float(v)) for v in naive_preds)

    candidates = build_candidate_forecasters(test_metric, feat_cols, lstm_epochs=6)
    assert set(candidates.keys()) == set(MODEL_FAMILIES)

    for fam, forecaster in candidates.items():
        forecaster.fit(train_df)
        preds = forecaster.predict(dirty_val)
        assert preds.shape == (len(dirty_val),)
        assert np.all(np.isfinite(preds)), f"{fam} emitted non-finite prediction"
        for v in preds:
            assert is_within_valid_bounds(test_metric, float(v)), (
                f"{fam} prediction {v} violated bounds for {test_metric}"
            )
            if test_metric == "wind_dir_deg":
                assert 0.0 <= float(v) < 360.0


# =============================================================================
# 5. CONDITIONAL REGISTRY PROMOTION, WORSE-THAN-BASELINE GATE & SECRET REDACTION
# =============================================================================
def test_registry_conditional_promotion_baseline_gate_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full_df = _build_synthetic_engineered_dataset(hours=130)
    train_ready, _ = split_training_and_live_inference(full_df)
    train_df, val_df = chronological_train_val_split(
        train_ready, val_fraction=0.2, embargo_hours=12
    )
    feat_cols = select_feature_columns(train_df)
    ref_stats = compute_training_reference_stats(train_df, feat_cols)

    ridge = RidgeForecaster("aqi", feat_cols).fit(train_df)
    shap_dict = compute_shap_explanation(ridge, train_df, val_df).to_dict()

    with tempfile.TemporaryDirectory() as tmp_root:
        fake_proj = _FakeFullHopsworksProject(Path(tmp_root))
        reg = HopsworksModelRegistryClient(Settings(), project=fake_proj)

        # Case A: Candidate worse than 24h naive baseline -> NOT promoted (Rule 5).
        worse_than_naive = reg.register_if_better(
            metric_name="aqi",
            forecaster=ridge,
            val_metrics=EvaluationMetrics(rmse=25.0, mae=20.0, r2=0.4),
            naive_metrics=EvaluationMetrics(rmse=18.0, mae=14.0, r2=0.6),
            all_candidate_metrics={},
            training_reference_stats=ref_stats,
            shap_summary=shap_dict,
        )
        assert worse_than_naive.promoted is False
        assert worse_than_naive.beats_naive_baseline is False
        assert reg.load_active_model_bundle("aqi") is None

        # Case B: First valid candidate beating naive baseline -> Promoted as v1!
        first_promo = reg.register_if_better(
            metric_name="aqi",
            forecaster=ridge,
            val_metrics=EvaluationMetrics(rmse=14.0, mae=11.0, r2=0.75),
            naive_metrics=EvaluationMetrics(rmse=18.0, mae=14.0, r2=0.6),
            all_candidate_metrics={"ridge": {"val_rmse": 14.0}},
            training_reference_stats=ref_stats,
            shap_summary=shap_dict,
        )
        assert first_promo.promoted is True
        assert first_promo.registered_version == 1

        # Case C: Next day candidate has higher RMSE (15.2 > 14.0) -> Refused! Active stays v1.
        degraded = reg.register_if_better(
            metric_name="aqi",
            forecaster=ridge,
            val_metrics=EvaluationMetrics(rmse=15.2, mae=12.0, r2=0.70),
            naive_metrics=EvaluationMetrics(rmse=18.0, mae=14.0, r2=0.6),
            all_candidate_metrics={"ridge": {"val_rmse": 15.2}},
            training_reference_stats=ref_stats,
            shap_summary=shap_dict,
        )
        assert degraded.promoted is False
        assert degraded.registered_version == 1

        # Case D: Strictly better candidate (12.4 < 14.0) -> Promoted to v2 and downloadable!
        improved = reg.register_if_better(
            metric_name="aqi",
            forecaster=ridge,
            val_metrics=EvaluationMetrics(rmse=12.4, mae=9.5, r2=0.82),
            naive_metrics=EvaluationMetrics(rmse=18.0, mae=14.0, r2=0.6),
            all_candidate_metrics={"ridge": {"val_rmse": 12.4}},
            training_reference_stats=ref_stats,
            shap_summary=shap_dict,
        )
        assert improved.promoted is True
        assert improved.registered_version == 2

        loaded = reg.load_active_model_bundle("aqi")
        assert loaded is not None
        assert loaded.version == 2
        assert loaded.validation_metrics["val_rmse"] == 12.4
        assert "aqi" in loaded.training_reference_stats
        assert len(loaded.forecaster.predict(val_df)) == len(val_df)

    # Secret redaction when Registry connection fails (Rule 3).
    hw_secret = "HwModelRegSecret_99887766"
    monkeypatch.setattr(
        "hopsworks.login",
        lambda **kw: (_ for _ in ()).throw(RuntimeError(f"Auth error key={hw_secret}")),
    )
    failing_reg = HopsworksModelRegistryClient(
        Settings(hopsworks_api_key=SecretStr(hw_secret))
    )
    with pytest.raises(ModelRegistryError) as exc_info:
        failing_reg.connect()
    assert hw_secret not in str(exc_info.value)


# =============================================================================
# 6. END-TO-END TRAINING PIPELINE + SHAP EXPLANATIONS & PLOTLY CHARTS (R5, R9, R10)
# =============================================================================
def test_end_to_end_training_pipeline_and_shap_visualizations() -> None:
    full_df = _build_synthetic_engineered_dataset(hours=150)

    with tempfile.TemporaryDirectory() as tmp_root:
        fake_proj = _FakeFullHopsworksProject(Path(tmp_root))
        settings = Settings()
        fs_client = HopsworksFeatureStoreClient(settings, project=fake_proj)
        reg_client = HopsworksModelRegistryClient(settings, project=fake_proj)
        fs_client.upsert_hourly_features(full_df)

        summary = run_training_pipeline(
            settings,
            store_client=fs_client,
            registry_client=reg_client,
            metrics_to_train=TARGET_COLUMNS,
            embargo_hours=12,
            lstm_epochs=6,
        )

        assert set(summary.outcomes.keys()) == set(TARGET_COLUMNS)
        for metric, out in summary.outcomes.items():
            assert out.best_family in MODEL_FAMILIES
            assert set(out.candidate_metrics.keys()) == {"naive_24h", *MODEL_FAMILIES}
            assert out.shap_summary["metric_name"] == metric
            assert len(out.shap_summary["global_mean_abs_shap"]) > 0  # type: ignore[arg-type]

            fig_global = build_global_shap_bar_figure(out.shap_summary)
            fig_local = build_local_shap_waterfall_figure(out.shap_summary)
            assert isinstance(fig_global, go.Figure)
            assert isinstance(fig_local, go.Figure)

        # Empty-safe Plotly SHAP fallbacks (Rule 5).
        assert isinstance(build_global_shap_bar_figure(None), go.Figure)
        assert isinstance(build_local_shap_waterfall_figure({}), go.Figure)
