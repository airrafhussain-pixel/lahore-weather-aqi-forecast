"""Hopsworks Model Registry client with conditional validation-based promotion (R5, Rule 3, Rule 5)."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import hopsworks
import joblib
import numpy as np
import pandas as pd

from src.config import UTC_TZ, Settings
from src.security.redaction import redact_exception, redact_text
from src.training.metrics import EvaluationMetrics
from src.training.models import BaseMetricForecaster


class ModelRegistryError(RuntimeError):
    """Sanitized exception raised on Hopsworks Model Registry failures."""

    def __init__(self, message: str, *, extra_secrets: tuple[str, ...] = ()) -> None:
        super().__init__(redact_text(message, extra_secrets=extra_secrets))


def model_registry_name(metric_name: str) -> str:
    """Return canonical Hopsworks Model Registry identifier for `metric_name`."""
    return f"lahore_{metric_name}_forecaster"


def compute_training_reference_stats(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    *,
    num_bins: int = 10,
    sketch_size: int = 200,
) -> dict[str, Any]:
    """Summarize training feature distributions for PSI and KS data-drift checks (R6)."""
    stats: dict[str, Any] = {}
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    sketch_q = np.linspace(0.0, 1.0, min(sketch_size, max(len(train_df), 2)))

    for col in feature_columns:
        if col not in train_df.columns:
            continue
        vals = pd.to_numeric(train_df[col], errors="coerce").dropna().to_numpy(dtype="float64")
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        raw_edges = np.quantile(vals, quantiles)
        unique_edges = np.unique(raw_edges)
        if unique_edges.size >= 2:
            counts, edges = np.histogram(vals, bins=unique_edges)
            proportions = (counts / max(vals.size, 1)).tolist()
            edge_list = edges.tolist()
        else:
            edge_list = [float(vals[0]) - 1e-6, float(vals[0]) + 1e-6]
            proportions = [1.0]

        sketch = np.quantile(vals, sketch_q).tolist()
        stats[col] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals)), 6),
            "min": round(float(np.min(vals)), 6),
            "max": round(float(np.max(vals)), 6),
            "bin_edges": [round(float(e), 6) for e in edge_list],
            "bin_proportions": [round(float(p), 6) for p in proportions],
            "quantile_sketch": [round(float(q), 6) for q in sketch],
        }
    return stats


@dataclass(frozen=True)
class RegisteredModelBundle:
    """Loaded production forecaster and companion metadata from Hopsworks Model Registry."""

    metric_name: str
    registry_name: str
    version: int
    model_family: str
    forecaster: BaseMetricForecaster
    validation_metrics: dict[str, float]
    naive_baseline_metrics: dict[str, float]
    all_candidate_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    training_reference_stats: dict[str, Any] = field(default_factory=dict)
    shap_summary: dict[str, Any] = field(default_factory=dict)
    trained_at_utc: str = ""


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of evaluating whether a newly trained candidate replaces the active model (R5)."""

    metric_name: str
    promoted: bool
    reason: str
    candidate_family: str
    candidate_val_rmse: float
    naive_val_rmse: float
    beats_naive_baseline: bool
    previous_best_val_rmse: float | None = None
    registered_version: int | None = None


class HopsworksModelRegistryClient:
    """Serverless Hopsworks Model Registry wrapper enforcing strictly-better validation promotion."""

    def __init__(
        self,
        settings: Settings,
        *,
        project: Any | None = None,
    ) -> None:
        self._settings = settings
        self._project = project
        self._mr: Any | None = None

    @property
    def _secrets(self) -> tuple[str, ...]:
        hw_key = self._settings.hopsworks_api_key.get_secret_value()
        return (hw_key,) if hw_key else ()

    def connect(self) -> Any:
        """Connect lazily to Hopsworks and return the ModelRegistry handle."""
        if self._mr is not None:
            return self._mr

        if self._project is None:
            api_key = self._settings.hopsworks_api_key.get_secret_value().strip()
            if not api_key:
                raise ModelRegistryError("HOPSWORKS_API_KEY is missing or empty.")
            project_name = self._settings.hopsworks_project_name.strip() or None
            host = self._settings.hopsworks_host.strip() or None
            try:
                self._project = hopsworks.login(
                    host=host,
                    project=project_name,
                    api_key_value=api_key,
                    engine="python",
                )
            except Exception as exc:  # noqa: BLE001
                raise ModelRegistryError(
                    f"Hopsworks login failed: {redact_exception(exc, extra_secrets=self._secrets)}",
                    extra_secrets=self._secrets,
                ) from None

        try:
            self._mr = self._project.get_model_registry()
            return self._mr
        except Exception as exc:  # noqa: BLE001
            raise ModelRegistryError(
                f"Failed to acquire Hopsworks Model Registry: "
                f"{redact_exception(exc, extra_secrets=self._secrets)}",
                extra_secrets=self._secrets,
            ) from None

    def _get_best_registered_model(self, reg_name: str) -> Any | None:
        mr = self.connect()
        try:
            return mr.get_best_model(name=reg_name, metric="val_rmse", direction="min")
        except Exception as exc:  # noqa: BLE001
            msg = redact_exception(exc, extra_secrets=self._secrets)
            if any(
                tok in msg.lower()
                for tok in ("not found", "does not exist", "no model", "404")
            ):
                return None
            raise ModelRegistryError(
                f"Failed querying best model {reg_name!r}: {msg}",
                extra_secrets=self._secrets,
            ) from None

    def get_current_best_rmse(self, metric_name: str) -> tuple[float | None, int | None]:
        """Return `(val_rmse, version)` for the currently active best model, or `(None, None)`."""
        reg_name = model_registry_name(metric_name)
        best = self._get_best_registered_model(reg_name)
        if best is None:
            return None, None
        metrics_map = getattr(best, "training_metrics", None) or {}
        raw_rmse = metrics_map.get("val_rmse")
        version = getattr(best, "version", None)
        return (
            (float(raw_rmse) if raw_rmse is not None else None),
            (int(version) if version is not None else None),
        )

    def register_if_better(
        self,
        *,
        metric_name: str,
        forecaster: BaseMetricForecaster,
        val_metrics: EvaluationMetrics,
        naive_metrics: EvaluationMetrics,
        all_candidate_metrics: dict[str, dict[str, float]],
        training_reference_stats: dict[str, Any],
        shap_summary: dict[str, Any],
        require_beat_naive_baseline: bool = True,
    ) -> PromotionDecision:
        """Promote `forecaster` to Hopsworks Model Registry ONLY if it improves validation RMSE (R5)."""
        cand_rmse = float(val_metrics.rmse)
        naive_rmse = float(naive_metrics.rmse)
        # Allow tiny tie tolerance (`<= naive_rmse + 1e-9`) on completely constant series (e.g. 0 rain).
        beats_naive = cand_rmse <= (naive_rmse + 1e-9)

        prev_rmse, prev_ver = self.get_current_best_rmse(metric_name)

        if require_beat_naive_baseline and not beats_naive:
            return PromotionDecision(
                metric_name=metric_name,
                promoted=False,
                reason=(
                    f"Candidate {forecaster.family_name} val_rmse ({cand_rmse:.4f}) is worse "
                    f"than 24h naive baseline ({naive_rmse:.4f}); keeping current registry state."
                ),
                candidate_family=forecaster.family_name,
                candidate_val_rmse=cand_rmse,
                naive_val_rmse=naive_rmse,
                beats_naive_baseline=False,
                previous_best_val_rmse=prev_rmse,
                registered_version=prev_ver,
            )

        if prev_rmse is not None and cand_rmse >= (prev_rmse - 1e-9):
            return PromotionDecision(
                metric_name=metric_name,
                promoted=False,
                reason=(
                    f"Candidate {forecaster.family_name} val_rmse ({cand_rmse:.4f}) did not "
                    f"beat active registered model v{prev_ver} ({prev_rmse:.4f})."
                ),
                candidate_family=forecaster.family_name,
                candidate_val_rmse=cand_rmse,
                naive_val_rmse=naive_rmse,
                beats_naive_baseline=beats_naive,
                previous_best_val_rmse=prev_rmse,
                registered_version=prev_ver,
            )

        mr = self.connect()
        reg_name = model_registry_name(metric_name)
        trained_at = datetime.now(tz=UTC_TZ).isoformat()
        metrics_payload = {
            **val_metrics.to_dict(),
            "naive_val_rmse": round(naive_rmse, 6),
            "naive_val_mae": round(float(naive_metrics.mae), 6),
            "naive_val_r2": round(float(naive_metrics.r2), 6),
        }
        metadata_doc = {
            "metric_name": metric_name,
            "registry_name": reg_name,
            "model_family": forecaster.family_name,
            "trained_at_utc": trained_at,
            "validation_metrics": val_metrics.to_dict(),
            "naive_baseline_metrics": naive_metrics.to_dict(),
            "all_candidate_metrics": all_candidate_metrics,
        }

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                joblib.dump(forecaster, tmp_path / "model_bundle.joblib")
                (tmp_path / "metadata.json").write_text(
                    json.dumps(metadata_doc, indent=2), encoding="utf-8"
                )
                (tmp_path / "training_reference_stats.json").write_text(
                    json.dumps(training_reference_stats), encoding="utf-8"
                )
                (tmp_path / "shap_summary.json").write_text(
                    json.dumps(shap_summary, indent=2), encoding="utf-8"
                )

                hw_model = mr.python.create_model(
                    name=reg_name,
                    metrics=metrics_payload,
                    description=(
                        f"Lahore +24h {metric_name} forecaster ({forecaster.family_name})"
                    ),
                )
                saved = hw_model.save(str(tmp_path))
                new_ver = getattr(saved, "version", None) or getattr(
                    hw_model, "version", 1
                )
        except Exception as exc:  # noqa: BLE001
            raise ModelRegistryError(
                f"Failed saving model {reg_name!r} to Hopsworks Model Registry: "
                f"{redact_exception(exc, extra_secrets=self._secrets)}",
                extra_secrets=self._secrets,
            ) from None

        reason = (
            f"Initial model registered ({forecaster.family_name}, val_rmse={cand_rmse:.4f})."
            if prev_rmse is None
            else (
                f"Promoted {forecaster.family_name} (val_rmse={cand_rmse:.4f} < "
                f"previous {prev_rmse:.4f})."
            )
        )
        return PromotionDecision(
            metric_name=metric_name,
            promoted=True,
            reason=reason,
            candidate_family=forecaster.family_name,
            candidate_val_rmse=cand_rmse,
            naive_val_rmse=naive_rmse,
            beats_naive_baseline=beats_naive,
            previous_best_val_rmse=prev_rmse,
            registered_version=int(new_ver),
        )

    def load_active_model_bundle(self, metric_name: str) -> RegisteredModelBundle | None:
        """Download and deserialize the active best model bundle for `metric_name`."""
        reg_name = model_registry_name(metric_name)
        best = self._get_best_registered_model(reg_name)
        if best is None:
            return None

        try:
            local_dir = Path(best.download())
            forecaster: BaseMetricForecaster = joblib.load(
                local_dir / "model_bundle.joblib"
            )
            meta = json.loads(
                (local_dir / "metadata.json").read_text(encoding="utf-8")
            )
            ref_stats_path = local_dir / "training_reference_stats.json"
            ref_stats = (
                json.loads(ref_stats_path.read_text(encoding="utf-8"))
                if ref_stats_path.exists()
                else {}
            )
            shap_path = local_dir / "shap_summary.json"
            shap_summary = (
                json.loads(shap_path.read_text(encoding="utf-8"))
                if shap_path.exists()
                else {}
            )
            ver = int(getattr(best, "version", 1))
            return RegisteredModelBundle(
                metric_name=metric_name,
                registry_name=reg_name,
                version=ver,
                model_family=str(meta.get("model_family", forecaster.family_name)),
                forecaster=forecaster,
                validation_metrics=dict(meta.get("validation_metrics", {})),
                naive_baseline_metrics=dict(meta.get("naive_baseline_metrics", {})),
                all_candidate_metrics=dict(meta.get("all_candidate_metrics", {})),
                training_reference_stats=ref_stats,
                shap_summary=shap_summary,
                trained_at_utc=str(meta.get("trained_at_utc", "")),
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelRegistryError(
                f"Failed loading registered model bundle for {reg_name!r}: "
                f"{redact_exception(exc, extra_secrets=self._secrets)}",
                extra_secrets=self._secrets,
            ) from None
