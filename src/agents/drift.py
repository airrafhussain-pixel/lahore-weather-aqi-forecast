"""Data drift (PSI + KS) and model drift (realized RMSE ratio) detector with 24h cooldown (R6, R7, R8)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
from scipy import stats

from src.config import TARGET_COLUMNS, Settings, ensure_utc, get_metric_spec
from src.security.redaction import redact_exception, redact_text
from src.training.metrics import compute_regression_metrics
from src.training.registry import RegisteredModelBundle

DATA_DRIFT_WARN_PSI: float = 0.20
DATA_DRIFT_RETRAIN_PSI: float = 0.25
DATA_DRIFT_KS_ALPHA: float = 0.01
MIN_DATA_DRIFT_LIVE_ROWS: int = 12

MODEL_DRIFT_WARN_RATIO: float = 1.25
MODEL_DRIFT_RETRAIN_RATIO: float = 1.50
MIN_MODEL_DRIFT_MATCHED_HOURS: int = 6
MIN_VAL_RMSE_DENOMINATOR: float = 0.05

RETRAIN_COOLDOWN_HOURS: float = 24.0
_PSI_EPSILON: float = 1e-4


@dataclass(frozen=True)
class DriftEvaluationSummary:
    """Outcome of running both data-drift and model-drift checks across all metrics."""

    drift_log_rows: list[dict[str, Any]]
    breached_metrics: list[str]
    retrain_triggered: bool
    cooldown_skipped: bool
    team_alert_message: str
    updated_last_retrain_utc: str
    dispatch_error: str | None = None


def compute_psi(
    expected_proportions: list[float],
    bin_edges: list[float],
    live_values: np.ndarray,
) -> float:
    """Compute Population Stability Index (PSI) between training bins and live feature values."""
    live = np.asarray(live_values, dtype="float64")
    live = live[np.isfinite(live)]
    if live.size == 0 or len(bin_edges) < 2 or not expected_proportions:
        return 0.0

    edges = np.asarray(bin_edges, dtype="float64").copy()
    # Expand outer edges to (-inf, +inf) so extreme live shifted values are captured in tail bins!
    edges[0] = -np.inf
    edges[-1] = np.inf

    counts, _ = np.histogram(live, bins=edges)
    actual_props = counts / float(live.size)
    exp_props = np.asarray(expected_proportions, dtype="float64")
    if exp_props.size != actual_props.size:
        return 0.0

    exp_safe = np.clip(exp_props, _PSI_EPSILON, 1.0)
    act_safe = np.clip(actual_props, _PSI_EPSILON, 1.0)
    psi = float(np.sum((act_safe - exp_safe) * np.log(act_safe / exp_safe)))
    return round(max(0.0, psi), 6)


def dispatch_github_retraining_workflow(
    settings: Settings,
    reason: str,
    *,
    session: requests.Session | None = None,
) -> tuple[bool, str]:
    """Trigger GitHub Actions `repository_dispatch` (`event_type='drift-retrain'`) safely (R6, R8)."""
    pat = settings.github_pat.get_secret_value().strip()
    repo = settings.github_repo.strip()
    if not pat or not repo:
        return (
            False,
            "GITHUB_PAT or GITHUB_REPO not configured; logged retraining request without remote dispatch.",
        )

    url = f"https://api.github.com/repos/{repo}/dispatches"
    http = session if session is not None else requests.Session()
    close_after = session is None
    try:
        resp = http.post(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {pat}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            json={
                "event_type": "drift-retrain",
                "client_payload": {"reason": redact_text(reason, extra_secrets=(pat,))[:300]},
            },
            timeout=15.0,
        )
        if 200 <= resp.status_code < 300:
            return True, f"Dispatched drift-retrain to {repo} (HTTP {resp.status_code})."
        snippet = redact_text((resp.text or "")[:180], extra_secrets=(pat,))
        return False, f"GitHub dispatch returned HTTP {resp.status_code}: {snippet}"
    except Exception as exc:  # noqa: BLE001
        return False, redact_exception(exc, extra_secrets=(pat,))
    finally:
        if close_after:
            http.close()


def _candidate_drift_features_for_metric(metric: str) -> tuple[str, ...]:
    if metric == "wind_dir_deg":
        return ("wind_dir_sin", "wind_dir_cos", "wind_u", "wind_v")
    return (metric, f"{metric}_roll_mean_24h", f"{metric}_lag_24h")


def evaluate_drift_and_maybe_retrain(
    *,
    run_id: str,
    checked_at_utc: datetime,
    settings: Settings,
    live_features_df: pd.DataFrame,
    forecast_ledger_df: pd.DataFrame,
    model_bundles: dict[str, RegisteredModelBundle | None],
    last_retrain_triggered_utc: str = "",
    retrain_trigger_fn: Callable[[str], tuple[bool, str]] | None = None,
) -> DriftEvaluationSummary:
    """Check data drift (PSI + KS) and model drift (RMSE ratio) for all metrics (R6, R7)."""
    checked_dt = ensure_utc(checked_at_utc)
    live_window = (
        live_features_df.tail(72).copy()
        if not live_features_df.empty
        else pd.DataFrame()
    )

    pending_events: list[dict[str, Any]] = []
    breached_descriptions: list[str] = []
    breached_metrics: list[str] = []

    for metric in TARGET_COLUMNS:
        bundle = model_bundles.get(metric)
        spec = get_metric_spec(metric)

        # ---------------------------------------------------------------------
        # A. DATA DRIFT (LIVE FEATURES VS TRAINING REFERENCE STATS)
        # ---------------------------------------------------------------------
        ref_stats = bundle.training_reference_stats if bundle is not None else {}
        monitored_feats = [
            f for f in _candidate_drift_features_for_metric(metric) if f in ref_stats and f in live_window.columns
        ]

        if not monitored_feats or len(live_window) < MIN_DATA_DRIFT_LIVE_ROWS:
            pending_events.append(
                {
                    "drift_id": f"{run_id}__data__{metric}",
                    "run_id": run_id,
                    "checked_at_utc": checked_dt,
                    "metric_name": metric,
                    "drift_type": "data",
                    "feature_or_target": metric,
                    "score": 0.0,
                    "threshold": DATA_DRIFT_RETRAIN_PSI,
                    "breached": False,
                    "status_base": "insufficient_history",
                    "details": (
                        f"Need >= {MIN_DATA_DRIFT_LIVE_ROWS} live rows and registered reference stats "
                        f"(have rows={len(live_window)}, ref_features={len(monitored_feats)})."
                    ),
                }
            )
        else:
            worst_feat = monitored_feats[0]
            worst_psi = -1.0
            worst_ks_p = 1.0
            worst_ks_stat = 0.0

            for feat in monitored_feats:
                f_info = ref_stats[feat]
                live_vals = (
                    pd.to_numeric(live_window[feat], errors="coerce")
                    .dropna()
                    .to_numpy(dtype="float64")
                )
                if live_vals.size < MIN_DATA_DRIFT_LIVE_ROWS:
                    continue
                psi_val = compute_psi(
                    f_info.get("bin_proportions", []),
                    f_info.get("bin_edges", []),
                    live_vals,
                )
                sketch = np.asarray(f_info.get("quantile_sketch", []), dtype="float64")
                if sketch.size >= 5:
                    ks_res = stats.ks_2samp(sketch, live_vals)
                    ks_stat = float(ks_res.statistic)
                    ks_p = float(ks_res.pvalue)
                else:
                    ks_stat, ks_p = 0.0, 1.0

                if psi_val > worst_psi:
                    worst_psi = psi_val
                    worst_feat = feat
                    worst_ks_p = ks_p
                    worst_ks_stat = ks_stat

            worst_psi = max(0.0, worst_psi)
            is_data_breach = (
                worst_psi >= DATA_DRIFT_RETRAIN_PSI and worst_ks_p < DATA_DRIFT_KS_ALPHA
            )
            status_base = (
                "breach"
                if is_data_breach
                else ("warn" if worst_psi >= DATA_DRIFT_WARN_PSI else "ok")
            )
            if is_data_breach:
                breached_metrics.append(metric)
                breached_descriptions.append(
                    f"data_drift({metric}/{worst_feat}: PSI={worst_psi:.3f}, KS_p={worst_ks_p:.4g})"
                )

            pending_events.append(
                {
                    "drift_id": f"{run_id}__data__{metric}",
                    "run_id": run_id,
                    "checked_at_utc": checked_dt,
                    "metric_name": metric,
                    "drift_type": "data",
                    "feature_or_target": worst_feat,
                    "score": round(worst_psi, 4),
                    "threshold": DATA_DRIFT_RETRAIN_PSI,
                    "breached": is_data_breach,
                    "status_base": status_base,
                    "details": (
                        f"feature={worst_feat} PSI={worst_psi:.4f} "
                        f"KS_stat={worst_ks_stat:.4f} KS_p={worst_ks_p:.4g}"
                    ),
                }
            )

        # ---------------------------------------------------------------------
        # B. MODEL DRIFT (REALIZED RECENT FORECAST RMSE VS VALIDATION RMSE)
        # ---------------------------------------------------------------------
        val_rmse = (
            float(bundle.validation_metrics.get("val_rmse", 0.0))
            if bundle is not None
            else 0.0
        )
        matched_count = 0
        realized_rmse = 0.0

        if (
            bundle is not None
            and not forecast_ledger_df.empty
            and not live_features_df.empty
            and metric in live_features_df.columns
            and "target_timestamp_utc" in forecast_ledger_df.columns
        ):
            m_ledger = forecast_ledger_df.loc[
                forecast_ledger_df["metric_name"] == metric,
                ["target_timestamp_utc", "forecast_value"],
            ].copy()
            if not m_ledger.empty:
                m_ledger["target_timestamp_utc"] = pd.to_datetime(
                    m_ledger["target_timestamp_utc"], utc=True
                )
                # Keep most recent forecast made for each target timestamp.
                m_ledger = m_ledger.drop_duplicates(
                    subset=["target_timestamp_utc"], keep="last"
                )

                actuals_df = live_features_df[["timestamp_utc", metric]].copy()
                actuals_df["timestamp_utc"] = pd.to_datetime(
                    actuals_df["timestamp_utc"], utc=True
                )
                actuals_df = actuals_df.rename(
                    columns={"timestamp_utc": "target_timestamp_utc", metric: "actual_val"}
                )

                joined = m_ledger.merge(
                    actuals_df, on="target_timestamp_utc", how="inner"
                ).dropna(subset=["forecast_value", "actual_val"])
                joined = joined.sort_values("target_timestamp_utc").tail(48)
                matched_count = len(joined)
                if matched_count >= MIN_MODEL_DRIFT_MATCHED_HOURS:
                    ev = compute_regression_metrics(
                        joined["actual_val"].to_numpy(dtype="float64"),
                        joined["forecast_value"].to_numpy(dtype="float64"),
                        circular=spec.circular,
                    )
                    realized_rmse = ev.rmse

        if bundle is None or matched_count < MIN_MODEL_DRIFT_MATCHED_HOURS:
            pending_events.append(
                {
                    "drift_id": f"{run_id}__model__{metric}",
                    "run_id": run_id,
                    "checked_at_utc": checked_dt,
                    "metric_name": metric,
                    "drift_type": "model",
                    "feature_or_target": metric,
                    "score": 0.0,
                    "threshold": MODEL_DRIFT_RETRAIN_RATIO,
                    "breached": False,
                    "status_base": "insufficient_history",
                    "details": (
                        f"Need registered model and >= {MIN_MODEL_DRIFT_MATCHED_HOURS} realized "
                        f"forecast-vs-actual pairs (have {matched_count})."
                    ),
                }
            )
        else:
            denom = max(val_rmse, MIN_VAL_RMSE_DENOMINATOR)
            ratio = round(realized_rmse / denom, 4)
            is_model_breach = ratio >= MODEL_DRIFT_RETRAIN_RATIO
            status_base = (
                "breach"
                if is_model_breach
                else ("warn" if ratio >= MODEL_DRIFT_WARN_RATIO else "ok")
            )
            if is_model_breach:
                if metric not in breached_metrics:
                    breached_metrics.append(metric)
                breached_descriptions.append(
                    f"model_drift({metric}: realized_rmse={realized_rmse:.3f}, "
                    f"val_rmse={val_rmse:.3f}, ratio={ratio:.2f})"
                )

            pending_events.append(
                {
                    "drift_id": f"{run_id}__model__{metric}",
                    "run_id": run_id,
                    "checked_at_utc": checked_dt,
                    "metric_name": metric,
                    "drift_type": "model",
                    "feature_or_target": metric,
                    "score": ratio,
                    "threshold": MODEL_DRIFT_RETRAIN_RATIO,
                    "breached": is_model_breach,
                    "status_base": status_base,
                    "details": (
                        f"realized_rmse={realized_rmse:.4f} vs val_rmse={val_rmse:.4f} "
                        f"over {matched_count} matched hours (ratio={ratio:.4f})"
                    ),
                }
            )

    # -------------------------------------------------------------------------
    # C. COOLDOWN GATE & RETRAINING TRIGGER DISPATCH (Rule 5)
    # -------------------------------------------------------------------------
    in_cooldown = False
    if last_retrain_triggered_utc:
        try:
            prev_trigger_dt = ensure_utc(last_retrain_triggered_utc)
            if (checked_dt - prev_trigger_dt) < timedelta(hours=RETRAIN_COOLDOWN_HOURS):
                in_cooldown = True
        except ValueError:
            in_cooldown = False

    retrain_triggered = False
    cooldown_skipped = False
    updated_retrain_utc = last_retrain_triggered_utc
    dispatch_error: str | None = None

    if not breached_descriptions:
        team_msg = "No actionable data or model drift detected across all 8 Lahore series."
    elif in_cooldown:
        cooldown_skipped = True
        team_msg = (
            f"DRIFT ALERT (cooldown active since {last_retrain_triggered_utc}): "
            f"{'; '.join(breached_descriptions)}. Skipped duplicate retraining trigger."
        )
    else:
        reason_str = f"Lahore drift threshold crossed: {'; '.join(breached_descriptions)}"
        trigger_callable = (
            retrain_trigger_fn
            if retrain_trigger_fn is not None
            else lambda r: dispatch_github_retraining_workflow(settings, r)
        )
        dispatched_ok, dispatch_note = trigger_callable(reason_str)
        retrain_triggered = True
        updated_retrain_utc = checked_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        if not dispatched_ok and retrain_trigger_fn is None:
            dispatch_error = dispatch_note
        team_msg = f"DRIFT ALERT — RETRAINING TRIGGERED: {reason_str} ({dispatch_note})"

    final_drift_rows: list[dict[str, Any]] = []
    for ev in pending_events:
        if ev["breached"]:
            action = "cooldown_skipped" if cooldown_skipped else "retrain_triggered"
        else:
            action = str(ev["status_base"])
        final_drift_rows.append(
            {
                "drift_id": ev["drift_id"],
                "run_id": ev["run_id"],
                "checked_at_utc": ev["checked_at_utc"],
                "metric_name": ev["metric_name"],
                "drift_type": ev["drift_type"],
                "feature_or_target": ev["feature_or_target"],
                "score": ev["score"],
                "threshold": ev["threshold"],
                "action_taken": action,
                "details": ev["details"],
            }
        )

    return DriftEvaluationSummary(
        drift_log_rows=final_drift_rows,
        breached_metrics=breached_metrics,
        retrain_triggered=retrain_triggered,
        cooldown_skipped=cooldown_skipped,
        team_alert_message=team_msg,
        updated_last_retrain_utc=updated_retrain_utc,
        dispatch_error=dispatch_error,
    )
