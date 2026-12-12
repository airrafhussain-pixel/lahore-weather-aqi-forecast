"""Single 4-node LangGraph agentic reasoning graph sharing state via Forecast Ledger (R6, R7)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Literal, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents.drift import evaluate_drift_and_maybe_retrain
from src.agents.hazard_rules import HazardEvent, evaluate_24h_forecast_hazards
from src.agents.ledger_and_logs import HopsworksLogStore, SharedLedgerState
from src.agents.llm_client import GroqReasoningClient, summarize_24h_forecasts
from src.config import (
    FORECAST_HORIZON_HOURS,
    TARGET_COLUMNS,
    UTC_TZ,
    Settings,
    clip_metric_value,
    ensure_utc,
    floor_to_utc_hour,
)
from src.feature_store.hopsworks_client import HopsworksFeatureStoreClient
from src.training.registry import HopsworksModelRegistryClient, RegisteredModelBundle


class AgentGraphState(TypedDict):
    """Shared state dictionary passed across the 4 nodes of the LangGraph workflow."""

    run_id: str
    origin_utc: datetime
    force_daily_report: bool
    prev_shared_state: SharedLedgerState

    # Populated by Forecast Agent
    forecast_rows: list[dict[str, Any]]
    forecast_summary: dict[str, Any]
    model_bundles: dict[str, RegisteredModelBundle | None]

    # Populated by Alert Agent
    hazards: list[HazardEvent]
    alert_fingerprint: str
    is_new_alert: bool
    audience_alerts: dict[str, str]

    # Populated by Weather Report Agent (or carried forward from Ledger state)
    weather_report: str
    report_regenerated: bool
    last_report_generated_utc: str

    # Populated by Drift Agent
    breached_drift_metrics: list[str]
    retrain_triggered: bool
    cooldown_skipped: bool
    team_drift_alert: str
    last_retrain_triggered_utc: str

    # Telemetry buffers flushed to Hopsworks Feature Store (R7)
    agent_call_logs: list[dict[str, Any]]
    failure_logs: list[dict[str, Any]]
    drift_logs: list[dict[str, Any]]


@dataclass(frozen=True)
class AgentCycleResult:
    """Structured return summary of one complete 4-node LangGraph execution."""

    run_id: str
    origin_utc: datetime
    forecast_count: int
    hazard_count: int
    is_new_alert: bool
    audience_alerts: dict[str, str]
    weather_report: str
    report_regenerated: bool
    retrain_triggered: bool
    cooldown_skipped: bool
    breached_drift_metrics: list[str]
    used_llm_fallback_count: int


def _should_generate_report_from_age(
    last_report_utc_str: str, origin_utc: datetime
) -> bool:
    if not last_report_utc_str:
        return True
    try:
        prev_dt = ensure_utc(last_report_utc_str)
        return (origin_utc - prev_dt) >= timedelta(hours=24)
    except ValueError:
        return True


def build_langgraph_workflow(
    *,
    settings: Settings,
    all_features_df: pd.DataFrame,
    forecast_window_df: pd.DataFrame,
    existing_ledger_df: pd.DataFrame,
    registry_client: HopsworksModelRegistryClient,
    llm_client: GroqReasoningClient,
    retrain_trigger_fn: Callable[[str], tuple[bool, str]] | None = None,
) -> Any:
    """Compile the single 4-node LangGraph `StateGraph` (`forecast` -> `alert` -> `report`? -> `drift`)."""

    # -------------------------------------------------------------------------
    # NODE 1: FORECAST AGENT (Hourly after ingestion)
    # -------------------------------------------------------------------------
    def forecast_agent_node(state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        origin_dt = state["origin_utc"]
        call_logs = list(state["agent_call_logs"])
        failure_logs = list(state["failure_logs"])

        inf_df = (
            forecast_window_df.tail(FORECAST_HORIZON_HOURS).copy()
            if not forecast_window_df.empty
            else all_features_df.tail(FORECAST_HORIZON_HOURS).copy()
        )
        if inf_df.empty:
            raise ValueError(
                "Forecast Agent received empty feature table; run ingestion/feature pipeline first."
            )

        inf_df["timestamp_utc"] = pd.to_datetime(inf_df["timestamp_utc"], utc=True)
        inf_df = inf_df.sort_values("timestamp_utc", kind="mergesort").reset_index(
            drop=True
        )

        forecast_rows: list[dict[str, Any]] = []
        bundles: dict[str, RegisteredModelBundle | None] = {}
        fallback_metrics: list[str] = []

        for metric in TARGET_COLUMNS:
            bundle: RegisteredModelBundle | None = None
            try:
                bundle = registry_client.load_active_model_bundle(metric)
            except Exception as exc:  # noqa: BLE001
                failure_logs.append(
                    {
                        "failure_id": f"{run_id}__forecast_reg__{metric}",
                        "run_id": run_id,
                        "failed_at_utc": origin_dt,
                        "agent_name": "forecast_agent",
                        "error_type": type(exc).__name__,
                        "sanitized_error": str(exc),
                        "prompt_snippet": f"load_active_model_bundle({metric})",
                        "fallback_action": "naive_24h_persistence_fallback",
                    }
                )

            bundles[metric] = bundle
            if bundle is not None:
                preds = bundle.forecaster.predict(inf_df)
                fam = bundle.model_family
                ver = bundle.version
            else:
                # Cold-start persistence fallback before first daily training run completes.
                fallback_metrics.append(metric)
                raw_vals = pd.to_numeric(inf_df[metric], errors="coerce").fillna(0.0)
                preds = [clip_metric_value(metric, float(v)) for v in raw_vals]
                fam = "naive_24h_fallback"
                ver = 0

            for idx, row in inf_df.iterrows():
                row_ts = ensure_utc(row["timestamp_utc"].to_pydatetime())
                target_ts = row_ts + timedelta(hours=FORECAST_HORIZON_HOURS)
                horizon = max(
                    1,
                    int(round((target_ts - origin_dt).total_seconds() / 3600.0)),
                )
                forecast_rows.append(
                    {
                        "run_id": run_id,
                        "forecast_origin_utc": origin_dt,
                        "target_timestamp_utc": target_ts,
                        "horizon_hours": horizon,
                        "metric_name": metric,
                        "forecast_value": clip_metric_value(metric, float(preds[idx])),
                        "model_family": fam,
                        "model_version": ver,
                    }
                )

        summary = summarize_24h_forecasts(forecast_rows)
        call_logs.append(
            {
                "call_id": f"{run_id}__forecast_decision",
                "run_id": run_id,
                "logged_at_utc": origin_dt,
                "agent_name": "forecast_agent",
                "call_type": "agent_decision",
                "prompt": f"Forecast {len(TARGET_COLUMNS)} series across {len(inf_df)} newest hours.",
                "response": f"Generated {len(forecast_rows)} forecast rows.",
                "latency_ms": 0.0,
                "status": "decision_logged",
                "used_fallback": 1 if fallback_metrics else 0,
                "decision_summary": (
                    f"Produced {len(forecast_rows)} forecasts; "
                    f"registry_fallbacks={fallback_metrics or 'none'}."
                ),
            }
        )

        return {
            "forecast_rows": forecast_rows,
            "forecast_summary": summary,
            "model_bundles": bundles,
            "agent_call_logs": call_logs,
            "failure_logs": failure_logs,
        }

    # -------------------------------------------------------------------------
    # NODE 2: ALERT AGENT (Fixed threshold rules + 3 audiences + LLM/fallback)
    # -------------------------------------------------------------------------
    def alert_agent_node(state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        origin_dt = state["origin_utc"]
        prev_state = state["prev_shared_state"]
        call_logs = list(state["agent_call_logs"])
        failure_logs = list(state["failure_logs"])

        hazards, fingerprint = evaluate_24h_forecast_hazards(state["forecast_rows"])
        is_new_alert = bool(hazards) and (
            fingerprint != prev_state.last_alert_fingerprint
        )

        alerts_by_aud, _, call_entry, fail_entry = (
            llm_client.generate_alerts_with_fallback(
                run_id=run_id,
                logged_at_utc=origin_dt,
                hazards=hazards,
                forecast_summary=state["forecast_summary"],
            )
        )
        call_logs.append(call_entry)
        if fail_entry is not None:
            failure_logs.append(fail_entry)

        call_logs.append(
            {
                "call_id": f"{run_id}__alert_decision",
                "run_id": run_id,
                "logged_at_utc": origin_dt,
                "agent_name": "alert_agent",
                "call_type": "agent_decision",
                "prompt": f"prev_fingerprint={prev_state.last_alert_fingerprint}",
                "response": f"new_fingerprint={fingerprint}",
                "latency_ms": 0.0,
                "status": "decision_logged",
                "used_fallback": 0,
                "decision_summary": (
                    f"Evaluated 6 metric groups: hazards={len(hazards)}, "
                    f"is_new_alert={is_new_alert}."
                ),
            }
        )

        return {
            "hazards": hazards,
            "alert_fingerprint": fingerprint,
            "is_new_alert": is_new_alert,
            "audience_alerts": alerts_by_aud,
            "agent_call_logs": call_logs,
            "failure_logs": failure_logs,
        }

    # -------------------------------------------------------------------------
    # CONDITIONAL EDGE: DAILY OR NEW-ALERT REPORT ROUTING (R6)
    # -------------------------------------------------------------------------
    def route_after_alert_agent(
        state: AgentGraphState,
    ) -> Literal["weather_report_agent", "drift_agent"]:
        prev_state = state["prev_shared_state"]
        due_by_age = _should_generate_report_from_age(
            prev_state.last_report_generated_utc, state["origin_utc"]
        )
        if (
            state["force_daily_report"]
            or state["is_new_alert"]
            or due_by_age
            or not prev_state.latest_weather_report
        ):
            return "weather_report_agent"
        return "drift_agent"

    # -------------------------------------------------------------------------
    # NODE 3: WEATHER REPORT AGENT (Daily and after a new alert)
    # -------------------------------------------------------------------------
    def weather_report_agent_node(state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        origin_dt = state["origin_utc"]
        call_logs = list(state["agent_call_logs"])
        failure_logs = list(state["failure_logs"])

        report_txt, _, call_entry, fail_entry = (
            llm_client.generate_weather_report_with_fallback(
                run_id=run_id,
                logged_at_utc=origin_dt,
                forecast_summary=state["forecast_summary"],
                hazards=state["hazards"],
                audience_alerts=state["audience_alerts"],
            )
        )
        call_logs.append(call_entry)
        if fail_entry is not None:
            failure_logs.append(fail_entry)

        return {
            "weather_report": report_txt,
            "report_regenerated": True,
            "last_report_generated_utc": origin_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "agent_call_logs": call_logs,
            "failure_logs": failure_logs,
        }

    # -------------------------------------------------------------------------
    # NODE 4: DRIFT AGENT (Data drift PSI/KS + Model drift RMSE ratio + Cooldown)
    # -------------------------------------------------------------------------
    def drift_agent_node(state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        origin_dt = state["origin_utc"]
        prev_state = state["prev_shared_state"]
        call_logs = list(state["agent_call_logs"])
        failure_logs = list(state["failure_logs"])

        if not state["report_regenerated"]:
            call_logs.append(
                {
                    "call_id": f"{run_id}__report_skip_decision",
                    "run_id": run_id,
                    "logged_at_utc": origin_dt,
                    "agent_name": "weather_report_agent",
                    "call_type": "agent_decision",
                    "prompt": "Check daily / new-alert report schedule",
                    "response": "Reused existing report within 24h window (no new alert).",
                    "latency_ms": 0.0,
                    "status": "skipped",
                    "used_fallback": 0,
                    "decision_summary": "Skipped LLM report regeneration (no new alert & <24h old).",
                }
            )

        drift_summary = evaluate_drift_and_maybe_retrain(
            run_id=run_id,
            checked_at_utc=origin_dt,
            settings=settings,
            live_features_df=all_features_df,
            forecast_ledger_df=existing_ledger_df,
            model_bundles=state["model_bundles"],
            last_retrain_triggered_utc=prev_state.last_retrain_triggered_utc,
            retrain_trigger_fn=retrain_trigger_fn,
        )

        call_logs.append(
            {
                "call_id": f"{run_id}__drift_decision",
                "run_id": run_id,
                "logged_at_utc": origin_dt,
                "agent_name": "drift_agent",
                "call_type": "agent_decision",
                "prompt": f"Evaluated data & model drift across {len(TARGET_COLUMNS)} series.",
                "response": drift_summary.team_alert_message,
                "latency_ms": 0.0,
                "status": "decision_logged",
                "used_fallback": 0,
                "decision_summary": (
                    f"breached={drift_summary.breached_metrics} "
                    f"retrain_triggered={drift_summary.retrain_triggered} "
                    f"cooldown_skipped={drift_summary.cooldown_skipped}"
                ),
            }
        )

        if drift_summary.dispatch_error:
            failure_logs.append(
                {
                    "failure_id": f"{run_id}__drift_dispatch_fail",
                    "run_id": run_id,
                    "failed_at_utc": origin_dt,
                    "agent_name": "drift_agent",
                    "error_type": "RetrainDispatchWarning",
                    "sanitized_error": drift_summary.dispatch_error,
                    "prompt_snippet": "dispatch_github_retraining_workflow",
                    "fallback_action": "logged_drift_retrain_needed_in_feature_store",
                }
            )

        return {
            "breached_drift_metrics": drift_summary.breached_metrics,
            "retrain_triggered": drift_summary.retrain_triggered,
            "cooldown_skipped": drift_summary.cooldown_skipped,
            "team_drift_alert": drift_summary.team_alert_message,
            "last_retrain_triggered_utc": drift_summary.updated_last_retrain_utc,
            "drift_logs": drift_summary.drift_log_rows,
            "agent_call_logs": call_logs,
            "failure_logs": failure_logs,
        }

    graph = StateGraph(AgentGraphState)
    graph.add_node("forecast_agent", forecast_agent_node)
    graph.add_node("alert_agent", alert_agent_node)
    graph.add_node("weather_report_agent", weather_report_agent_node)
    graph.add_node("drift_agent", drift_agent_node)

    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_conditional_edges(
        "alert_agent",
        route_after_alert_agent,
        {
            "weather_report_agent": "weather_report_agent",
            "drift_agent": "drift_agent",
        },
    )
    graph.add_edge("weather_report_agent", "drift_agent")
    graph.add_edge("drift_agent", END)

    return graph.compile()


def run_agentic_forecast_cycle(
    settings: Settings | None = None,
    *,
    store_client: HopsworksFeatureStoreClient | None = None,
    registry_client: HopsworksModelRegistryClient | None = None,
    log_store: HopsworksLogStore | None = None,
    llm_client: GroqReasoningClient | None = None,
    retrain_trigger_fn: Callable[[str], tuple[bool, str]] | None = None,
    reference_utc: datetime | None = None,
    force_daily_report: bool = False,
) -> AgentCycleResult:
    """Execute the 4-node LangGraph workflow and persist all forecasts & logs in Hopsworks (R6, R7)."""
    cfg = settings if settings is not None else Settings.from_env()
    origin_dt = floor_to_utc_hour(
        ensure_utc(reference_utc)
        if reference_utc is not None
        else datetime.now(tz=UTC_TZ)
    )
    run_id = f"run_{origin_dt.strftime('%Y%m%dT%H%MZ')}_{uuid.uuid4().hex[:6]}"

    fs_client = (
        store_client
        if store_client is not None
        else HopsworksFeatureStoreClient(cfg)
    )
    reg_client = (
        registry_client
        if registry_client is not None
        else HopsworksModelRegistryClient(cfg)
    )
    logs = log_store if log_store is not None else HopsworksLogStore(cfg)
    llm = llm_client if llm_client is not None else GroqReasoningClient(cfg)

    all_features_df = fs_client.read_hourly_features()
    _, forecast_only_df = fs_client.read_training_and_inference_splits()
    existing_ledger_df = logs.read_forecast_ledger()
    prev_shared_state = logs.read_latest_shared_state()

    compiled_app = build_langgraph_workflow(
        settings=cfg,
        all_features_df=all_features_df,
        forecast_window_df=forecast_only_df,
        existing_ledger_df=existing_ledger_df,
        registry_client=reg_client,
        llm_client=llm,
        retrain_trigger_fn=retrain_trigger_fn,
    )

    initial_state: AgentGraphState = {
        "run_id": run_id,
        "origin_utc": origin_dt,
        "force_daily_report": force_daily_report,
        "prev_shared_state": prev_shared_state,
        "forecast_rows": [],
        "forecast_summary": {},
        "model_bundles": {},
        "hazards": [],
        "alert_fingerprint": prev_shared_state.last_alert_fingerprint,
        "is_new_alert": False,
        "audience_alerts": dict(prev_shared_state.latest_alerts_by_audience),
        "weather_report": prev_shared_state.latest_weather_report,
        "report_regenerated": False,
        "last_report_generated_utc": prev_shared_state.last_report_generated_utc,
        "breached_drift_metrics": [],
        "retrain_triggered": False,
        "cooldown_skipped": False,
        "team_drift_alert": "",
        "last_retrain_triggered_utc": prev_shared_state.last_retrain_triggered_utc,
        "agent_call_logs": [],
        "failure_logs": [],
        "drift_logs": [],
    }

    final_state: AgentGraphState = compiled_app.invoke(initial_state)

    new_shared_state = SharedLedgerState(
        last_alert_fingerprint=final_state["alert_fingerprint"],
        last_report_generated_utc=final_state["last_report_generated_utc"],
        latest_weather_report=final_state["weather_report"],
        latest_alerts_by_audience=final_state["audience_alerts"],
        last_retrain_triggered_utc=final_state["last_retrain_triggered_utc"],
    )

    logs.write_forecast_ledger(final_state["forecast_rows"], new_shared_state)
    logs.write_agent_call_logs(final_state["agent_call_logs"])
    logs.write_failure_logs(final_state["failure_logs"])
    logs.write_drift_logs(final_state["drift_logs"])

    fallback_count = sum(
        int(entry.get("used_fallback", 0))
        for entry in final_state["agent_call_logs"]
        if entry.get("call_type") == "llm_call"
    )

    return AgentCycleResult(
        run_id=run_id,
        origin_utc=origin_dt,
        forecast_count=len(final_state["forecast_rows"]),
        hazard_count=len(final_state["hazards"]),
        is_new_alert=final_state["is_new_alert"],
        audience_alerts=final_state["audience_alerts"],
        weather_report=final_state["weather_report"],
        report_regenerated=final_state["report_regenerated"],
        retrain_triggered=final_state["retrain_triggered"],
        cooldown_skipped=final_state["cooldown_skipped"],
        breached_drift_metrics=final_state["breached_drift_metrics"],
        used_llm_fallback_count=fallback_count,
    )
