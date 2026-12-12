"""End-to-end hourly orchestrator: live ingestion -> feature store -> 4-node LangGraph agents (R3, R6, R7, R8)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import requests

from src.agents.graph import AgentCycleResult, run_agentic_forecast_cycle
from src.agents.ledger_and_logs import HopsworksLogStore
from src.agents.llm_client import GroqReasoningClient
from src.config import Settings
from src.feature_store.hopsworks_client import HopsworksFeatureStoreClient
from src.pipelines.hourly_feature_pipeline import (
    HourlyPipelineSummary,
    run_hourly_feature_pipeline,
)
from src.training.registry import HopsworksModelRegistryClient


@dataclass(frozen=True)
class HourlyEndToEndSummary:
    """Combined outcome of hourly ingestion/features + LangGraph agentic reasoning."""

    ingestion: HourlyPipelineSummary
    agents: AgentCycleResult


def run_hourly_end_to_end(
    settings: Settings | None = None,
    *,
    store_client: HopsworksFeatureStoreClient | None = None,
    registry_client: HopsworksModelRegistryClient | None = None,
    log_store: HopsworksLogStore | None = None,
    llm_client: GroqReasoningClient | None = None,
    retrain_trigger_fn: Callable[[str], tuple[bool, str]] | None = None,
    session: requests.Session | None = None,
    reference_utc: datetime | None = None,
    force_daily_report: bool = False,
) -> HourlyEndToEndSummary:
    """Run hourly ingestion + causal feature engineering followed by the 4-node LangGraph graph."""
    cfg = settings if settings is not None else Settings.from_env()
    fs_client = (
        store_client
        if store_client is not None
        else HopsworksFeatureStoreClient(cfg)
    )

    ing_summary = run_hourly_feature_pipeline(
        cfg,
        store_client=fs_client,
        session=session,
        reference_utc=reference_utc,
    )
    agent_summary = run_agentic_forecast_cycle(
        cfg,
        store_client=fs_client,
        registry_client=registry_client,
        log_store=log_store,
        llm_client=llm_client,
        retrain_trigger_fn=retrain_trigger_fn,
        reference_utc=ing_summary.target_hour_utc,
        force_daily_report=force_daily_report,
    )
    return HourlyEndToEndSummary(ingestion=ing_summary, agents=agent_summary)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Lahore hourly ingestion, feature engineering, and 4-node LangGraph pipeline."
    )
    parser.add_argument(
        "--daily-report",
        action="store_true",
        help="Force regeneration of the daily news-style weather report.",
    )
    args = parser.parse_args()
    res = run_hourly_end_to_end(force_daily_report=args.daily_report)
    print(
        f"[hourly_agent_pipeline] hour={res.agents.origin_utc.isoformat()} "
        f"forecasts={res.agents.forecast_count} hazards={res.agents.hazard_count} "
        f"new_alert={res.agents.is_new_alert} report_updated={res.agents.report_regenerated} "
        f"retrain_triggered={res.agents.retrain_triggered}"
    )


if __name__ == "__main__":
    main()
