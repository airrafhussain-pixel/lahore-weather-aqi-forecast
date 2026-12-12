"""Hopsworks Feature Store logging for Forecast Ledger, Agent Call Log, Failure Log, & Drift Log (R6, R7)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from src.config import Settings, ensure_utc
from src.feature_store.hopsworks_client import FeatureStoreError
from src.security.redaction import redact_exception, redact_payload, redact_text

FORECAST_LEDGER_FG_NAME: str = "lahore_forecast_ledger"
FORECAST_LEDGER_FG_VERSION: int = 1

AGENT_CALL_LOG_FG_NAME: str = "lahore_agent_call_log"
AGENT_CALL_LOG_FG_VERSION: int = 1

AGENT_FAILURE_LOG_FG_NAME: str = "lahore_agent_failure_log"
AGENT_FAILURE_LOG_FG_VERSION: int = 1

DRIFT_LOG_FG_NAME: str = "lahore_drift_log"
DRIFT_LOG_FG_VERSION: int = 1


@dataclass(frozen=True)
class SharedLedgerState:
    """Cross-run agentic state persisted inside `lahore_forecast_ledger` between runs (R6)."""

    last_alert_fingerprint: str = "none"
    last_report_generated_utc: str = ""
    latest_weather_report: str = ""
    latest_alerts_by_audience: dict[str, str] = field(default_factory=dict)
    last_retrain_triggered_utc: str = ""

    def to_json(self, extra_secrets: tuple[str, ...] = ()) -> str:
        safe_dict = redact_payload(asdict(self), extra_secrets=extra_secrets)
        return json.dumps(safe_dict, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw_json: str | None) -> "SharedLedgerState":
        if not raw_json or not isinstance(raw_json, str):
            return cls()
        try:
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                return cls()
            alerts = parsed.get("latest_alerts_by_audience")
            return cls(
                last_alert_fingerprint=str(parsed.get("last_alert_fingerprint", "none")),
                last_report_generated_utc=str(
                    parsed.get("last_report_generated_utc", "")
                ),
                latest_weather_report=str(parsed.get("latest_weather_report", "")),
                latest_alerts_by_audience=(
                    {str(k): str(v) for k, v in alerts.items()}
                    if isinstance(alerts, dict)
                    else {}
                ),
                last_retrain_triggered_utc=str(
                    parsed.get("last_retrain_triggered_utc", "")
                ),
            )
        except ValueError:
            return cls()


def _normalize_log_df(
    rows: list[dict[str, Any]],
    *,
    primary_key: str,
    datetime_cols: tuple[str, ...],
    float_cols: tuple[str, ...],
    int_cols: tuple[str, ...],
    extra_secrets: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Sanitize secrets, enforce explicit Arrow/Hopsworks dtypes, and deduplicate on `primary_key`."""
    if not rows:
        return pd.DataFrame()

    sanitized_rows = [redact_payload(r, extra_secrets=extra_secrets) for r in rows]
    df = pd.DataFrame(sanitized_rows)

    for col in df.columns:
        if col in datetime_cols:
            df[col] = pd.to_datetime(df[col], utc=True).astype("datetime64[us, UTC]")
        elif col in float_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype("float64")
        elif col in int_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")
        else:
            df[col] = (
                df[col]
                .fillna("")
                .astype(str)
                .map(lambda s: redact_text(s, extra_secrets=extra_secrets))
            )

    df = df.drop_duplicates(subset=[primary_key], keep="last").reset_index(drop=True)
    return df


class HopsworksLogStore:
    """Persists and queries Forecast Ledger, Agent Call Log, Failure Log, and Drift Log in Hopsworks."""

    def __init__(
        self,
        settings: Settings,
        *,
        fs_handle: Any | None = None,
        project: Any | None = None,
        wait_for_job: bool = True,
    ) -> None:
        self._settings = settings
        self._fs = fs_handle
        self._project = project
        self.wait_for_job = wait_for_job

    @property
    def _secrets(self) -> tuple[str, ...]:
        candidates = (
            self._settings.hopsworks_api_key.get_secret_value(),
            self._settings.groq_api_key.get_secret_value(),
            self._settings.openweather_api_key.get_secret_value(),
            self._settings.aqicn_api_key.get_secret_value(),
            self._settings.github_pat.get_secret_value(),
        )
        return tuple(s for s in candidates if s)

    def _connect_fs(self) -> Any:
        if self._fs is not None:
            return self._fs
        if self._project is not None:
            self._fs = self._project.get_feature_store()
            return self._fs

        import hopsworks

        api_key = self._settings.hopsworks_api_key.get_secret_value().strip()
        if not api_key:
            raise FeatureStoreError("HOPSWORKS_API_KEY is missing or empty.")
        try:
            self._project = hopsworks.login(
                host=self._settings.hopsworks_host.strip() or None,
                project=self._settings.hopsworks_project_name.strip() or None,
                api_key_value=api_key,
                engine="python",
            )
            self._fs = self._project.get_feature_store()
            return self._fs
        except Exception as exc:  # noqa: BLE001
            raise FeatureStoreError(
                f"Hopsworks log store connection failed: "
                f"{redact_exception(exc, extra_secrets=self._secrets)}",
                extra_secrets=self._secrets,
            ) from None

    def _upsert_table(
        self,
        *,
        fg_name: str,
        fg_version: int,
        description: str,
        primary_key: str,
        event_time: str,
        df: pd.DataFrame,
    ) -> int:
        if df.empty:
            return 0
        fs = self._connect_fs()
        try:
            fg = fs.get_or_create_feature_group(
                name=fg_name,
                version=fg_version,
                description=description,
                primary_key=[primary_key],
                event_time=event_time,
                online_enabled=False,
            )
            fg.insert(
                df,
                overwrite=False,
                operation="upsert",
                wait=self.wait_for_job,
                write_options={"wait_for_job": self.wait_for_job},
            )
            return int(len(df))
        except Exception as exc:  # noqa: BLE001
            raise FeatureStoreError(
                f"Failed writing to {fg_name} v{fg_version}: "
                f"{redact_exception(exc, extra_secrets=self._secrets)}",
                extra_secrets=self._secrets,
            ) from None

    def _read_table(
        self,
        fg_name: str,
        fg_version: int,
        *,
        primary_key: str,
        event_time: str,
    ) -> pd.DataFrame:
        fs = self._connect_fs()
        try:
            fg = fs.get_feature_group(name=fg_name, version=fg_version)
        except Exception as exc:  # noqa: BLE001
            msg = redact_exception(exc, extra_secrets=self._secrets)
            if "not found" in msg.lower() or "does not exist" in msg.lower():
                return pd.DataFrame()
            raise FeatureStoreError(msg, extra_secrets=self._secrets) from None

        if fg is None:
            return pd.DataFrame()

        try:
            df = fg.read()
        except Exception as exc:  # noqa: BLE001
            msg = redact_exception(exc, extra_secrets=self._secrets)
            if any(
                t in msg.lower()
                for t in ("no data", "not exist", "not found", "empty", "path does not exist")
            ):
                return pd.DataFrame()
            raise FeatureStoreError(msg, extra_secrets=self._secrets) from None

        if df is None or df.empty:
            return pd.DataFrame()

        out = df.copy()
        if event_time in out.columns:
            out[event_time] = pd.to_datetime(out[event_time], utc=True)
            out = out.sort_values(event_time, kind="mergesort")
        if primary_key in out.columns:
            out = out.drop_duplicates(subset=[primary_key], keep="last")
        return out.reset_index(drop=True)

    # -------------------------------------------------------------------------
    # 1. FORECAST LEDGER + SHARED AGENT STATE (R6, R7)
    # -------------------------------------------------------------------------
    def write_forecast_ledger(
        self,
        forecast_rows: list[dict[str, Any]],
        shared_state: SharedLedgerState,
    ) -> int:
        if not forecast_rows:
            return 0
        state_json = shared_state.to_json(extra_secrets=self._secrets)
        enriched: list[dict[str, Any]] = []
        for row in forecast_rows:
            origin_dt = ensure_utc(row["forecast_origin_utc"])
            target_dt = ensure_utc(row["target_timestamp_utc"])
            metric = str(row["metric_name"])
            rec_id = (
                f"{origin_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}__"
                f"{target_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}__{metric}"
            )
            enriched.append(
                {
                    "record_id": rec_id,
                    "run_id": str(row.get("run_id", "")),
                    "forecast_origin_utc": origin_dt,
                    "target_timestamp_utc": target_dt,
                    "horizon_hours": int(row.get("horizon_hours", 24)),
                    "metric_name": metric,
                    "forecast_value": float(row["forecast_value"]),
                    "model_family": str(row.get("model_family", "unknown")),
                    "model_version": int(row.get("model_version", 0)),
                    "shared_state_json": state_json,
                }
            )

        df = _normalize_log_df(
            enriched,
            primary_key="record_id",
            datetime_cols=("forecast_origin_utc", "target_timestamp_utc"),
            float_cols=("forecast_value",),
            int_cols=("horizon_hours", "model_version"),
            extra_secrets=self._secrets,
        )
        return self._upsert_table(
            fg_name=FORECAST_LEDGER_FG_NAME,
            fg_version=FORECAST_LEDGER_FG_VERSION,
            description="Hourly +24h Lahore model forecasts and shared LangGraph ledger state.",
            primary_key="record_id",
            event_time="forecast_origin_utc",
            df=df,
        )

    def read_forecast_ledger(self) -> pd.DataFrame:
        df = self._read_table(
            FORECAST_LEDGER_FG_NAME,
            FORECAST_LEDGER_FG_VERSION,
            primary_key="record_id",
            event_time="forecast_origin_utc",
        )
        if not df.empty and "target_timestamp_utc" in df.columns:
            df["target_timestamp_utc"] = pd.to_datetime(
                df["target_timestamp_utc"], utc=True
            )
        return df

    def read_latest_shared_state(self) -> SharedLedgerState:
        """Recover the most recent cross-run `SharedLedgerState` from the Forecast Ledger (R6)."""
        df = self.read_forecast_ledger()
        if df.empty or "shared_state_json" not in df.columns:
            return SharedLedgerState()
        non_empty = df.loc[df["shared_state_json"].astype(str).str.len() > 2]
        if non_empty.empty:
            return SharedLedgerState()
        latest_json = str(non_empty.iloc[-1]["shared_state_json"])
        return SharedLedgerState.from_json(latest_json)

    # -------------------------------------------------------------------------
    # 2. AGENT CALL & DECISION LOG (R7)
    # -------------------------------------------------------------------------
    def write_agent_call_logs(self, rows: list[dict[str, Any]]) -> int:
        df = _normalize_log_df(
            rows,
            primary_key="call_id",
            datetime_cols=("logged_at_utc",),
            float_cols=("latency_ms",),
            int_cols=("used_fallback",),
            extra_secrets=self._secrets,
        )
        return self._upsert_table(
            fg_name=AGENT_CALL_LOG_FG_NAME,
            fg_version=AGENT_CALL_LOG_FG_VERSION,
            description="Every LLM call and LangGraph agent node decision for Lahore forecasts.",
            primary_key="call_id",
            event_time="logged_at_utc",
            df=df,
        )

    def read_agent_call_logs(self) -> pd.DataFrame:
        return self._read_table(
            AGENT_CALL_LOG_FG_NAME,
            AGENT_CALL_LOG_FG_VERSION,
            primary_key="call_id",
            event_time="logged_at_utc",
        )

    # -------------------------------------------------------------------------
    # 3. DEDICATED FAILURE LOG (R7, R9)
    # -------------------------------------------------------------------------
    def write_failure_logs(self, rows: list[dict[str, Any]]) -> int:
        df = _normalize_log_df(
            rows,
            primary_key="failure_id",
            datetime_cols=("failed_at_utc",),
            float_cols=(),
            int_cols=(),
            extra_secrets=self._secrets,
        )
        return self._upsert_table(
            fg_name=AGENT_FAILURE_LOG_FG_NAME,
            fg_version=AGENT_FAILURE_LOG_FG_VERSION,
            description="Sanitized failed LLM and agent calls with fallback actions taken.",
            primary_key="failure_id",
            event_time="failed_at_utc",
            df=df,
        )

    def read_failure_logs(self) -> pd.DataFrame:
        return self._read_table(
            AGENT_FAILURE_LOG_FG_NAME,
            AGENT_FAILURE_LOG_FG_VERSION,
            primary_key="failure_id",
            event_time="failed_at_utc",
        )

    # -------------------------------------------------------------------------
    # 4. DRIFT LOG (R6, R7, R9)
    # -------------------------------------------------------------------------
    def write_drift_logs(self, rows: list[dict[str, Any]]) -> int:
        df = _normalize_log_df(
            rows,
            primary_key="drift_id",
            datetime_cols=("checked_at_utc",),
            float_cols=("score", "threshold"),
            int_cols=(),
            extra_secrets=self._secrets,
        )
        return self._upsert_table(
            fg_name=DRIFT_LOG_FG_NAME,
            fg_version=DRIFT_LOG_FG_VERSION,
            description="Data drift (PSI/KS) and model drift (RMSE ratio) monitoring events.",
            primary_key="drift_id",
            event_time="checked_at_utc",
            df=df,
        )

    def read_drift_logs(self) -> pd.DataFrame:
        return self._read_table(
            DRIFT_LOG_FG_NAME,
            DRIFT_LOG_FG_VERSION,
            primary_key="drift_id",
            event_time="checked_at_utc",
        )
