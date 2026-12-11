"""Hopsworks Feature Store client for raw observations and engineered features (R1, R3, R4, Rule 3)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import hopsworks
import numpy as np
import pandas as pd

from src.config import FORECAST_HORIZON_HOURS, UTC_TZ, Settings, ensure_utc
from src.features.targets import split_training_and_live_inference
from src.security.redaction import redact_exception, redact_text

RAW_OBSERVATIONS_FG_NAME: str = "lahore_raw_observations"
RAW_OBSERVATIONS_FG_VERSION: int = 1

HOURLY_FEATURES_FG_NAME: str = "lahore_hourly_features"
HOURLY_FEATURES_FG_VERSION: int = 1

_STRING_COLUMNS: frozenset[str] = frozenset(
    {"timestamp_str", "aqi_source", "weather_source"}
)
_DATETIME_COLUMNS: frozenset[str] = frozenset(
    {"timestamp_utc", "observed_at_utc", "target_timestamp_utc"}
)
_INT_EXACT_COLUMNS: frozenset[str] = frozenset(
    {"hour_pkt", "day_of_month", "day_of_week", "month", "is_weekend"}
)


class FeatureStoreError(RuntimeError):
    """Sanitized exception raised on Hopsworks connection, read, or write failures."""

    def __init__(self, message: str, *, extra_secrets: tuple[str, ...] = ()) -> None:
        super().__init__(redact_text(message, extra_secrets=extra_secrets))


def prepare_dataframe_for_hopsworks(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize types, primary key `timestamp_str`, and deduplicate before Hopsworks upsert.

    Guarantees:
    - `timestamp_utc` floored to 1h UTC (`datetime64[us, UTC]`) + deterministic primary key
      `timestamp_str` (`YYYY-MM-DDTHH:00:00Z`).
    - Zero Avro/Arrow `NullType` object columns: string columns cast to `str`, integer flags
      cast to `int64`, and all numeric/target columns cast to `float64`.
    - Idempotent deduplication on `timestamp_str` (`keep='last'`).
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    if "timestamp_utc" not in out.columns:
        raise ValueError("DataFrame must include 'timestamp_utc' for Hopsworks storage.")

    out["timestamp_utc"] = (
        pd.to_datetime(out["timestamp_utc"], utc=True)
        .dt.floor("1h")
        .astype("datetime64[us, UTC]")
    )
    out = out.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    out["timestamp_str"] = out["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    for col in list(out.columns):
        if col in _DATETIME_COLUMNS:
            out[col] = pd.to_datetime(out[col], utc=True).astype("datetime64[us, UTC]")
        elif col in _STRING_COLUMNS:
            default_txt = "missing" if col != "timestamp_str" else ""
            out[col] = out[col].fillna(default_txt).astype(str)
        elif col in _INT_EXACT_COLUMNS or col.startswith("is_imputed_"):
            out[col] = (
                pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64")
            )
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    out = out.drop_duplicates(subset=["timestamp_str"], keep="last").reset_index(
        drop=True
    )

    # Place primary key and event time first for readable Feature Store inspection.
    lead = ["timestamp_str", "timestamp_utc"]
    ordered = lead + [c for c in out.columns if c not in lead]
    return out[ordered]


class HopsworksFeatureStoreClient:
    """Managed Hopsworks Feature Store client with idempotent upserts and secret protection."""

    def __init__(
        self,
        settings: Settings,
        *,
        project: Any | None = None,
        wait_for_job: bool = True,
    ) -> None:
        self._settings = settings
        self._project = project
        self._fs: Any | None = None
        self.wait_for_job = wait_for_job

    @property
    def _secrets(self) -> tuple[str, ...]:
        hw_key = self._settings.hopsworks_api_key.get_secret_value()
        return (hw_key,) if hw_key else ()

    def connect(self) -> Any:
        """Connect lazily to Hopsworks Serverless and cache the FeatureStore handle."""
        if self._fs is not None:
            return self._fs

        if self._project is None:
            api_key = self._settings.hopsworks_api_key.get_secret_value().strip()
            if not api_key:
                raise FeatureStoreError("HOPSWORKS_API_KEY is missing or empty.")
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
                raise FeatureStoreError(
                    f"Hopsworks login failed: {redact_exception(exc, extra_secrets=self._secrets)}",
                    extra_secrets=self._secrets,
                ) from None

        try:
            self._fs = self._project.get_feature_store()
            return self._fs
        except Exception as exc:  # noqa: BLE001
            raise FeatureStoreError(
                f"Failed to acquire Hopsworks Feature Store: "
                f"{redact_exception(exc, extra_secrets=self._secrets)}",
                extra_secrets=self._secrets,
            ) from None

    def _get_or_create_fg(self, name: str, version: int, description: str) -> Any:
        fs = self.connect()
        try:
            return fs.get_or_create_feature_group(
                name=name,
                version=version,
                description=description,
                primary_key=["timestamp_str"],
                event_time="timestamp_utc",
                online_enabled=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise FeatureStoreError(
                f"Failed to get/create Feature Group {name} v{version}: "
                f"{redact_exception(exc, extra_secrets=self._secrets)}",
                extra_secrets=self._secrets,
            ) from None

    def _upsert_fg(
        self,
        fg_name: str,
        fg_version: int,
        description: str,
        df: pd.DataFrame,
    ) -> int:
        if df.empty:
            return 0
        prepared = prepare_dataframe_for_hopsworks(df)
        fg = self._get_or_create_fg(fg_name, fg_version, description)
        try:
            fg.insert(
                prepared,
                overwrite=False,
                operation="upsert",
                wait=self.wait_for_job,
                write_options={"wait_for_job": self.wait_for_job},
            )
            return int(len(prepared))
        except Exception as exc:  # noqa: BLE001
            raise FeatureStoreError(
                f"Upsert into {fg_name} v{fg_version} failed: "
                f"{redact_exception(exc, extra_secrets=self._secrets)}",
                extra_secrets=self._secrets,
            ) from None

    def _read_fg(self, fg_name: str, fg_version: int) -> pd.DataFrame:
        fs = self.connect()
        try:
            fg = fs.get_feature_group(name=fg_name, version=fg_version)
        except Exception as exc:  # noqa: BLE001
            msg = redact_exception(exc, extra_secrets=self._secrets)
            if "not found" in msg.lower() or "does not exist" in msg.lower():
                return pd.DataFrame()
            raise FeatureStoreError(
                f"Failed to fetch Feature Group {fg_name} v{fg_version}: {msg}",
                extra_secrets=self._secrets,
            ) from None

        if fg is None:
            return pd.DataFrame()

        try:
            df = fg.read()
        except Exception as exc:  # noqa: BLE001
            msg = redact_exception(exc, extra_secrets=self._secrets)
            # Unmaterialized / empty brand-new Feature Group on first run.
            if any(
                token in msg.lower()
                for token in ("no data", "not exist", "not found", "empty", "path does not exist")
            ):
                return pd.DataFrame()
            raise FeatureStoreError(
                f"Failed reading Feature Group {fg_name} v{fg_version}: {msg}",
                extra_secrets=self._secrets,
            ) from None

        if df is None or df.empty:
            return pd.DataFrame()

        out = df.copy()
        if "timestamp_utc" in out.columns:
            out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
            out = out.sort_values("timestamp_utc", kind="mergesort")
        if "timestamp_str" in out.columns:
            out = out.drop_duplicates(subset=["timestamp_str"], keep="last")
        elif "timestamp_utc" in out.columns:
            out = out.drop_duplicates(subset=["timestamp_utc"], keep="last")
        return out.reset_index(drop=True)

    def upsert_raw_observations(self, raw_df: pd.DataFrame) -> int:
        """Idempotently upsert pre-imputation raw hourly Lahore observations (R3)."""
        return self._upsert_fg(
            RAW_OBSERVATIONS_FG_NAME,
            RAW_OBSERVATIONS_FG_VERSION,
            "Hourly fused raw weather and air-quality observations for Lahore (UTC).",
            raw_df,
        )

    def upsert_hourly_features(self, features_df: pd.DataFrame) -> int:
        """Idempotently upsert causally imputed features and +24h shifted targets (R3, R4)."""
        return self._upsert_fg(
            HOURLY_FEATURES_FG_NAME,
            HOURLY_FEATURES_FG_VERSION,
            "Hourly causally imputed features and +24h targets for Lahore weather & AQI.",
            features_df,
        )

    def read_raw_observations(
        self,
        *,
        lookback_hours: int | None = None,
        reference_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """Read raw hourly observations, optionally filtered to recent `lookback_hours`."""
        df = self._read_fg(RAW_OBSERVATIONS_FG_NAME, RAW_OBSERVATIONS_FG_VERSION)
        if df.empty or lookback_hours is None:
            return df

        ref = (
            ensure_utc(reference_utc)
            if reference_utc is not None
            else datetime.now(tz=UTC_TZ)
        )
        cutoff = ref - timedelta(hours=lookback_hours)
        return df.loc[df["timestamp_utc"] >= cutoff].reset_index(drop=True)

    def read_hourly_features(self) -> pd.DataFrame:
        """Read the full engineered hourly feature table from Hopsworks."""
        return self._read_fg(HOURLY_FEATURES_FG_NAME, HOURLY_FEATURES_FG_VERSION)

    def read_training_and_inference_splits(
        self,
        *,
        horizon_hours: int = FORECAST_HORIZON_HOURS,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Read features and split into `(train_ready_df, newest_24h_forecast_only_df)` (R4, R5)."""
        full_df = self.read_hourly_features()
        if full_df.empty:
            return pd.DataFrame(), pd.DataFrame()
        return split_training_and_live_inference(full_df, horizon_hours=horizon_hours)
