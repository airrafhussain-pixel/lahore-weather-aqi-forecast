"""Thorough Exploratory Data Analysis (EDA) and empty-safe Plotly charts for Lahore (R9, R10, Rule 5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import KARACHI_TZ, METRIC_SPECS, TARGET_COLUMNS, get_metric_spec
from src.features.targets import RAIN_OCCURRENCE_THRESHOLD_MM

COMPASS_SECTORS: tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
AUTOCORR_LAGS_HOURS: tuple[int, ...] = (1, 6, 12, 24)


def _empty_placeholder_figure(title: str, message: str = "No observations available yet.") -> go.Figure:
    """Return a clean empty-state Plotly figure so UI panels never crash on missing data (Rule 5)."""
    fig = go.Figure()
    fig.update_layout(
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 14},
            }
        ],
        height=340,
        margin={"l": 30, "r": 30, "t": 50, "b": 30},
    )
    return fig


def _degree_to_sector(deg: float) -> str:
    idx = int(((deg % 360.0) + 22.5) // 45.0) % 8
    return COMPASS_SECTORS[idx]


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _compute_circular_wind_summary(deg_series: pd.Series) -> dict[str, Any]:
    valid = pd.to_numeric(deg_series, errors="coerce").dropna()
    if valid.empty:
        return {
            "circular_mean_deg": None,
            "resultant_length": None,
            "sector_counts": {s: 0 for s in COMPASS_SECTORS},
            "sector_pct": {s: 0.0 for s in COMPASS_SECTORS},
        }

    rad = np.deg2rad(valid.to_numpy(dtype="float64"))
    mean_sin = float(np.mean(np.sin(rad)))
    mean_cos = float(np.mean(np.cos(rad)))
    resultant = float(math.hypot(mean_sin, mean_cos))
    mean_deg = (
        float(math.degrees(math.atan2(mean_sin, mean_cos)) % 360.0)
        if resultant > 1e-8
        else 0.0
    )

    sectors = valid.map(_degree_to_sector)
    counts = {s: int((sectors == s).sum()) for s in COMPASS_SECTORS}
    total = len(valid)
    pcts = {s: round(100.0 * counts[s] / total, 2) for s in COMPASS_SECTORS}
    return {
        "circular_mean_deg": round(mean_deg, 2),
        "resultant_length": round(resultant, 4),
        "sector_counts": counts,
        "sector_pct": pcts,
    }


def compute_eda_report(
    raw_df: pd.DataFrame | None,
    features_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute comprehensive pre-modeling EDA across all 6 metric groups / 8 target series (R10)."""
    base_df = features_df if (features_df is not None and not features_df.empty) else raw_df
    if base_df is None or base_df.empty:
        return {
            "has_data": False,
            "quality_audit": {"total_hours": 0, "start_utc": None, "end_utc": None},
            "metric_summaries": {},
            "diurnal_profile_pkt": {},
            "autocorrelations": {},
            "correlations": {"pearson": {}, "spearman": {}},
            "precipitation_analysis": {},
            "wind_circular_analysis": _compute_circular_wind_summary(pd.Series(dtype="float64")),
        }

    df = base_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    raw_ref = raw_df.copy() if (raw_df is not None and not raw_df.empty) else df
    total_rows = len(df)
    raw_total = len(raw_ref)

    # 1. Per-metric distributions, missingness, imputation, and IQR outlier counts.
    metric_summaries: dict[str, dict[str, Any]] = {}
    autocorrelations: dict[str, dict[str, float | None]] = {}

    for metric in TARGET_COLUMNS:
        spec = METRIC_SPECS[metric]
        s = (
            pd.to_numeric(df[metric], errors="coerce")
            if metric in df.columns
            else pd.Series(dtype="float64")
        )
        valid = s.dropna()

        raw_s = (
            pd.to_numeric(raw_ref[metric], errors="coerce")
            if metric in raw_ref.columns
            else pd.Series([np.nan] * raw_total, dtype="float64")
        )
        raw_missing = int(raw_s.isna().sum())
        raw_missing_pct = round(100.0 * raw_missing / max(raw_total, 1), 2)

        imp_col = f"is_imputed_{metric}"
        imputed_count = (
            int(pd.to_numeric(df[imp_col], errors="coerce").fillna(0).sum())
            if imp_col in df.columns
            else raw_missing
        )
        imputed_pct = round(100.0 * imputed_count / max(total_rows, 1), 2)

        if valid.empty:
            metric_summaries[metric] = {
                "group": spec.group,
                "unit": spec.unit,
                "count": 0,
                "raw_missing_count": raw_missing,
                "raw_missing_pct": raw_missing_pct,
                "imputed_count": imputed_count,
                "imputed_pct": imputed_pct,
                "mean": None,
                "std": None,
                "min": None,
                "p05": None,
                "p25": None,
                "median": None,
                "p75": None,
                "p95": None,
                "max": None,
                "skewness": None,
                "iqr_outlier_count": 0,
            }
            autocorrelations[metric] = {f"lag_{k}h": None for k in AUTOCORR_LAGS_HOURS}
            continue

        q05, q25, q50, q75, q95 = np.percentile(
            valid.to_numpy(dtype="float64"), [5, 25, 50, 75, 95]
        )
        iqr = float(q75 - q25)
        if spec.circular:
            outlier_count = 0
        else:
            lo_fence = q25 - 1.5 * iqr
            hi_fence = q75 + 1.5 * iqr
            outlier_count = int(((valid < lo_fence) | (valid > hi_fence)).sum())

        skew_val = _safe_float(valid.skew()) if len(valid) >= 3 else None

        metric_summaries[metric] = {
            "group": spec.group,
            "unit": spec.unit,
            "count": int(len(valid)),
            "raw_missing_count": raw_missing,
            "raw_missing_pct": raw_missing_pct,
            "imputed_count": imputed_count,
            "imputed_pct": imputed_pct,
            "mean": _safe_float(round(float(valid.mean()), 4)),
            "std": _safe_float(round(float(valid.std(ddof=0)), 4)),
            "min": _safe_float(round(float(valid.min()), 4)),
            "p05": _safe_float(round(float(q05), 4)),
            "p25": _safe_float(round(float(q25), 4)),
            "median": _safe_float(round(float(q50), 4)),
            "p75": _safe_float(round(float(q75), 4)),
            "p95": _safe_float(round(float(q95), 4)),
            "max": _safe_float(round(float(valid.max()), 4)),
            "skewness": round(skew_val, 4) if skew_val is not None else None,
            "iqr_outlier_count": outlier_count,
        }

        # Lagged autocorrelations (+1h, +6h, +12h, +24h).
        ac_series = (
            pd.Series(np.sin(np.deg2rad(s)), index=s.index)
            if spec.circular
            else s
        )
        lag_corrs: dict[str, float | None] = {}
        for k in AUTOCORR_LAGS_HOURS:
            if len(valid) > k + 2 and float(ac_series.std(ddof=0) or 0.0) > 1e-12:
                c = _safe_float(ac_series.autocorr(lag=k))
                lag_corrs[f"lag_{k}h"] = round(c, 4) if c is not None else None
            else:
                lag_corrs[f"lag_{k}h"] = None
        autocorrelations[metric] = lag_corrs

    # 2. Diurnal profile in Lahore local time (Asia/Karachi 0..23h).
    df["hour_pkt"] = df["timestamp_utc"].dt.tz_convert(KARACHI_TZ).dt.hour
    diurnal_cols = [m for m in TARGET_COLUMNS if m in df.columns and m != "wind_dir_deg"]
    diurnal_grouped = df.groupby("hour_pkt")[diurnal_cols].mean(numeric_only=True)
    diurnal_profile_pkt: dict[str, dict[int, float | None]] = {}
    for col in diurnal_cols:
        diurnal_profile_pkt[col] = {
            int(hr): _safe_float(round(float(val), 4))
            for hr, val in diurnal_grouped[col].items()
            if pd.notna(val)
        }

    # 3. Cross-metric Pearson & Spearman correlations (using sin/cos for wind direction if present).
    corr_candidates = [
        c
        for c in (
            "aqi",
            "temperature_c",
            "precip_mm",
            "rain_prob",
            "humidity_pct",
            "uv_index",
            "wind_speed_ms",
            "wind_dir_sin",
            "wind_dir_cos",
        )
        if c in df.columns
    ]
    numeric_corr_df = df[corr_candidates].apply(pd.to_numeric, errors="coerce")
    pearson_df = numeric_corr_df.corr(method="pearson").round(4)
    spearman_df = numeric_corr_df.corr(method="spearman").round(4)

    def _clean_corr_dict(c_df: pd.DataFrame) -> dict[str, dict[str, float | None]]:
        return {
            str(r): {str(c): _safe_float(c_df.loc[r, c]) for c in c_df.columns}
            for r in c_df.index
        }

    # 4. Precipitation & circular wind domain summaries.
    precip_s = (
        pd.to_numeric(df["precip_mm"], errors="coerce").dropna()
        if "precip_mm" in df.columns
        else pd.Series(dtype="float64")
    )
    rainy_hours = int((precip_s >= RAIN_OCCURRENCE_THRESHOLD_MM).sum())
    precip_analysis = {
        "rain_threshold_mm": RAIN_OCCURRENCE_THRESHOLD_MM,
        "rainy_hours_count": rainy_hours,
        "rain_occurrence_rate": round(rainy_hours / max(len(precip_s), 1), 4),
        "total_precip_mm": round(float(precip_s.sum()), 3) if not precip_s.empty else 0.0,
        "max_hourly_precip_mm": round(float(precip_s.max()), 3) if not precip_s.empty else 0.0,
    }

    wind_circular = _compute_circular_wind_summary(
        df["wind_dir_deg"] if "wind_dir_deg" in df.columns else pd.Series(dtype="float64")
    )

    # 5. Source & data-quality audit.
    aqi_sources = (
        raw_ref["aqi_source"].value_counts(dropna=False).to_dict()
        if "aqi_source" in raw_ref.columns
        else {}
    )
    weather_sources = (
        raw_ref["weather_source"].value_counts(dropna=False).to_dict()
        if "weather_source" in raw_ref.columns
        else {}
    )
    quality_audit = {
        "total_hours": total_rows,
        "start_utc": df["timestamp_utc"].min().isoformat(),
        "end_utc": df["timestamp_utc"].max().isoformat(),
        "aqi_source_counts": {str(k): int(v) for k, v in aqi_sources.items()},
        "weather_source_counts": {str(k): int(v) for k, v in weather_sources.items()},
    }

    return {
        "has_data": True,
        "quality_audit": quality_audit,
        "metric_summaries": metric_summaries,
        "diurnal_profile_pkt": diurnal_profile_pkt,
        "autocorrelations": autocorrelations,
        "correlations": {
            "pearson": _clean_corr_dict(pearson_df),
            "spearman": _clean_corr_dict(spearman_df),
        },
        "precipitation_analysis": precip_analysis,
        "wind_circular_analysis": wind_circular,
    }


# =============================================================================
# PLOTLY DASHBOARD & EDA VISUALIZATION BUILDERS (R9, R10, Rule 5)
# =============================================================================
def build_metric_timeseries_figure(
    df: pd.DataFrame | None,
    metric_name: str,
) -> go.Figure:
    """Plot hourly historical observations in Asia/Karachi time with imputed markers."""
    spec = get_metric_spec(metric_name)
    title = f"{spec.display_name} ({spec.unit}) — Historical Series (Asia/Karachi)"
    if df is None or df.empty or metric_name not in df.columns or "timestamp_utc" not in df.columns:
        return _empty_placeholder_figure(title)

    work = df.copy()
    work["timestamp_pkt"] = pd.to_datetime(work["timestamp_utc"], utc=True).dt.tz_convert(
        KARACHI_TZ
    )
    work[metric_name] = pd.to_numeric(work[metric_name], errors="coerce")
    valid = work.dropna(subset=[metric_name])
    if valid.empty:
        return _empty_placeholder_figure(title)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=valid["timestamp_pkt"],
            y=valid[metric_name],
            mode="lines",
            name=spec.display_name,
        )
    )
    imp_col = f"is_imputed_{metric_name}"
    if imp_col in valid.columns:
        imp_rows = valid[valid[imp_col] == 1]
        if not imp_rows.empty:
            fig.add_trace(
                go.Scatter(
                    x=imp_rows["timestamp_pkt"],
                    y=imp_rows[metric_name],
                    mode="markers",
                    name="Causally Imputed",
                    marker={"size": 6, "symbol": "circle-open"},
                )
            )

    fig.update_layout(
        title=title,
        xaxis_title="Local Time (PKT, UTC+5)",
        yaxis_title=f"{spec.display_name} ({spec.unit})",
        height=360,
        margin={"l": 40, "r": 25, "t": 50, "b": 40},
    )
    return fig


def build_diurnal_profile_figure(
    df: pd.DataFrame | None,
    metric_name: str,
) -> go.Figure:
    """Plot Lahore 24-hour diurnal cycle (00:00-23:00 PKT) mean and interquartile band."""
    spec = get_metric_spec(metric_name)
    title = f"{spec.display_name} — Lahore Diurnal Profile (PKT Hour of Day)"
    if df is None or df.empty or metric_name not in df.columns or "timestamp_utc" not in df.columns:
        return _empty_placeholder_figure(title)

    work = df.copy()
    work["hour_pkt"] = (
        pd.to_datetime(work["timestamp_utc"], utc=True).dt.tz_convert(KARACHI_TZ).dt.hour
    )
    work[metric_name] = pd.to_numeric(work[metric_name], errors="coerce")
    valid = work.dropna(subset=[metric_name])
    if valid.empty:
        return _empty_placeholder_figure(title)

    grouped = valid.groupby("hour_pkt")[metric_name].agg(
        mean="mean",
        q25=lambda s: float(np.percentile(s, 25)),
        q75=lambda s: float(np.percentile(s, 75)),
    ).reset_index()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=grouped["hour_pkt"],
            y=grouped["q75"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grouped["hour_pkt"],
            y=grouped["q25"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            name="IQR (25th-75th pct)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grouped["hour_pkt"],
            y=grouped["mean"],
            mode="lines+markers",
            name="Hourly Mean",
        )
    )
    fig.update_layout(
        title=title,
        xaxis={"title": "Hour of Day (Asia/Karachi)", "dtick": 2},
        yaxis_title=f"{spec.display_name} ({spec.unit})",
        height=350,
        margin={"l": 40, "r": 25, "t": 50, "b": 40},
    )
    return fig


def build_correlation_heatmap_figure(df: pd.DataFrame | None) -> go.Figure:
    """Build cross-metric correlation heatmap across Lahore weather and air-quality metrics."""
    title = "Cross-Metric Spearman Correlation Matrix (Lahore)"
    if df is None or df.empty:
        return _empty_placeholder_figure(title)

    cols = [
        c
        for c in (
            "aqi",
            "temperature_c",
            "precip_mm",
            "rain_prob",
            "humidity_pct",
            "uv_index",
            "wind_speed_ms",
        )
        if c in df.columns
    ]
    if len(cols) < 2:
        return _empty_placeholder_figure(title)

    num_df = df[cols].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    if len(num_df) < 2:
        return _empty_placeholder_figure(title, "Need at least 2 hourly rows for correlations.")

    corr = num_df.corr(method="spearman").fillna(0.0).round(2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.to_numpy(),
            x=list(corr.columns),
            y=list(corr.index),
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu_r",
            text=corr.to_numpy(),
            texttemplate="%{text}",
        )
    )
    fig.update_layout(
        title=title,
        height=400,
        margin={"l": 40, "r": 25, "t": 50, "b": 40},
    )
    return fig


def build_wind_rose_figure(df: pd.DataFrame | None) -> go.Figure:
    """Build 8-sector polar wind rose distribution for Lahore wind direction & speed."""
    title = "Lahore Circular Wind Rose (8 Compass Sectors)"
    if df is None or df.empty or "wind_dir_deg" not in df.columns:
        return _empty_placeholder_figure(title)

    dirs = pd.to_numeric(df["wind_dir_deg"], errors="coerce")
    speeds = (
        pd.to_numeric(df["wind_speed_ms"], errors="coerce")
        if "wind_speed_ms" in df.columns
        else pd.Series([1.0] * len(df), index=df.index)
    )
    valid = pd.DataFrame({"dir": dirs, "spd": speeds}).dropna(subset=["dir"])
    if valid.empty:
        return _empty_placeholder_figure(title)

    valid["sector"] = valid["dir"].map(_degree_to_sector)
    total = len(valid)
    calm_mask = valid["spd"].fillna(0.0) < 3.0
    breezy_mask = ~calm_mask

    calm_pct = [
        round(100.0 * int(((valid["sector"] == s) & calm_mask).sum()) / total, 2)
        for s in COMPASS_SECTORS
    ]
    breezy_pct = [
        round(100.0 * int(((valid["sector"] == s) & breezy_mask).sum()) / total, 2)
        for s in COMPASS_SECTORS
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Barpolar(r=calm_pct, theta=list(COMPASS_SECTORS), name="< 3.0 m/s (Light)")
    )
    fig.add_trace(
        go.Barpolar(r=breezy_pct, theta=list(COMPASS_SECTORS), name=">= 3.0 m/s (Moderate+)")
    )
    fig.update_layout(
        title=title,
        polar={"angularaxis": {"direction": "clockwise", "rotation": 90}},
        barmode="stack",
        height=380,
        margin={"l": 30, "r": 30, "t": 50, "b": 30},
    )
    return fig


def build_missingness_figure(
    raw_df: pd.DataFrame | None,
    features_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Plot raw sensor missingness (%) vs. post-imputation completeness across all 8 metrics."""
    title = "Raw Sensor Missingness vs. Post-Imputation Missingness (%)"
    ref = raw_df if (raw_df is not None and not raw_df.empty) else features_df
    if ref is None or ref.empty:
        return _empty_placeholder_figure(title)

    raw_pcts: list[float] = []
    post_pcts: list[float] = []
    labels: list[str] = []

    for m in TARGET_COLUMNS:
        labels.append(m)
        if m in ref.columns:
            r_miss = 100.0 * float(pd.to_numeric(ref[m], errors="coerce").isna().mean())
        else:
            r_miss = 100.0
        raw_pcts.append(round(r_miss, 2))

        if features_df is not None and not features_df.empty and m in features_df.columns:
            p_miss = 100.0 * float(
                pd.to_numeric(features_df[m], errors="coerce").isna().mean()
            )
        else:
            p_miss = 0.0
        post_pcts.append(round(p_miss, 2))

    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=raw_pcts, name="Raw Missing %"))
    fig.add_trace(go.Bar(x=labels, y=post_pcts, name="Post-Imputation Missing %"))
    fig.update_layout(
        title=title,
        yaxis_title="Missing (%)",
        barmode="group",
        height=340,
        margin={"l": 40, "r": 25, "t": 50, "b": 40},
    )
    return fig
