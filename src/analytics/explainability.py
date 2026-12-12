"""SHAP model explainability and empty-safe Plotly explainability charts (R9, R10, Rule 5)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap

from src.training.models import (
    BaseMetricForecaster,
    RandomForestForecaster,
    RidgeForecaster,
)


def _empty_shap_figure(
    title: str, message: str = "No SHAP explanation artifacts available yet."
) -> go.Figure:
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
        height=360,
        margin={"l": 40, "r": 30, "t": 50, "b": 40},
    )
    return fig


@dataclass(frozen=True)
class SHAPExplanationSummary:
    """JSON-serializable global and local SHAP feature attribution bundle."""

    metric_name: str
    model_family: str
    explainer_type: str
    base_value: float
    global_mean_abs_shap: dict[str, float]
    local_latest_shap: dict[str, float]
    local_latest_feature_values: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "model_family": self.model_family,
            "explainer_type": self.explainer_type,
            "base_value": round(float(self.base_value), 6),
            "global_mean_abs_shap": self.global_mean_abs_shap,
            "local_latest_shap": self.local_latest_shap,
            "local_latest_feature_values": self.local_latest_feature_values,
        }


def compute_shap_explanation(
    forecaster: BaseMetricForecaster,
    background_df: pd.DataFrame,
    explain_df: pd.DataFrame,
    *,
    top_k: int = 15,
    max_background: int = 24,
    max_explain: int = 8,
) -> SHAPExplanationSummary:
    """Compute global (`mean(|SHAP|)`) and latest-row local SHAP attributions for any forecaster."""
    if background_df.empty or explain_df.empty:
        raise ValueError("background_df and explain_df must be non-empty for SHAP.")

    feat_cols = forecaster.feature_columns
    bg_slice = background_df.tail(max_background)[feat_cols].to_numpy(dtype="float64")
    ex_slice = explain_df.tail(max_explain)[feat_cols].to_numpy(dtype="float64")

    # Sanitize NaNs in raw explain slices using background column medians for display/PermutationExplainer.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        col_meds = np.nanmedian(np.where(np.isfinite(bg_slice), bg_slice, np.nan), axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)

    def _clean_mat(mat: np.ndarray) -> np.ndarray:
        out = np.where(np.isfinite(mat), mat, np.nan)
        idx = np.where(np.isnan(out))
        if idx[0].size > 0:
            out[idx] = np.take(col_meds, idx[1])
        return out

    bg_clean = _clean_mat(bg_slice)
    ex_clean = _clean_mat(ex_slice)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(forecaster, RandomForestForecaster):
            explainer_type = "TreeExplainer"
            X_ex_t = forecaster._prep.transform(ex_clean)
            explainer = shap.TreeExplainer(forecaster.estimator_)
            shap_vals = np.asarray(explainer.shap_values(X_ex_t), dtype="float64")
            ev = explainer.expected_value
            base_val = float(np.asarray(ev).reshape(-1)[0])
        elif isinstance(forecaster, RidgeForecaster):
            explainer_type = "LinearExplainer"
            X_bg_t = forecaster._prep.transform(bg_clean)
            X_ex_t = forecaster._prep.transform(ex_clean)
            explainer = shap.LinearExplainer(forecaster.estimator_, X_bg_t)
            shap_vals = np.asarray(explainer.shap_values(X_ex_t), dtype="float64")
            ev = explainer.expected_value
            base_val = float(np.asarray(ev).reshape(-1)[0])
        else:
            explainer_type = "PermutationExplainer"
            min_evals = max(2 * len(feat_cols) + 2, 256)
            explainer = shap.PermutationExplainer(
                forecaster.predict_for_shap,
                bg_clean,
                seed=42,
            )
            explanation = explainer(ex_clean, max_evals=min_evals, silent=True)
            shap_vals = np.asarray(explanation.values, dtype="float64")
            base_arr = np.asarray(explanation.base_values, dtype="float64").reshape(-1)
            base_val = float(np.mean(base_arr)) if base_arr.size > 0 else 0.0

    if shap_vals.ndim == 1:
        shap_vals = shap_vals.reshape(1, -1)
    shap_vals = np.where(np.isfinite(shap_vals), shap_vals, 0.0)
    if not np.isfinite(base_val):
        base_val = 0.0

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    ranked_indices = np.argsort(mean_abs)[::-1][:top_k]

    global_dict = {
        feat_cols[idx]: round(float(mean_abs[idx]), 6) for idx in ranked_indices
    }

    latest_shap_row = shap_vals[-1]
    latest_feat_row = ex_clean[-1]
    local_ranked = np.argsort(np.abs(latest_shap_row))[::-1][:top_k]
    local_shap_dict = {
        feat_cols[idx]: round(float(latest_shap_row[idx]), 6) for idx in local_ranked
    }
    local_val_dict = {
        feat_cols[idx]: round(float(latest_feat_row[idx]), 6) for idx in local_ranked
    }

    return SHAPExplanationSummary(
        metric_name=forecaster.metric_name,
        model_family=forecaster.family_name,
        explainer_type=explainer_type,
        base_value=base_val,
        global_mean_abs_shap=global_dict,
        local_latest_shap=local_shap_dict,
        local_latest_feature_values=local_val_dict,
    )


def build_global_shap_bar_figure(
    shap_summary: dict[str, Any] | None,
    *,
    top_k: int = 12,
) -> go.Figure:
    """Build horizontal bar chart of global `mean(|SHAP|)` feature importance (R9, R10)."""
    metric = (shap_summary or {}).get("metric_name", "Metric")
    family = (shap_summary or {}).get("model_family", "Model")
    title = f"Global SHAP Feature Importance — {metric} ({family})"

    global_map = (shap_summary or {}).get("global_mean_abs_shap")
    if not isinstance(global_map, dict) or not global_map:
        return _empty_shap_figure(title)

    items = sorted(global_map.items(), key=lambda kv: float(kv[1]), reverse=True)[
        :top_k
    ]
    items_asc = list(reversed(items))
    features = [k for k, _ in items_asc]
    importances = [float(v) for _, v in items_asc]

    fig = go.Figure(
        go.Bar(
            x=importances,
            y=features,
            orientation="h",
            name="mean(|SHAP|)",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Mean |SHAP Value| (Impact on +24h Forecast)",
        yaxis_title="Feature",
        height=380,
        margin={"l": 160, "r": 25, "t": 50, "b": 40},
    )
    return fig


def build_local_shap_waterfall_figure(
    shap_summary: dict[str, Any] | None,
    *,
    top_k: int = 10,
) -> go.Figure:
    """Build local directional SHAP contribution chart for the latest forecast (R9, R10)."""
    metric = (shap_summary or {}).get("metric_name", "Metric")
    family = (shap_summary or {}).get("model_family", "Model")
    title = f"Latest Forecast Local SHAP Contributions — {metric} ({family})"

    local_map = (shap_summary or {}).get("local_latest_shap")
    if not isinstance(local_map, dict) or not local_map:
        return _empty_shap_figure(title)

    val_map = (shap_summary or {}).get("local_latest_feature_values") or {}
    items = sorted(
        local_map.items(), key=lambda kv: abs(float(kv[1])), reverse=True
    )[:top_k]
    items_asc = list(reversed(items))

    labels = [
        f"{feat} ({val_map.get(feat, 'n/a')})" if feat in val_map else feat
        for feat, _ in items_asc
    ]
    contribs = [float(v) for _, v in items_asc]
    colors = ["#d62728" if v >= 0 else "#1f77b4" for v in contribs]

    fig = go.Figure(
        go.Bar(
            x=contribs,
            y=labels,
            orientation="h",
            marker_color=colors,
            name="SHAP contribution",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="SHAP Contribution (+ pushes forecast higher / - pushes lower)",
        yaxis_title="Feature (Current Value)",
        height=380,
        margin={"l": 190, "r": 25, "t": 50, "b": 40},
    )
    return fig
