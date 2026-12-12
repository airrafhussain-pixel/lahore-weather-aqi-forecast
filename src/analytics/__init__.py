"""Pre-modeling Exploratory Data Analysis (EDA) and SHAP explainability utilities (R9, R10)."""

from src.analytics.eda import (
    COMPASS_SECTORS,
    build_correlation_heatmap_figure,
    build_diurnal_profile_figure,
    build_metric_timeseries_figure,
    build_missingness_figure,
    build_wind_rose_figure,
    compute_eda_report,
)
from src.analytics.explainability import (
    SHAPExplanationSummary,
    build_global_shap_bar_figure,
    build_local_shap_waterfall_figure,
    compute_shap_explanation,
)

__all__ = [
    "COMPASS_SECTORS",
    "SHAPExplanationSummary",
    "build_correlation_heatmap_figure",
    "build_diurnal_profile_figure",
    "build_global_shap_bar_figure",
    "build_local_shap_waterfall_figure",
    "build_metric_timeseries_figure",
    "build_missingness_figure",
    "build_wind_rose_figure",
    "compute_eda_report",
    "compute_shap_explanation",
]
