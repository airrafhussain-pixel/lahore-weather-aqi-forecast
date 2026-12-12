"""Standard and circular RMSE, MAE, and R2 evaluation metrics (R2, R5, Rule 5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.features.engineering import wrapped_angle_diff_deg


@dataclass(frozen=True)
class EvaluationMetrics:
    """Validation metrics required by R5 for every forecasted target."""

    rmse: float
    mae: float
    r2: float

    def to_dict(self) -> dict[str, float]:
        return {
            "val_rmse": round(float(self.rmse), 6),
            "val_mae": round(float(self.mae), 6),
            "val_r2": round(float(self.r2), 6),
        }


def compute_regression_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    *,
    circular: bool = False,
) -> EvaluationMetrics:
    """Compute RMSE, MAE, and R2 (using wrapped angular residuals in [-180, 180) if `circular=True`)."""
    yt = np.asarray(y_true, dtype="float64").reshape(-1)
    yp = np.asarray(y_pred, dtype="float64").reshape(-1)

    if yt.size == 0 or yp.size == 0:
        raise ValueError("y_true and y_pred must be non-empty.")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape} vs y_pred={yp.shape}")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("y_true and y_pred must contain only finite values.")

    if circular:
        residuals = np.asarray(wrapped_angle_diff_deg(yp, yt), dtype="float64")
        rad = np.deg2rad(yt)
        mean_sin = float(np.mean(np.sin(rad)))
        mean_cos = float(np.mean(np.cos(rad)))
        mean_angle = (
            float(math.degrees(math.atan2(mean_sin, mean_cos)) % 360.0)
            if math.hypot(mean_sin, mean_cos) > 1e-12
            else 0.0
        )
        baseline_dev = np.asarray(
            wrapped_angle_diff_deg(yt, mean_angle), dtype="float64"
        )
        ss_tot = float(np.sum(baseline_dev**2))
    else:
        residuals = yp - yt
        mean_y = float(np.mean(yt))
        ss_tot = float(np.sum((yt - mean_y) ** 2))

    mse = float(np.mean(residuals**2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))
    ss_res = float(np.sum(residuals**2))

    if ss_tot < 1e-12:
        # Constant validation ground truth (e.g. zero rain throughout a dry validation window).
        r2 = 1.0 if ss_res < 1e-12 else 0.0
    else:
        r2 = float(1.0 - (ss_res / ss_tot))

    return EvaluationMetrics(rmse=rmse, mae=mae, r2=r2)
