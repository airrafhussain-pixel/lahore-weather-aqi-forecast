"""Multi-family 24-hour forecasters: Naive baseline, SARIMAX, Ridge, Random Forest, PyTorch LSTM (R5)."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn

from src.config import clip_metric_value, get_metric_spec

MODEL_FAMILIES: tuple[str, ...] = (
    "sarimax",
    "ridge",
    "random_forest",
    "pytorch_lstm",
)


def _target_col_for_metric(metric_name: str) -> str:
    return f"target_{metric_name}"


class _TrainOnlyPreprocessor:
    """Leak-free median imputer + optional standard scaler fit strictly on training features."""

    def __init__(self, *, scale: bool = True) -> None:
        self.scale = scale
        self.medians_: np.ndarray | None = None
        self.scaler_: StandardScaler | None = StandardScaler() if scale else None

    def fit(self, X: np.ndarray) -> "_TrainOnlyPreprocessor":
        arr = np.asarray(X, dtype="float64")
        arr_clean = np.where(np.isfinite(arr), arr, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(arr_clean, axis=0)
        self.medians_ = np.where(np.isfinite(med), med, 0.0)
        imputed = self._impute(arr_clean)
        if self.scaler_ is not None:
            self.scaler_.fit(imputed)
        return self

    def _impute(self, arr: np.ndarray) -> np.ndarray:
        assert self.medians_ is not None
        clean = np.where(np.isfinite(arr), arr, np.nan)
        inds = np.where(np.isnan(clean))
        out = clean.copy()
        if inds[0].size > 0:
            out[inds] = np.take(self.medians_, inds[1])
        return out

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype="float64")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        imputed = self._impute(arr)
        if self.scaler_ is not None:
            return self.scaler_.transform(imputed)
        return imputed

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class BaseMetricForecaster(ABC):
    """Uniform interface across statistical, classical ML, and deep learning forecasters."""

    family_name: str = "base"

    def __init__(
        self,
        metric_name: str,
        feature_columns: list[str],
        *,
        target_column: str | None = None,
        clip_outputs: bool = True,
    ) -> None:
        get_metric_spec(metric_name)
        self.metric_name = metric_name
        self.feature_columns = list(feature_columns)
        self.target_column = target_column or _target_col_for_metric(metric_name)
        self.clip_outputs = clip_outputs

    def _extract_X(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise KeyError(f"Input DataFrame missing required features: {missing[:5]}")
        return df[self.feature_columns].to_numpy(dtype="float64")

    def _extract_y(self, df: pd.DataFrame) -> np.ndarray:
        if self.target_column not in df.columns:
            raise KeyError(f"Training DataFrame missing target column {self.target_column!r}")
        y = pd.to_numeric(df[self.target_column], errors="coerce").to_numpy(dtype="float64")
        if not np.all(np.isfinite(y)):
            raise ValueError(f"Target column {self.target_column!r} contains NaN/Inf values.")
        return y

    def _postprocess(self, preds: np.ndarray) -> np.ndarray:
        arr = np.asarray(preds, dtype="float64").reshape(-1)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        if not self.clip_outputs:
            return arr
        return np.array(
            [clip_metric_value(self.metric_name, float(v)) for v in arr],
            dtype="float64",
        )

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseMetricForecaster":
        """Fit model parameters strictly on `train_df`."""

    @abstractmethod
    def predict_tabular_matrix(self, X: np.ndarray) -> np.ndarray:
        """Predict from raw numeric matrix `X` (`shape=(n_samples, n_features)`) for inference & SHAP."""

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Generate range-validated +24h predictions for `df`."""
        X = self._extract_X(df)
        return self.predict_tabular_matrix(X)

    def predict_for_shap(self, X: np.ndarray) -> np.ndarray:
        """Row-independent prediction callable for SHAP counterfactual batches."""
        return self.predict_tabular_matrix(X)


# =============================================================================
# 0. NAIVE 24-HOUR PERSISTENCE BASELINE (R5)
# =============================================================================
class Naive24hBaseline(BaseMetricForecaster):
    """Predicts current observation `x_t` as the forecast for `t + 24h` (24h persistence)."""

    family_name = "naive_24h"

    def __init__(self, metric_name: str, feature_columns: list[str]) -> None:
        super().__init__(metric_name, feature_columns)
        if metric_name not in self.feature_columns:
            raise ValueError(
                f"Naive24hBaseline requires current metric column {metric_name!r} in feature_columns."
            )
        self._col_idx = self.feature_columns.index(metric_name)
        self._fallback_median: float = 0.0

    def fit(self, train_df: pd.DataFrame) -> "Naive24hBaseline":
        X = self._extract_X(train_df)
        col_vals = X[:, self._col_idx]
        finite = col_vals[np.isfinite(col_vals)]
        self._fallback_median = float(np.median(finite)) if finite.size > 0 else 0.0
        return self

    def predict_tabular_matrix(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype="float64")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        raw = arr[:, self._col_idx]
        filled = np.where(np.isfinite(raw), raw, self._fallback_median)
        return self._postprocess(filled)


# =============================================================================
# 1. STATISTICAL FAMILY: SARIMAX (statsmodels)
# =============================================================================
class SARIMAXForecaster(BaseMetricForecaster):
    """SARIMAX state-space forecaster with compact exogenous diurnal & lag drivers (R1, R5)."""

    family_name = "sarimax"

    def __init__(
        self,
        metric_name: str,
        feature_columns: list[str],
        *,
        order: tuple[int, int, int] = (1, 0, 0),
        target_column: str | None = None,
        clip_outputs: bool = True,
    ) -> None:
        super().__init__(
            metric_name,
            feature_columns,
            target_column=target_column,
            clip_outputs=clip_outputs,
        )
        self.order = order
        self._exog_indices: list[int] = self._select_exog_indices()
        self._prep = _TrainOnlyPreprocessor(scale=True)
        self._fallback_ridge: Ridge | None = None
        self._sarimax_params: dict[str, Any] | None = None
        self._constant_value: float | None = None

    def _select_exog_indices(self) -> list[int]:
        preferred = [
            self.metric_name,
            f"{self.metric_name}_lag_24h",
            f"{self.metric_name}_roll_mean_24h",
            "hour_sin",
            "hour_cos",
            "wind_dir_sin",
            "wind_dir_cos",
        ]
        idxs = [
            self.feature_columns.index(c)
            for c in preferred
            if c in self.feature_columns
        ]
        if not idxs:
            idxs = list(range(min(5, len(self.feature_columns))))
        return idxs

    def fit(self, train_df: pd.DataFrame) -> "SARIMAXForecaster":
        X = self._extract_X(train_df)[:, self._exog_indices]
        y = self._extract_y(train_df)
        X_scaled = self._prep.fit_transform(X)
        # Add intercept column explicitly so state-space exog captures level cleanly.
        X_aug = np.column_stack([np.ones(len(X_scaled)), X_scaled])

        if float(np.std(y)) < 1e-10:
            self._constant_value = float(y[0])
            self._sarimax_params = None
            return self

        self._constant_value = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    endog=y,
                    exog=X_aug,
                    order=self.order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                res = model.fit(disp=False, maxiter=75)
            # Store lightweight fitted exog beta & AR(1) residual state so joblib bundles stay tiny
            # (<20 KB instead of 50 MB full state-space smoother matrices) and fast for SHAP!
            n_exog = X_aug.shape[1]
            exog_beta = np.asarray(res.params[:n_exog], dtype="float64")
            ar_phi = (
                float(res.params[n_exog])
                if (self.order[0] >= 1 and len(res.params) > n_exog)
                else 0.0
            )
            last_resid = float(y[-1] - float(X_aug[-1] @ exog_beta))
            if not (np.all(np.isfinite(exog_beta)) and np.isfinite(ar_phi)):
                raise ValueError("Non-finite SARIMAX parameters")
            self._sarimax_params = {
                "exog_beta": exog_beta,
                "ar_phi": float(np.clip(ar_phi, -0.98, 0.98)),
                "last_resid": last_resid,
            }
            self._fallback_ridge = None
        except Exception:  # noqa: BLE001
            self._sarimax_params = None
            self._fallback_ridge = Ridge(alpha=1.0, random_state=42).fit(X_scaled, y)

        return self

    def predict_tabular_matrix(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype="float64")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self._constant_value is not None:
            return self._postprocess(np.full(len(arr), self._constant_value))

        X_sub = self._prep.transform(arr[:, self._exog_indices])
        if self._sarimax_params is not None:
            X_aug = np.column_stack([np.ones(len(X_sub)), X_sub])
            beta = self._sarimax_params["exog_beta"]
            phi = self._sarimax_params["ar_phi"]
            last_resid = self._sarimax_params["last_resid"]
            steps = np.arange(1, len(X_aug) + 1, dtype="float64")
            ar_decay = (phi**steps) * last_resid
            raw_preds = (X_aug @ beta) + ar_decay
            return self._postprocess(raw_preds)

        assert self._fallback_ridge is not None
        return self._postprocess(self._fallback_ridge.predict(X_sub))

    def predict_for_shap(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype="float64")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self._constant_value is not None:
            return self._postprocess(np.full(len(arr), self._constant_value))
        X_sub = self._prep.transform(arr[:, self._exog_indices])
        if self._sarimax_params is not None:
            X_aug = np.column_stack([np.ones(len(X_sub)), X_sub])
            beta = self._sarimax_params["exog_beta"]
            one_step_ar = self._sarimax_params["ar_phi"] * self._sarimax_params["last_resid"]
            return self._postprocess((X_aug @ beta) + one_step_ar)
        assert self._fallback_ridge is not None
        return self._postprocess(self._fallback_ridge.predict(X_sub))


# =============================================================================
# 2A. CLASSICAL ML FAMILY: RIDGE REGRESSION (scikit-learn)
# =============================================================================
class RidgeForecaster(BaseMetricForecaster):
    """L2-regularized linear Ridge forecaster with leak-free scaling (R1, R5)."""

    family_name = "ridge"

    def __init__(
        self,
        metric_name: str,
        feature_columns: list[str],
        *,
        alpha: float = 2.0,
        target_column: str | None = None,
        clip_outputs: bool = True,
    ) -> None:
        super().__init__(
            metric_name,
            feature_columns,
            target_column=target_column,
            clip_outputs=clip_outputs,
        )
        self.alpha = alpha
        self._prep = _TrainOnlyPreprocessor(scale=True)
        self.estimator_ = Ridge(alpha=self.alpha, random_state=42)

    def fit(self, train_df: pd.DataFrame) -> "RidgeForecaster":
        X_scaled = self._prep.fit_transform(self._extract_X(train_df))
        y = self._extract_y(train_df)
        self.estimator_.fit(X_scaled, y)
        return self

    def predict_tabular_matrix(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self._prep.transform(X)
        return self._postprocess(self.estimator_.predict(X_scaled))


# =============================================================================
# 2B. CLASSICAL ML FAMILY: RANDOM FOREST (scikit-learn)
# =============================================================================
class RandomForestForecaster(BaseMetricForecaster):
    """Non-linear Random Forest ensemble forecaster (R1, R5)."""

    family_name = "random_forest"

    def __init__(
        self,
        metric_name: str,
        feature_columns: list[str],
        *,
        n_estimators: int = 80,
        max_depth: int = 8,
        target_column: str | None = None,
        clip_outputs: bool = True,
    ) -> None:
        super().__init__(
            metric_name,
            feature_columns,
            target_column=target_column,
            clip_outputs=clip_outputs,
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self._prep = _TrainOnlyPreprocessor(scale=False)
        self.estimator_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        )

    def fit(self, train_df: pd.DataFrame) -> "RandomForestForecaster":
        X_clean = self._prep.fit_transform(self._extract_X(train_df))
        y = self._extract_y(train_df)
        self.estimator_.fit(X_clean, y)
        return self

    def predict_tabular_matrix(self, X: np.ndarray) -> np.ndarray:
        X_clean = self._prep.transform(X)
        return self._postprocess(self.estimator_.predict(X_clean))


# =============================================================================
# 3. DEEP LEARNING FAMILY: PYTORCH CPU LSTM (R1, R5)
# =============================================================================
class _LSTMNet(nn.Module):
    def __init__(
        self, input_size: int, hidden_size: int, *, sigmoid_head: bool = False
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)
        self.sigmoid_head = sigmoid_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        pred = self.head(last_hidden).squeeze(-1)
        if self.sigmoid_head:
            pred = torch.sigmoid(pred)
        return pred


def _build_causal_sequences(X_scaled: np.ndarray, seq_len: int) -> np.ndarray:
    """Construct causal sliding windows `[t - seq_len + 1 .. t]`, padding prefix with row 0."""
    n, d = X_scaled.shape
    padded = np.vstack([np.repeat(X_scaled[:1], seq_len - 1, axis=0), X_scaled])
    seqs = np.empty((n, seq_len, d), dtype="float32")
    for i in range(n):
        seqs[i] = padded[i : i + seq_len]
    return seqs


class PyTorchLSTMForecaster(BaseMetricForecaster):
    """Causal sliding-window PyTorch CPU LSTM forecaster (R1, R5)."""

    family_name = "pytorch_lstm"

    def __init__(
        self,
        metric_name: str,
        feature_columns: list[str],
        *,
        seq_len: int = 6,
        hidden_size: int = 24,
        epochs: int = 25,
        lr: float = 3e-3,
        batch_size: int = 32,
        target_column: str | None = None,
        clip_outputs: bool = True,
    ) -> None:
        super().__init__(
            metric_name,
            feature_columns,
            target_column=target_column,
            clip_outputs=clip_outputs,
        )
        self.seq_len = max(2, seq_len)
        self.hidden_size = hidden_size
        self.epochs = max(1, epochs)
        self.lr = lr
        self.batch_size = batch_size
        self._is_prob = (
            self.metric_name == "rain_prob" and self.target_column == "target_rain_prob"
        )
        self._prep = _TrainOnlyPreprocessor(scale=True)
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._state_dict: dict[str, Any] | None = None

    def _instantiate_net(self) -> _LSTMNet:
        return _LSTMNet(
            input_size=len(self.feature_columns),
            hidden_size=self.hidden_size,
            sigmoid_head=self._is_prob,
        )

    def fit(self, train_df: pd.DataFrame) -> "PyTorchLSTMForecaster":
        torch.manual_seed(42)
        np.random.seed(42)

        X_scaled = self._prep.fit_transform(self._extract_X(train_df))
        y = self._extract_y(train_df)

        if self._is_prob:
            self._y_mean = 0.0
            self._y_std = 1.0
            y_norm = np.clip(y, 0.0, 1.0).astype("float32")
            loss_fn: nn.Module = nn.BCELoss()
        else:
            self._y_mean = float(np.mean(y))
            std_val = float(np.std(y))
            self._y_std = std_val if std_val > 1e-8 else 1.0
            y_norm = ((y - self._y_mean) / self._y_std).astype("float32")
            loss_fn = nn.MSELoss()

        seqs = _build_causal_sequences(X_scaled, self.seq_len)
        x_tensor = torch.from_numpy(seqs)
        y_tensor = torch.from_numpy(y_norm)

        net = self._instantiate_net()
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)

        n = len(x_tensor)
        for _ in range(self.epochs):
            for start in range(0, n, self.batch_size):
                xb = x_tensor[start : start + self.batch_size]
                yb = y_tensor[start : start + self.batch_size]
                optimizer.zero_grad()
                out = net(xb)
                loss = loss_fn(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()

        self._state_dict = {
            k: v.detach().cpu().clone() for k, v in net.state_dict().items()
        }
        return self

    def predict_tabular_matrix(self, X: np.ndarray) -> np.ndarray:
        if self._state_dict is None:
            raise RuntimeError("PyTorchLSTMForecaster must be fit before predict.")
        X_scaled = self._prep.transform(X)
        seqs = _build_causal_sequences(X_scaled, self.seq_len)

        net = self._instantiate_net()
        net.load_state_dict(self._state_dict)
        net.eval()
        with torch.no_grad():
            preds_norm = net(torch.from_numpy(seqs)).cpu().numpy()

        preds = (
            preds_norm
            if self._is_prob
            else (preds_norm * self._y_std + self._y_mean)
        )
        return self._postprocess(preds)

    def predict_for_shap(self, X: np.ndarray) -> np.ndarray:
        if self._state_dict is None:
            raise RuntimeError("PyTorchLSTMForecaster must be fit before predict.")
        X_scaled = self._prep.transform(X)
        # Repeat each counterfactual row independently across `seq_len` so SHAP samples never bleed.
        seqs = np.repeat(
            X_scaled[:, np.newaxis, :].astype("float32"), self.seq_len, axis=1
        )
        net = self._instantiate_net()
        net.load_state_dict(self._state_dict)
        net.eval()
        with torch.no_grad():
            preds_norm = net(torch.from_numpy(seqs)).cpu().numpy()
        preds = (
            preds_norm
            if self._is_prob
            else (preds_norm * self._y_std + self._y_mean)
        )
        return self._postprocess(preds)


# =============================================================================
# CIRCULAR WIND DIRECTION WRAPPER (FITS SIN & COS FOR ANY FAMILY) (R2, R5)
# =============================================================================
class CircularWindDirectionForecaster(BaseMetricForecaster):
    """Models circular `wind_dir_deg` via `(sin(theta), cos(theta))` sub-models."""

    def __init__(
        self,
        family: str,
        feature_columns: list[str],
        *,
        lstm_epochs: int = 25,
    ) -> None:
        super().__init__("wind_dir_deg", feature_columns)
        self.family_name = family
        self.sin_model = _instantiate_scalar_family(
            family,
            metric_name="wind_dir_deg",
            feature_columns=feature_columns,
            target_column="target_wind_dir_sin",
            clip_outputs=False,
            lstm_epochs=lstm_epochs,
        )
        self.cos_model = _instantiate_scalar_family(
            family,
            metric_name="wind_dir_deg",
            feature_columns=feature_columns,
            target_column="target_wind_dir_cos",
            clip_outputs=False,
            lstm_epochs=lstm_epochs,
        )

    def fit(self, train_df: pd.DataFrame) -> "CircularWindDirectionForecaster":
        self.sin_model.fit(train_df)
        self.cos_model.fit(train_df)
        return self

    def predict_tabular_matrix(self, X: np.ndarray) -> np.ndarray:
        pred_sin = self.sin_model.predict_tabular_matrix(X)
        pred_cos = self.cos_model.predict_tabular_matrix(X)
        norms = np.hypot(pred_sin, pred_cos)
        deg = (np.rad2deg(np.arctan2(pred_sin, pred_cos))) % 360.0
        deg = np.where(norms < 1e-8, 0.0, deg)
        return self._postprocess(deg)

    def predict_for_shap(self, X: np.ndarray) -> np.ndarray:
        pred_sin = self.sin_model.predict_for_shap(X)
        pred_cos = self.cos_model.predict_for_shap(X)
        norms = np.hypot(pred_sin, pred_cos)
        deg = (np.rad2deg(np.arctan2(pred_sin, pred_cos))) % 360.0
        deg = np.where(norms < 1e-8, 0.0, deg)
        return self._postprocess(deg)


def _instantiate_scalar_family(
    family: str,
    *,
    metric_name: str,
    feature_columns: list[str],
    target_column: str | None = None,
    clip_outputs: bool = True,
    lstm_epochs: int = 25,
) -> BaseMetricForecaster:
    if family == "sarimax":
        return SARIMAXForecaster(
            metric_name,
            feature_columns,
            target_column=target_column,
            clip_outputs=clip_outputs,
        )
    if family == "ridge":
        return RidgeForecaster(
            metric_name,
            feature_columns,
            target_column=target_column,
            clip_outputs=clip_outputs,
        )
    if family == "random_forest":
        return RandomForestForecaster(
            metric_name,
            feature_columns,
            target_column=target_column,
            clip_outputs=clip_outputs,
        )
    if family == "pytorch_lstm":
        return PyTorchLSTMForecaster(
            metric_name,
            feature_columns,
            epochs=lstm_epochs,
            target_column=target_column,
            clip_outputs=clip_outputs,
        )
    raise ValueError(f"Unknown model family {family!r}. Valid: {list(MODEL_FAMILIES)}")


def build_candidate_forecasters(
    metric_name: str,
    feature_columns: list[str],
    *,
    lstm_epochs: int = 25,
) -> dict[str, BaseMetricForecaster]:
    """Instantiate all four competing model families for `metric_name` (R5)."""
    spec = get_metric_spec(metric_name)
    if spec.circular:
        return {
            fam: CircularWindDirectionForecaster(
                fam, feature_columns, lstm_epochs=lstm_epochs
            )
            for fam in MODEL_FAMILIES
        }
    return {
        fam: _instantiate_scalar_family(
            fam,
            metric_name=metric_name,
            feature_columns=feature_columns,
            lstm_epochs=lstm_epochs,
        )
        for fam in MODEL_FAMILIES
    }
