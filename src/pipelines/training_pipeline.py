"""Daily and drift-triggered multi-family model training & Registry promotion pipeline (R5, R10)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Iterable

from src.analytics.explainability import compute_shap_explanation
from src.config import FORECAST_HORIZON_HOURS, TARGET_COLUMNS, Settings, get_metric_spec
from src.feature_store.hopsworks_client import HopsworksFeatureStoreClient
from src.security.redaction import redact_exception
from src.training.metrics import EvaluationMetrics, compute_regression_metrics
from src.training.models import Naive24hBaseline, build_candidate_forecasters
from src.training.registry import (
    HopsworksModelRegistryClient,
    PromotionDecision,
    compute_training_reference_stats,
)
from src.training.split import chronological_train_val_split, select_feature_columns


@dataclass(frozen=True)
class MetricTrainingOutcome:
    """Benchmarking, SHAP, and Model Registry promotion outcome for one target metric."""

    metric_name: str
    naive_baseline_metrics: dict[str, float]
    candidate_metrics: dict[str, dict[str, float]]
    best_family: str
    best_metrics: dict[str, float]
    promotion: PromotionDecision
    shap_summary: dict[str, object] = field(default_factory=dict)
    family_errors: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingPipelineSummary:
    """Structured summary across all trained Lahore metrics."""

    train_rows: int
    val_rows: int
    feature_count: int
    outcomes: dict[str, MetricTrainingOutcome]


def run_training_pipeline(
    settings: Settings | None = None,
    *,
    store_client: HopsworksFeatureStoreClient | None = None,
    registry_client: HopsworksModelRegistryClient | None = None,
    metrics_to_train: Iterable[str] = TARGET_COLUMNS,
    val_fraction: float = 0.2,
    embargo_hours: int = FORECAST_HORIZON_HOURS,
    min_train_rows: int = 24,
    min_val_rows: int = 8,
    lstm_epochs: int = 25,
    require_beat_naive_baseline: bool = True,
) -> TrainingPipelineSummary:
    """Train SARIMAX, Ridge, Random Forest, and PyTorch LSTM per metric and promote winners (R5)."""
    cfg = settings if settings is not None else Settings.from_env()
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

    train_ready_df, _ = fs_client.read_training_and_inference_splits()
    train_df, val_df = chronological_train_val_split(
        train_ready_df,
        val_fraction=val_fraction,
        embargo_hours=embargo_hours,
        min_train_rows=min_train_rows,
        min_val_rows=min_val_rows,
    )
    feature_cols = select_feature_columns(train_df)
    ref_stats = compute_training_reference_stats(train_df, feature_cols)

    outcomes: dict[str, MetricTrainingOutcome] = {}

    for metric in metrics_to_train:
        spec = get_metric_spec(metric)
        y_val = val_df[f"target_{metric}"].to_numpy(dtype="float64")

        # 1. Naive 24-hour persistence baseline (`y_hat_{t+24} = x_t`).
        naive_model = Naive24hBaseline(metric, feature_cols).fit(train_df)
        naive_preds = naive_model.predict(val_df)
        naive_eval = compute_regression_metrics(
            y_val, naive_preds, circular=spec.circular
        )

        # 2. Competing learned families: SARIMAX, Ridge, Random Forest, PyTorch LSTM.
        candidates = build_candidate_forecasters(
            metric, feature_cols, lstm_epochs=lstm_epochs
        )
        eval_by_family: dict[str, EvaluationMetrics] = {}
        fitted_by_family = {}
        family_errors: dict[str, str] = {}

        for fam_name, model in candidates.items():
            try:
                model.fit(train_df)
                preds = model.predict(val_df)
                eval_by_family[fam_name] = compute_regression_metrics(
                    y_val, preds, circular=spec.circular
                )
                fitted_by_family[fam_name] = model
            except Exception as exc:  # noqa: BLE001
                family_errors[fam_name] = redact_exception(exc)

        if not eval_by_family:
            raise RuntimeError(
                f"All candidate model families failed for {metric!r}: {family_errors}"
            )

        best_family = min(eval_by_family, key=lambda k: eval_by_family[k].rmse)
        best_eval = eval_by_family[best_family]
        best_forecaster = fitted_by_family[best_family]

        all_metrics_dict = {
            "naive_24h": naive_eval.to_dict(),
            **{fam: ev.to_dict() for fam, ev in eval_by_family.items()},
        }

        # 3. SHAP explainability on the winning model family (R10).
        shap_res = compute_shap_explanation(best_forecaster, train_df, val_df)
        shap_dict = shap_res.to_dict()

        # 4. Conditional Model Registry promotion (R5).
        promotion = reg_client.register_if_better(
            metric_name=metric,
            forecaster=best_forecaster,
            val_metrics=best_eval,
            naive_metrics=naive_eval,
            all_candidate_metrics=all_metrics_dict,
            training_reference_stats=ref_stats,
            shap_summary=shap_dict,
            require_beat_naive_baseline=require_beat_naive_baseline,
        )

        outcomes[metric] = MetricTrainingOutcome(
            metric_name=metric,
            naive_baseline_metrics=naive_eval.to_dict(),
            candidate_metrics=all_metrics_dict,
            best_family=best_family,
            best_metrics=best_eval.to_dict(),
            promotion=promotion,
            shap_summary=shap_dict,
            family_errors=family_errors,
        )

    return TrainingPipelineSummary(
        train_rows=len(train_df),
        val_rows=len(val_df),
        feature_count=len(feature_cols),
        outcomes=outcomes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Lahore +24h weather & AQI models."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Training epochs for PyTorch LSTM candidate models.",
    )
    args = parser.parse_args()
    summary = run_training_pipeline(lstm_epochs=args.epochs)
    for m, out in summary.outcomes.items():
        print(
            f"[training_pipeline] metric={m} winner={out.best_family} "
            f"val_rmse={out.best_metrics['val_rmse']:.4f} "
            f"naive_rmse={out.naive_baseline_metrics['val_rmse']:.4f} "
            f"promoted={out.promotion.promoted} ver={out.promotion.registered_version}"
        )


if __name__ == "__main__":
    main()
