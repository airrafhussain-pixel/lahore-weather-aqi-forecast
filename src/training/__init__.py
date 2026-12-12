"""Multi-family model training, evaluation metrics, chronological splitting, and Hopsworks Registry (R5)."""

from src.training.metrics import EvaluationMetrics, compute_regression_metrics
from src.training.models import (
    MODEL_FAMILIES,
    BaseMetricForecaster,
    CircularWindDirectionForecaster,
    Naive24hBaseline,
    PyTorchLSTMForecaster,
    RandomForestForecaster,
    RidgeForecaster,
    SARIMAXForecaster,
    build_candidate_forecasters,
)
from src.training.registry import (
    HopsworksModelRegistryClient,
    ModelRegistryError,
    PromotionDecision,
    RegisteredModelBundle,
    compute_training_reference_stats,
)
from src.training.split import (
    InsufficientTrainingDataError,
    chronological_train_val_split,
    select_feature_columns,
)

__all__ = [
    "BaseMetricForecaster",
    "CircularWindDirectionForecaster",
    "EvaluationMetrics",
    "HopsworksModelRegistryClient",
    "InsufficientTrainingDataError",
    "MODEL_FAMILIES",
    "ModelRegistryError",
    "Naive24hBaseline",
    "PromotionDecision",
    "PyTorchLSTMForecaster",
    "RandomForestForecaster",
    "RegisteredModelBundle",
    "RidgeForecaster",
    "SARIMAXForecaster",
    "build_candidate_forecasters",
    "chronological_train_val_split",
    "compute_regression_metrics",
    "compute_training_reference_stats",
    "select_feature_columns",
]
