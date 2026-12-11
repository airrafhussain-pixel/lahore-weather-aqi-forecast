"""Multi-source fusion, zero-leakage causal imputation, feature engineering, and +24h targets (R2-R4)."""

from src.features.engineering import engineer_features, wrapped_angle_diff_deg
from src.features.fusion import (
    RAW_OBSERVATION_COLUMNS,
    deduplicate_and_align_hourly_grid,
    fuse_historical_records,
    fuse_live_bundle,
)
from src.features.imputation import LAHORE_COLD_START_DEFAULTS, impute_causal
from src.features.pipeline import (
    append_live_bundle_and_build_features,
    run_feature_pipeline,
)
from src.features.targets import (
    RAIN_OCCURRENCE_THRESHOLD_MM,
    SUPERVISED_TARGET_COLUMNS,
    add_24h_targets,
    split_training_and_live_inference,
)

__all__ = [
    "LAHORE_COLD_START_DEFAULTS",
    "RAIN_OCCURRENCE_THRESHOLD_MM",
    "RAW_OBSERVATION_COLUMNS",
    "SUPERVISED_TARGET_COLUMNS",
    "add_24h_targets",
    "append_live_bundle_and_build_features",
    "deduplicate_and_align_hourly_grid",
    "engineer_features",
    "fuse_historical_records",
    "fuse_live_bundle",
    "impute_causal",
    "run_feature_pipeline",
    "split_training_and_live_inference",
    "wrapped_angle_diff_deg",
]
