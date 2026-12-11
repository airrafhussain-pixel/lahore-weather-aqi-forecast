"""Hopsworks Serverless Feature Store integration with idempotent upserts and secret redaction."""

from src.feature_store.hopsworks_client import (
    HOURLY_FEATURES_FG_NAME,
    HOURLY_FEATURES_FG_VERSION,
    RAW_OBSERVATIONS_FG_NAME,
    RAW_OBSERVATIONS_FG_VERSION,
    FeatureStoreError,
    HopsworksFeatureStoreClient,
    prepare_dataframe_for_hopsworks,
)

__all__ = [
    "FeatureStoreError",
    "HOURLY_FEATURES_FG_NAME",
    "HOURLY_FEATURES_FG_VERSION",
    "HopsworksFeatureStoreClient",
    "RAW_OBSERVATIONS_FG_NAME",
    "RAW_OBSERVATIONS_FG_VERSION",
    "prepare_dataframe_for_hopsworks",
]
