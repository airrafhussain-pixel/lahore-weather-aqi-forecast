"""Data ingestion clients, US-EPA AQI converter, and validated schemas (R1, R2, R3, R4)."""

from src.ingestion.aqi_converter import AQIBreakdown, compute_us_epa_aqi
from src.ingestion.clients import (
    AQICNClient,
    OpenMeteoClient,
    OpenWeatherClient,
    fetch_all_live_sources,
)
from src.ingestion.http_client import AuthenticationAPIError, IngestionAPIError
from src.ingestion.schemas import (
    AQICNRecord,
    LiveIngestionBundle,
    OpenMeteoRecord,
    OpenWeatherRecord,
)

__all__ = [
    "AQIBreakdown",
    "AQICNClient",
    "AQICNRecord",
    "AuthenticationAPIError",
    "IngestionAPIError",
    "LiveIngestionBundle",
    "OpenMeteoClient",
    "OpenMeteoRecord",
    "OpenWeatherClient",
    "OpenWeatherRecord",
    "compute_us_epa_aqi",
    "fetch_all_live_sources",
]
