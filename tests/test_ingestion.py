"""Comprehensive mocked unit tests for data ingestion and US-EPA AQI conversion (R1-R4, Rule 5)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

import pytest
import requests
from pydantic import SecretStr

from src.config import Settings
from src.ingestion.aqi_converter import compute_us_epa_aqi
from src.ingestion.clients import (
    AQICNClient,
    OpenMeteoClient,
    OpenWeatherClient,
    fetch_all_live_sources,
)
from src.ingestion.http_client import (
    AuthenticationAPIError,
    IngestionAPIError,
    fetch_json,
)


class _FakeResponse:
    """Lightweight fake `requests.Response` for deterministic offline testing."""

    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        text: str | None = None,
        invalid_json: bool = False,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self._invalid_json = invalid_json
        if text is not None:
            self.text = text
        elif json_data is not None:
            self.text = json.dumps(json_data)
        else:
            self.text = ""

    def json(self) -> Any:
        if self._invalid_json:
            raise ValueError("Invalid JSON")
        return self._json_data


class _ScriptedSession:
    """Scripted `requests.Session` substitute returning queued responses or raising exceptions."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(
        self, url: str, params: dict[str, Any] | None = None, timeout: float = 15.0
    ) -> _FakeResponse:
        self.calls.append((url, params))
        if callable(self._handler):
            return self._handler(url, params)
        nxt = self._handler.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def close(self) -> None:
        pass


# =============================================================================
# 1 & 2. US-EPA AQI BREAKPOINTS, MULTI-POLLUTANT MAX & NO 1-5 SCALE MIXING
# =============================================================================
@pytest.mark.parametrize(
    ("pm25_ugm3", "expected_aqi"),
    [
        (0.0, 0.0),
        (12.0, 50.0),
        (12.1, 51.0),
        (35.4, 100.0),
        (55.4, 150.0),
        (150.4, 200.0),
        (250.4, 300.0),
        (350.4, 400.0),
        (500.4, 500.0),
    ],
)
def test_us_epa_pm25_exact_breakpoints(pm25_ugm3: float, expected_aqi: float) -> None:
    res = compute_us_epa_aqi(pm2_5=pm25_ugm3)
    assert res.aqi == expected_aqi
    assert res.dominant_pollutant == "pm2_5"


def test_us_epa_severe_lahore_smog_extrapolation_and_dominant_pollutant() -> None:
    # Severe winter Lahore PM2.5 > 500.4 ug/m^3 extrapolates > 500 and caps at 1000.
    severe = compute_us_epa_aqi(pm2_5=620.0, pm10=300.0)
    assert severe.aqi is not None and 500.0 < severe.aqi <= 1000.0
    assert severe.dominant_pollutant == "pm2_5"

    extreme = compute_us_epa_aqi(pm2_5=5000.0)
    assert extreme.aqi == 1000.0

    # Multi-pollutant dominance when PM10 exceeds PM2.5 sub-index.
    dust_event = compute_us_epa_aqi(pm2_5=10.0, pm10=300.0, no2=20.0, so2=10.0, co=500.0, o3=40.0)
    assert dust_event.dominant_pollutant == "pm10"
    assert dust_event.aqi is not None and dust_event.aqi > 150.0


# =============================================================================
# 3. MISSING, NEGATIVE, OR NAN POLLUTANTS
# =============================================================================
def test_us_epa_aqi_handles_missing_negative_and_nan_pollutants() -> None:
    empty = compute_us_epa_aqi(pm2_5=None, pm10=-10.0, o3=float("nan"), co=float("inf"))
    assert empty.aqi is None
    assert empty.dominant_pollutant is None
    assert empty.sub_indices == {}


# =============================================================================
# 4, 5, 6, 7. HTTP CLIENT TIMEOUTS, 429/5XX RETRIES, 401 FAIL-FAST, BAD JSON & REDACTION
# =============================================================================
def test_http_client_timeout_retries_and_strips_api_key() -> None:
    secret_key = "SuperSecretOwKey_998877"
    sleeps: list[float] = []
    session = _ScriptedSession(
        [
            requests.Timeout(f"Read timed out on appid={secret_key}"),
            requests.ConnectionError(f"DNS reset for {secret_key}"),
        ]
    )

    with pytest.raises(IngestionAPIError) as exc_info:
        fetch_json(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"appid": secret_key, "lat": 31.5204},
            session=session,  # type: ignore[arg-type]
            max_retries=2,
            sleep_fn=sleeps.append,
            extra_secrets=(secret_key,),
        )

    assert secret_key not in str(exc_info.value)
    assert len(sleeps) == 1
    assert len(session.calls) == 2


def test_http_client_retries_429_and_503_then_succeeds() -> None:
    sleeps: list[float] = []
    session = _ScriptedSession(
        [
            _FakeResponse(status_code=429, text="Rate limit exceeded"),
            _FakeResponse(status_code=503, text="Upstream unavailable"),
            _FakeResponse(status_code=200, json_data={"ok": True}),
        ]
    )
    data = fetch_json(
        "https://api.open-meteo.com/v1/forecast",
        session=session,  # type: ignore[arg-type]
        max_retries=3,
        sleep_fn=sleeps.append,
    )
    assert data == {"ok": True}
    assert len(sleeps) == 2


def test_http_client_401_bad_key_fails_fast_without_retry_and_redacts() -> None:
    secret_key = "BadOpenWeatherKey_ABCDEF123"
    sleeps: list[float] = []
    session = _ScriptedSession(
        [
            _FakeResponse(
                status_code=401,
                text=f'{{"cod":401, "message":"Invalid API key {secret_key}"}}',
            )
        ]
    )
    with pytest.raises(AuthenticationAPIError) as exc_info:
        fetch_json(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"appid": secret_key},
            session=session,  # type: ignore[arg-type]
            max_retries=3,
            sleep_fn=sleeps.append,
            extra_secrets=(secret_key,),
        )

    assert secret_key not in str(exc_info.value)
    assert len(session.calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "bad_response",
    [
        _FakeResponse(status_code=200, text="   "),
        _FakeResponse(status_code=200, text="<html>502 Bad Gateway</html>", invalid_json=True),
        _FakeResponse(status_code=200, json_data=[1, 2, 3]),
    ],
)
def test_http_client_rejects_empty_html_and_non_object_json(
    bad_response: _FakeResponse,
) -> None:
    session = _ScriptedSession([bad_response])
    with pytest.raises(IngestionAPIError):
        fetch_json("https://api.open-meteo.com/v1/forecast", session=session)  # type: ignore[arg-type]


# =============================================================================
# 8, 9, 10. MISSING OPTIONAL FIELDS, NEVER USING OW 1-5 AQI, STALE & IMPOSSIBLE VALUES
# =============================================================================
def test_openweather_live_dry_day_calm_wind_and_ignores_1_to_5_aqi_scale() -> None:
    ref = datetime(2026, 12, 11, 10, 15, tzinfo=timezone.utc)
    obs_epoch = int(datetime(2026, 12, 11, 9, 45, tzinfo=timezone.utc).timestamp())

    def router(url: str, params: dict[str, Any] | None) -> _FakeResponse:
        if url.endswith("/weather"):
            # No `rain` block (dry day) and `speed: 0.0` with no `deg`.
            return _FakeResponse(
                200,
                {
                    "dt": obs_epoch,
                    "main": {"temp": 21.5, "humidity": 58},
                    "wind": {"speed": 0.0},
                },
            )
        if url.endswith("/forecast"):
            return _FakeResponse(200, {"list": [{"dt": obs_epoch + 3600, "pop": 0.15}]})
        if url.endswith("/air_pollution"):
            # OpenWeather main.aqi is 5, while raw PM2.5 is 55.4 -> exact EPA AQI 150.0!
            return _FakeResponse(
                200,
                {
                    "list": [
                        {
                            "dt": obs_epoch,
                            "main": {"aqi": 5},
                            "components": {"pm2_5": 55.4, "pm10": 80.0},
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected URL {url}")

    client = OpenWeatherClient("ow_test_secret_123456", sleep_fn=lambda _: None)
    rec = client.fetch_live(
        session=_ScriptedSession(router),  # type: ignore[arg-type]
        reference_utc=ref,
    )

    assert rec.timestamp_utc == datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc)
    assert rec.precip_mm == 0.0
    assert rec.wind_speed_ms == 0.0
    assert rec.wind_dir_deg == 0.0
    assert rec.rain_prob == 0.15
    # Proves EPA 0-500 scale (150.0) was computed, NOT OpenWeather's 1-5 value (5)!
    assert rec.epa_aqi == 150.0
    assert rec.is_stale is False


def test_aqicn_live_stale_reading_dash_aqi_and_invalid_key_handling() -> None:
    ref = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    # 2026-12-11T11:00:00+05:00 == 06:00 UTC (6 hours old -> stale!)
    payload = {
        "status": "ok",
        "data": {
            "aqi": "-",
            "dominentpol": "pm25",
            "city": {"name": "Lahore US Consulate"},
            "time": {"iso": "2026-12-11T11:00:00+05:00"},
            "iaqi": {"pm25": {"v": 192}, "pm10": {"v": 110}},
        },
    }
    client = AQICNClient("aqicn_secret_token_999", sleep_fn=lambda _: None)
    rec = client.fetch_live(
        session=_ScriptedSession([_FakeResponse(200, payload)]),  # type: ignore[arg-type]
        reference_utc=ref,
    )
    assert rec.timestamp_utc == datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc)
    assert rec.aqi is None
    assert rec.pm2_5_iaqi == 192.0
    assert rec.is_stale is True
    assert any("aqi" in w for w in rec.quality_warnings)

    # AQICN returns HTTP 200 with {"status": "error", "data": "Invalid key"} on bad token.
    bad_session = _ScriptedSession(
        [_FakeResponse(200, {"status": "error", "data": "Invalid key aqicn_secret_token_999"})]
    )
    with pytest.raises(AuthenticationAPIError) as exc_info:
        client.fetch_live(session=bad_session, reference_utc=ref)  # type: ignore[arg-type]
    assert "aqicn_secret_token_999" not in str(exc_info.value)


def test_impossible_sensor_values_nulled_with_quality_warnings() -> None:
    ref = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)
    hourly_payload = {
        "hourly": {
            "time": ["2026-12-11T10:00"],
            "uv_index": [-2.5],  # Impossible (< 0)
            "precipitation_probability": [135.0],  # Impossible (> 100%)
            "precipitation": [-1.2],  # Impossible (< 0 mm)
            "temperature_2m": [24.0],
            "relative_humidity_2m": [112.0],  # Impossible (> 100%)
            "wind_speed_10m": [3.5],
            "wind_direction_10m": [360.0],  # Valid circular boundary -> 0.0
        }
    }
    om = OpenMeteoClient(sleep_fn=lambda _: None)
    rec = om.fetch_live(
        session=_ScriptedSession([_FakeResponse(200, hourly_payload)]),  # type: ignore[arg-type]
        reference_utc=ref,
    )
    assert rec.uv_index is None
    assert rec.rain_prob is None
    assert rec.precip_mm is None
    assert rec.humidity_pct is None
    assert rec.temperature_c == 24.0
    assert rec.wind_speed_ms == 3.5
    assert rec.wind_dir_deg == 0.0
    assert len(rec.quality_warnings) == 4


# =============================================================================
# 11. PARTIAL OUTAGE VS TOTAL OUTAGE IN fetch_all_live_sources (Rule 5)
# =============================================================================
def test_fetch_all_live_sources_partial_and_total_outages() -> None:
    ref = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)
    ow_secret = "ow_secret_key_for_outage_test"
    aqi_secret = "aqi_secret_key_for_outage_test"
    settings = Settings(
        openweather_api_key=SecretStr(ow_secret),
        aqicn_api_key=SecretStr(aqi_secret),
    )

    # Partial outage: AQICN times out, OpenWeather + Open-Meteo succeed.
    def partial_router(url: str, params: dict[str, Any] | None) -> _FakeResponse:
        if "waqi.info" in url:
            raise requests.Timeout(f"AQICN timeout token={aqi_secret}")
        if "openweathermap.org" in url and url.endswith("/weather"):
            return _FakeResponse(
                200,
                {
                    "dt": int(ref.timestamp()),
                    "main": {"temp": 19.0, "humidity": 62},
                    "wind": {"speed": 2.1, "deg": 270},
                },
            )
        if "openweathermap.org" in url and url.endswith("/forecast"):
            return _FakeResponse(200, {"list": [{"pop": 0.0}]})
        if "openweathermap.org" in url and url.endswith("/air_pollution"):
            return _FakeResponse(200, {"list": [{"components": {"pm2_5": 35.4}}]})
        if "open-meteo.com" in url:
            return _FakeResponse(
                200,
                {
                    "hourly": {
                        "time": ["2026-12-11T10:00"],
                        "uv_index": [4.2],
                        "precipitation_probability": [5],
                        "precipitation": [0.0],
                        "temperature_2m": [19.2],
                        "relative_humidity_2m": [61],
                        "wind_speed_10m": [2.0],
                        "wind_direction_10m": [268],
                    }
                },
            )
        raise AssertionError(url)

    partial = fetch_all_live_sources(
        settings,
        session=_ScriptedSession(partial_router),  # type: ignore[arg-type]
        reference_utc=ref,
        sleep_fn=lambda _: None,
    )
    assert partial.any_succeeded is True
    assert partial.all_failed is False
    assert partial.openweather is not None and partial.openweather.epa_aqi == 100.0
    assert partial.open_meteo is not None and partial.open_meteo.uv_index == 4.2
    assert partial.aqicn is None
    assert "aqicn" in partial.errors
    assert aqi_secret not in partial.errors["aqicn"]

    # Total outage: all three sources down.
    def total_down_router(url: str, params: dict[str, Any] | None) -> _FakeResponse:
        return _FakeResponse(503, text=f"Down {ow_secret} {aqi_secret}")

    total = fetch_all_live_sources(
        settings,
        session=_ScriptedSession(total_down_router),  # type: ignore[arg-type]
        reference_utc=ref,
        sleep_fn=lambda _: None,
    )
    assert total.all_failed is True
    assert set(total.errors.keys()) == {"openweather", "aqicn", "open_meteo"}
    for msg in total.errors.values():
        assert ow_secret not in msg
        assert aqi_secret not in msg


# =============================================================================
# 12. HISTORICAL BACKFILL FETCHERS: UTC ALIGNMENT & DUPLICATE HOUR DEDUP (R4)
# =============================================================================
def test_historical_fetchers_align_utc_and_deduplicate_hours() -> None:
    start = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 12, 10, 1, 0, tzinfo=timezone.utc)

    # Two readings in hour 00:00 UTC (00:10 and 00:45) -> keeps latest (00:45, PM2.5=35.4 -> AQI 100).
    t_0010 = int(datetime(2026, 12, 10, 0, 10, tzinfo=timezone.utc).timestamp())
    t_0045 = int(datetime(2026, 12, 10, 0, 45, tzinfo=timezone.utc).timestamp())
    t_0100 = int(datetime(2026, 12, 10, 1, 0, tzinfo=timezone.utc).timestamp())

    ow = OpenWeatherClient("ow_hist_secret_123", sleep_fn=lambda _: None)
    ow_hist = ow.fetch_historical_air_pollution(
        start,
        end,
        session=_ScriptedSession(  # type: ignore[arg-type]
            [
                _FakeResponse(
                    200,
                    {
                        "list": [
                            {"dt": t_0010, "components": {"pm2_5": 12.0}},
                            {"dt": t_0045, "components": {"pm2_5": 35.4}},
                            {"dt": t_0100, "components": {"pm2_5": 55.4}},
                        ]
                    },
                )
            ]
        ),
    )
    assert len(ow_hist) == 2
    assert ow_hist[0].timestamp_utc == start
    assert ow_hist[0].epa_aqi == 100.0
    assert ow_hist[1].timestamp_utc == end
    assert ow_hist[1].epa_aqi == 150.0

    # Open-Meteo historical weather + UV archive merge & duplicate timestamp dedup.
    def om_hist_router(url: str, params: dict[str, Any] | None) -> _FakeResponse:
        if "archive-api" in url:
            return _FakeResponse(
                200,
                {
                    "hourly": {
                        "time": ["2026-12-10T00:00", "2026-12-10T00:00", "2026-12-10T01:00"],
                        "temperature_2m": [14.0, 14.5, 13.8],
                        "relative_humidity_2m": [78, 80, 82],
                        "precipitation": [0.0, 0.0, 0.4],
                        "wind_speed_10m": [1.2, 1.5, 1.8],
                        "wind_direction_10m": [90, 95, 100],
                    }
                },
            )
        return _FakeResponse(
            200,
            {
                "hourly": {
                    "time": ["2026-12-10T00:00", "2026-12-10T01:00"],
                    "uv_index": [0.0, 0.0],
                }
            },
        )

    om = OpenMeteoClient(sleep_fn=lambda _: None)
    om_hist = om.fetch_historical_weather_and_uv(
        start,
        end,
        session=_ScriptedSession(om_hist_router),  # type: ignore[arg-type]
    )
    assert len(om_hist) == 2
    assert math.isclose(om_hist[0].temperature_c or 0.0, 14.5)
    assert om_hist[0].uv_index == 0.0
    assert om_hist[1].precip_mm == 0.4
