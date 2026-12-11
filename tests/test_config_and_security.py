"""Tests for R1, R2, and Rule 3: configuration, timezones, metric bounds, and secret redaction."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import pytest

from src.config import (
    FORECAST_HORIZON_HOURS,
    LAHORE_CITY,
    LAHORE_LAT,
    LAHORE_LON,
    METRIC_GROUPS,
    METRIC_SPECS,
    TARGET_COLUMNS,
    Settings,
    clip_metric_value,
    ensure_utc,
    floor_to_utc_hour,
    format_karachi,
    get_metric_spec,
    is_within_valid_bounds,
    to_karachi,
)
from src.security.redaction import (
    REDACTED,
    redact_exception,
    redact_payload,
    redact_text,
    redact_url,
)


# =============================================================================
# 1. SETTINGS SECRET MASKING (Rule 3)
# =============================================================================
def test_settings_never_exposes_secrets_in_str_repr_or_safe_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_ow = "ow_live_secret_key_99887766"
    fake_aqi = "aqicn_token_5544332211"
    fake_hw = "hw_api_key_super_secret_abcdef"
    fake_groq = "gsk_" + "FakeUnitTestToken1234567890"
    fake_pat = "github_pat_" + "0011223344556677889900"

    monkeypatch.setenv("OPENWEATHER_API_KEY", fake_ow)
    monkeypatch.setenv("AQICN_API_KEY", fake_aqi)
    monkeypatch.setenv("HOPSWORKS_API_KEY", fake_hw)
    monkeypatch.setenv("GROQ_API_KEY", fake_groq)
    monkeypatch.setenv("GITHUB_PAT", fake_pat)

    settings = Settings.from_env(load_dotenv_file=False)
    serialized = json.dumps(settings.to_safe_dict())

    for raw_secret in (fake_ow, fake_aqi, fake_hw, fake_groq, fake_pat):
        assert raw_secret not in repr(settings)
        assert raw_secret not in str(settings)
        assert raw_secret not in serialized

    assert settings.openweather_api_key.get_secret_value() == fake_ow
    assert settings.to_safe_dict()["openweather_api_key"] == REDACTED


def test_settings_marks_empty_secrets_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OPENWEATHER_API_KEY",
        "AQICN_API_KEY",
        "HOPSWORKS_API_KEY",
        "GROQ_API_KEY",
        "GITHUB_PAT",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings.from_env(load_dotenv_file=False)
    safe = settings.to_safe_dict()
    assert safe["openweather_api_key"] == "<unset>"
    assert safe["groq_api_key"] == "<unset>"


# =============================================================================
# 2. URL CREDENTIAL STRIPPING (Rule 3)
# =============================================================================
def test_redact_url_strips_openweather_aqicn_and_userinfo_credentials() -> None:
    ow_url = (
        "https://api.openweathermap.org/data/2.5/weather"
        "?lat=31.5204&lon=74.3587&appid=9f8e7d6c5b4a3210fedcba&units=metric"
    )
    cleaned_ow = redact_url(ow_url)
    assert "9f8e7d6c5b4a3210fedcba" not in cleaned_ow
    assert "api.openweathermap.org/data/2.5/weather" in cleaned_ow
    assert "lat=31.5204" in cleaned_ow
    assert f"appid={REDACTED}" in cleaned_ow

    aqicn_url = "https://api.waqi.info/feed/geo:31.5204;74.3587/?TOKEN=myAqicnSecret98765"
    cleaned_aqi = redact_url(aqicn_url)
    assert "myAqicnSecret98765" not in cleaned_aqi
    assert f"TOKEN={REDACTED}" in cleaned_aqi

    userinfo_url = "https://admin:TopSecretPass123@c.app.hopsworks.ai/hopsworks-api/api"
    cleaned_user = redact_url(userinfo_url)
    assert "TopSecretPass123" not in cleaned_user
    assert "admin:" not in cleaned_user


def test_redact_url_handles_malformed_url_with_embedded_secret() -> None:
    malformed = "https://[broken-ipv6/data?api_key=leak_me_not_123456&city=Lahore"
    cleaned = redact_url(malformed)
    assert "leak_me_not_123456" not in cleaned
    assert REDACTED in cleaned


# =============================================================================
# 3. EXCEPTION & LLM LOG SECRET STRIPPING (Rule 3)
# =============================================================================
def test_redact_env_secrets_raw_and_url_encoded_in_exceptions_and_llm_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_secret = "HwKey!With$Special/Chars2026"
    encoded_secret = quote(raw_secret, safe="")
    monkeypatch.setenv("HOPSWORKS_API_KEY", raw_secret)
    # Dummy placeholder from .env.example must NOT corrupt normal prose words.
    monkeypatch.setenv("AQICN_API_KEY", "your_aqicn_api_key_here")

    err = RuntimeError(
        f"Connection failed: key={raw_secret} encoded={encoded_secret} "
        "header Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    )
    sanitized_err = redact_exception(err)
    assert raw_secret not in sanitized_err
    assert encoded_secret not in sanitized_err
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in sanitized_err

    fake_inline_groq = "gsk_" + "AbCdEfGhIjKlMnOp123456"
    llm_log_record = {
        "agent": "alert_agent",
        "prompt": f"Forecast for Lahore. Debug trace {fake_inline_groq} and {raw_secret}",
        "response": "AQI is 185 in Lahore; wear an N95 mask outdoors.",
        "headers": {"Authorization": "Bearer secret_jwt_token_value_999", "api_key": "1234567"},
        "latency_ms": 412.5,
        "ok": True,
    }
    cleaned_record = redact_payload(llm_log_record)
    dumped = json.dumps(cleaned_record)

    assert raw_secret not in dumped
    assert fake_inline_groq not in dumped
    assert "secret_jwt_token_value_999" not in dumped
    assert "1234567" not in dumped
    assert cleaned_record["response"] == "AQI is 185 in Lahore; wear an N95 mask outdoors."
    assert cleaned_record["latency_ms"] == 412.5
    assert cleaned_record["ok"] is True


# =============================================================================
# 4. REDACTION EDGE INPUTS (Rule 5)
# =============================================================================
def test_redaction_handles_none_empty_primitives_and_nested_collections() -> None:
    assert redact_text(None) == ""
    assert redact_text("") == ""
    assert redact_url(None) == ""
    assert redact_url("") == ""
    assert redact_payload(None) is None
    assert redact_payload(42) == 42
    assert redact_payload(3.14) == 3.14
    assert redact_payload(False) is False

    fake_ghp = "ghp_" + "0" * 22
    nested = (
        ["normal text", "https://example.com?token=secretTokenABC"],
        {"nested_tuple": (fake_ghp, "")},
    )
    cleaned = redact_payload(nested)
    assert isinstance(cleaned, tuple)
    assert "secretTokenABC" not in json.dumps(cleaned)
    assert fake_ghp not in json.dumps(cleaned)
    assert cleaned[0][0] == "normal text"


# =============================================================================
# 5. TIMEZONES: STORE UTC, DISPLAY ASIA/KARACHI (Rule 5)
# =============================================================================
def test_timezone_helpers_enforce_utc_storage_and_karachi_display() -> None:
    # Naive datetime rejected by default to prevent local-vs-UTC bugs.
    naive = datetime(2026, 12, 11, 14, 35, 20)
    with pytest.raises(ValueError, match="Naive datetime"):
        ensure_utc(naive)

    # Explicit opt-in for verified naive UTC sources.
    utc_from_naive = ensure_utc(naive, assume_utc_if_naive=True)
    assert utc_from_naive.tzinfo == timezone.utc
    assert utc_from_naive.hour == 14

    # PKT (+05:00) converts accurately back to 09:35 UTC and floors to 09:00 UTC.
    pkt_tz = timezone(timedelta(hours=5))
    pkt_dt = datetime(2026, 12, 11, 14, 35, 20, tzinfo=pkt_tz)
    floored = floor_to_utc_hour(pkt_dt)
    assert floored == datetime(2026, 12, 11, 9, 0, 0, tzinfo=timezone.utc)

    # ISO string with Z and Unix epoch seconds both normalize to UTC and display +05:00 PKT.
    karachi_dt = to_karachi("2026-12-11T09:00:00Z")
    assert karachi_dt.hour == 14
    assert karachi_dt.utcoffset() == timedelta(hours=5)
    assert format_karachi("2026-12-11T09:00:00Z") == "2026-12-11 14:00 PKT"

    epoch_utc = ensure_utc(1765443600)
    assert epoch_utc.tzinfo == timezone.utc

    with pytest.raises(ValueError):
        ensure_utc(float("nan"))
    with pytest.raises(ValueError):
        ensure_utc("")


# =============================================================================
# 6. LAHORE CONSTANTS & METRIC PHYSICAL BOUNDS / CLIPPING (R2, Rule 5)
# =============================================================================
def test_lahore_constants_and_six_metric_groups_coverage() -> None:
    assert LAHORE_CITY == "Lahore"
    assert math.isclose(LAHORE_LAT, 31.5204, rel_tol=1e-6)
    assert math.isclose(LAHORE_LON, 74.3587, rel_tol=1e-6)
    assert FORECAST_HORIZON_HOURS == 24

    assert len(METRIC_GROUPS) == 6
    covered_groups = {spec.group for spec in METRIC_SPECS.values()}
    assert covered_groups == set(METRIC_GROUPS)
    assert len(TARGET_COLUMNS) == 8


def test_metric_bounds_validation_and_clipping_edge_cases() -> None:
    # Negative precipitation, AQI, UV, wind speed clipped to 0.0
    assert clip_metric_value("precip_mm", -3.2) == 0.0
    assert clip_metric_value("aqi", -15.0) == 0.0
    assert clip_metric_value("uv_index", -0.5) == 0.0
    assert clip_metric_value("wind_speed_ms", -1.1) == 0.0

    # Humidity bounded to [0, 100] and rain probability bounded to [0, 1]
    assert clip_metric_value("humidity_pct", 108.4) == 100.0
    assert clip_metric_value("humidity_pct", -4.0) == 0.0
    assert clip_metric_value("rain_prob", 1.25) == 1.0
    assert clip_metric_value("rain_prob", -0.1) == 0.0

    # Circular wind direction wraps cleanly into [0, 360)
    assert clip_metric_value("wind_dir_deg", 360.0) == 0.0
    assert math.isclose(clip_metric_value("wind_dir_deg", -5.0), 355.0)
    assert math.isclose(clip_metric_value("wind_dir_deg", 725.0), 5.0)

    # NaN preserved, Inf rejected, unknown metric rejected
    assert math.isnan(clip_metric_value("temperature_c", float("nan")))
    with pytest.raises(ValueError, match="Infinite"):
        clip_metric_value("temperature_c", float("inf"))
    with pytest.raises(KeyError, match="Unknown metric"):
        get_metric_spec("pressure_hpa")

    # Incoming sensor validity checks (Rule 5 impossible values)
    assert is_within_valid_bounds("humidity_pct", 65.0) is True
    assert is_within_valid_bounds("humidity_pct", 104.0) is False
    assert is_within_valid_bounds("precip_mm", -0.1) is False
    assert is_within_valid_bounds("aqi", float("nan")) is False
    assert is_within_valid_bounds("aqi", None) is False
