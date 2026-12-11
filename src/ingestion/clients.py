"""API clients for OpenWeather, AQICN, and Open-Meteo for Lahore (R1, R2, R3, R4)."""

from __future__ import annotations

import math
import time
from datetime import datetime, timedelta
from typing import Any, Callable

import requests

from src.config import (
    LAHORE_LAT,
    LAHORE_LON,
    UTC_TZ,
    Settings,
    ensure_utc,
    floor_to_utc_hour,
)
from src.ingestion.aqi_converter import compute_us_epa_aqi
from src.ingestion.http_client import (
    AuthenticationAPIError,
    IngestionAPIError,
    fetch_json,
)
from src.ingestion.schemas import (
    DEFAULT_STALE_THRESHOLD_HOURS,
    AQICNRecord,
    LiveIngestionBundle,
    OpenMeteoRecord,
    OpenWeatherRecord,
    check_is_stale,
    sanitize_sensor_metric,
)
from src.security.redaction import redact_exception

_OPENWEATHER_BASE = "https://api.openweathermap.org/data/2.5"
_AQICN_BASE = "https://api.waqi.info/feed"
_OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_OPEN_METEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def _safe_nonneg_float(raw: Any) -> float | None:
    """Return finite non-negative float for raw pollutant concentrations, else None."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


# =============================================================================
# 1. OPENWEATHER FREE CLIENT (LIVE WEATHER, FORECAST POP, LIVE & HIST AIR)
# =============================================================================
class OpenWeatherClient:
    """Client for OpenWeather free-tier weather, forecast `pop`, and air-pollution endpoints."""

    def __init__(
        self,
        api_key: str,
        *,
        lat: float = LAHORE_LAT,
        lon: float = LAHORE_LON,
        stale_threshold_hours: float = DEFAULT_STALE_THRESHOLD_HOURS,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise AuthenticationAPIError("OPENWEATHER_API_KEY is missing or empty.")
        self._api_key = cleaned_key
        self.lat = lat
        self.lon = lon
        self.stale_threshold_hours = stale_threshold_hours
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.sleep_fn = sleep_fn

    def _get(
        self, endpoint: str, params: dict[str, Any], session: requests.Session | None
    ) -> dict[str, Any]:
        full_params = {
            "lat": self.lat,
            "lon": self.lon,
            "appid": self._api_key,
            **params,
        }
        return fetch_json(
            f"{_OPENWEATHER_BASE}/{endpoint}",
            params=full_params,
            session=session,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            sleep_fn=self.sleep_fn,
            extra_secrets=(self._api_key,),
        )

    def fetch_live(
        self,
        *,
        session: requests.Session | None = None,
        reference_utc: datetime | None = None,
    ) -> OpenWeatherRecord:
        """Fetch live Lahore weather, near-term `pop`, and EPA-converted AQI."""
        ref_utc = (
            ensure_utc(reference_utc)
            if reference_utc is not None
            else datetime.now(tz=UTC_TZ)
        )
        warnings: list[str] = []

        weather_data = self._get("weather", {"units": "metric"}, session)
        if "dt" not in weather_data or "main" not in weather_data:
            raise IngestionAPIError(
                "OpenWeather /weather payload missing required 'dt' or 'main' fields.",
                extra_secrets=(self._api_key,),
            )

        observed_at = ensure_utc(weather_data["dt"])
        timestamp_utc = floor_to_utc_hour(observed_at)
        main_block = weather_data.get("main") or {}
        wind_block = weather_data.get("wind") or {}

        temp_c, w = sanitize_sensor_metric("temperature_c", main_block.get("temp"))
        if w:
            warnings.append(w)

        humidity, w = sanitize_sensor_metric("humidity_pct", main_block.get("humidity"))
        if w:
            warnings.append(w)

        wind_speed, w = sanitize_sensor_metric("wind_speed_ms", wind_block.get("speed"))
        if w:
            warnings.append(w)

        raw_wind_deg = wind_block.get("deg")
        if raw_wind_deg is None and wind_speed == 0.0:
            wind_dir: float | None = 0.0
        else:
            wind_dir, w = sanitize_sensor_metric("wind_dir_deg", raw_wind_deg)
            if w:
                warnings.append(w)

        # OpenWeather omits `rain` on dry hours; default dry observation to 0.0 mm.
        rain_block = weather_data.get("rain")
        snow_block = weather_data.get("snow")
        raw_precip: Any = 0.0
        if isinstance(rain_block, dict) and "1h" in rain_block:
            raw_precip = rain_block["1h"]
        elif isinstance(rain_block, dict) and "3h" in rain_block:
            raw_precip = float(rain_block["3h"]) / 3.0
        if isinstance(snow_block, dict) and "1h" in snow_block and raw_precip == 0.0:
            raw_precip = snow_block["1h"]

        precip_mm, w = sanitize_sensor_metric("precip_mm", raw_precip)
        if w:
            warnings.append(w)

        # Fetch near-horizon rain probability (`pop` in [0, 1]) from /forecast.
        rain_prob: float | None = None
        try:
            forecast_data = self._get(
                "forecast", {"units": "metric", "cnt": 2}, session
            )
            forecast_list = forecast_data.get("list")
            if isinstance(forecast_list, list) and forecast_list:
                first_slot = forecast_list[0] or {}
                rain_prob, w = sanitize_sensor_metric("rain_prob", first_slot.get("pop"))
                if w:
                    warnings.append(w)
        except AuthenticationAPIError:
            raise
        except IngestionAPIError as exc:
            warnings.append(f"openweather_forecast_pop_unavailable: {exc}")

        # Fetch live pollutants and convert to US-EPA 0-500 AQI (never using main.aqi 1..5).
        epa_aqi: float | None = None
        dominant: str | None = None
        pm2_5 = pm10 = o3 = no2 = so2 = co = None
        try:
            air_data = self._get("air_pollution", {}, session)
            air_list = air_data.get("list")
            if isinstance(air_list, list) and air_list:
                comp = (air_list[0] or {}).get("components") or {}
                pm2_5 = _safe_nonneg_float(comp.get("pm2_5"))
                pm10 = _safe_nonneg_float(comp.get("pm10"))
                o3 = _safe_nonneg_float(comp.get("o3"))
                no2 = _safe_nonneg_float(comp.get("no2"))
                so2 = _safe_nonneg_float(comp.get("so2"))
                co = _safe_nonneg_float(comp.get("co"))
                breakdown = compute_us_epa_aqi(
                    pm2_5=pm2_5, pm10=pm10, o3=o3, no2=no2, so2=so2, co=co
                )
                epa_aqi = breakdown.aqi
                dominant = breakdown.dominant_pollutant
        except AuthenticationAPIError:
            raise
        except IngestionAPIError as exc:
            warnings.append(f"openweather_air_pollution_unavailable: {exc}")

        return OpenWeatherRecord(
            timestamp_utc=timestamp_utc,
            observed_at_utc=observed_at,
            temperature_c=temp_c,
            humidity_pct=humidity,
            precip_mm=precip_mm,
            rain_prob=rain_prob,
            wind_speed_ms=wind_speed,
            wind_dir_deg=wind_dir,
            epa_aqi=epa_aqi,
            dominant_pollutant=dominant,
            pm2_5=pm2_5,
            pm10=pm10,
            o3=o3,
            no2=no2,
            so2=so2,
            co=co,
            is_stale=check_is_stale(
                observed_at, ref_utc, max_age_hours=self.stale_threshold_hours
            ),
            quality_warnings=tuple(warnings),
        )

    def fetch_historical_air_pollution(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        session: requests.Session | None = None,
        chunk_days: int = 30,
    ) -> list[OpenWeatherRecord]:
        """Fetch hourly historical air pollutants and compute US-EPA AQI per UTC hour (R4)."""
        start = floor_to_utc_hour(start_utc)
        end = floor_to_utc_hour(end_utc)
        if end < start:
            raise ValueError("end_utc must be >= start_utc")

        by_hour: dict[datetime, tuple[datetime, OpenWeatherRecord]] = {}
        cursor = start

        while cursor <= end:
            chunk_end = min(cursor + timedelta(days=chunk_days) - timedelta(seconds=1), end + timedelta(minutes=59, seconds=59))
            payload = self._get(
                "air_pollution/history",
                {
                    "start": int(cursor.timestamp()),
                    "end": int(chunk_end.timestamp()),
                },
                session,
            )
            items = payload.get("list")
            if isinstance(items, list):
                for entry in items:
                    if not isinstance(entry, dict) or "dt" not in entry:
                        continue
                    obs_dt = ensure_utc(entry["dt"])
                    hour_dt = floor_to_utc_hour(obs_dt)
                    if hour_dt < start or hour_dt > end:
                        continue
                    comp = entry.get("components") or {}
                    pm2_5 = _safe_nonneg_float(comp.get("pm2_5"))
                    pm10 = _safe_nonneg_float(comp.get("pm10"))
                    o3 = _safe_nonneg_float(comp.get("o3"))
                    no2 = _safe_nonneg_float(comp.get("no2"))
                    so2 = _safe_nonneg_float(comp.get("so2"))
                    co = _safe_nonneg_float(comp.get("co"))
                    breakdown = compute_us_epa_aqi(
                        pm2_5=pm2_5, pm10=pm10, o3=o3, no2=no2, so2=so2, co=co
                    )
                    rec = OpenWeatherRecord(
                        timestamp_utc=hour_dt,
                        observed_at_utc=obs_dt,
                        epa_aqi=breakdown.aqi,
                        dominant_pollutant=breakdown.dominant_pollutant,
                        pm2_5=pm2_5,
                        pm10=pm10,
                        o3=o3,
                        no2=no2,
                        so2=so2,
                        co=co,
                        is_stale=False,
                    )
                    prev = by_hour.get(hour_dt)
                    if prev is None or obs_dt >= prev[0]:
                        by_hour[hour_dt] = (obs_dt, rec)

            cursor = floor_to_utc_hour(chunk_end) + timedelta(hours=1)

        return [by_hour[h][1] for h in sorted(by_hour)]


# =============================================================================
# 2. AQICN FREE CLIENT (LIVE US-EPA AQI FOR LAHORE)
# =============================================================================
class AQICNClient:
    """Client for AQICN live station feed (`US-EPA 0-500` scale)."""

    def __init__(
        self,
        api_key: str,
        *,
        lat: float = LAHORE_LAT,
        lon: float = LAHORE_LON,
        stale_threshold_hours: float = DEFAULT_STALE_THRESHOLD_HOURS,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise AuthenticationAPIError("AQICN_API_KEY is missing or empty.")
        self._api_key = cleaned_key
        self.lat = lat
        self.lon = lon
        self.stale_threshold_hours = stale_threshold_hours
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.sleep_fn = sleep_fn

    def fetch_live(
        self,
        *,
        session: requests.Session | None = None,
        reference_utc: datetime | None = None,
    ) -> AQICNRecord:
        """Fetch live Lahore US-EPA AQI and pollutant sub-indices from AQICN."""
        ref_utc = (
            ensure_utc(reference_utc)
            if reference_utc is not None
            else datetime.now(tz=UTC_TZ)
        )
        url = f"{_AQICN_BASE}/geo:{self.lat};{self.lon}/"
        payload = fetch_json(
            url,
            params={"token": self._api_key},
            session=session,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            sleep_fn=self.sleep_fn,
            extra_secrets=(self._api_key,),
        )

        status = str(payload.get("status", "")).lower()
        data_field = payload.get("data")
        if status != "ok":
            msg = str(data_field or "AQICN returned non-ok status")
            if "invalid key" in msg.lower() or "token" in msg.lower():
                raise AuthenticationAPIError(
                    f"AQICN authentication rejected: {msg}",
                    extra_secrets=(self._api_key,),
                )
            raise IngestionAPIError(
                f"AQICN error response (status={status!r}): {msg}",
                extra_secrets=(self._api_key,),
            )

        if not isinstance(data_field, dict):
            raise IngestionAPIError(
                "AQICN payload missing 'data' object.",
                extra_secrets=(self._api_key,),
            )

        warnings: list[str] = []
        aqi_val, w = sanitize_sensor_metric("aqi", data_field.get("aqi"))
        if w:
            warnings.append(w)

        # Parse station timestamp (prefer `time.iso` with explicit offset, fallback to `time.v` UTC epoch).
        time_block = data_field.get("time") or {}
        observed_at: datetime | None = None
        iso_str = time_block.get("iso")
        if isinstance(iso_str, str) and iso_str.strip():
            try:
                observed_at = ensure_utc(iso_str)
            except ValueError:
                observed_at = None
        if observed_at is None and "v" in time_block:
            try:
                observed_at = ensure_utc(float(time_block["v"]))
            except (TypeError, ValueError):
                observed_at = None
        if observed_at is None:
            raise IngestionAPIError(
                "AQICN payload missing valid 'time.iso' or 'time.v' timestamp.",
                extra_secrets=(self._api_key,),
            )

        iaqi = data_field.get("iaqi") or {}

        def _extract_iaqi(key: str) -> float | None:
            entry = iaqi.get(key)
            if isinstance(entry, dict):
                val, _ = sanitize_sensor_metric("aqi", entry.get("v"))
                return val
            return None

        city_block = data_field.get("city") or {}
        station_name = str(city_block.get("name", "")) if isinstance(city_block, dict) else ""
        dom = data_field.get("dominentpol") or data_field.get("dominantpol")
        dominant = str(dom).strip() if isinstance(dom, str) and dom.strip() and dom != "-" else None

        return AQICNRecord(
            timestamp_utc=floor_to_utc_hour(observed_at),
            observed_at_utc=observed_at,
            aqi=aqi_val,
            dominant_pollutant=dominant,
            pm2_5_iaqi=_extract_iaqi("pm25"),
            pm10_iaqi=_extract_iaqi("pm10"),
            o3_iaqi=_extract_iaqi("o3"),
            no2_iaqi=_extract_iaqi("no2"),
            so2_iaqi=_extract_iaqi("so2"),
            co_iaqi=_extract_iaqi("co"),
            station_name=station_name,
            is_stale=check_is_stale(
                observed_at, ref_utc, max_age_hours=self.stale_threshold_hours
            ),
            quality_warnings=tuple(warnings),
        )


# =============================================================================
# 3. OPEN-METEO FREE CLIENT (LIVE HOURLY UV/RAIN-PROB & HISTORICAL BACKFILL)
# =============================================================================
class OpenMeteoClient:
    """Keyless client for Open-Meteo live hourly UV/weather and historical backfill (R3, R4)."""

    def __init__(
        self,
        *,
        lat: float = LAHORE_LAT,
        lon: float = LAHORE_LON,
        stale_threshold_hours: float = DEFAULT_STALE_THRESHOLD_HOURS,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.lat = lat
        self.lon = lon
        self.stale_threshold_hours = stale_threshold_hours
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.sleep_fn = sleep_fn

    def _parse_hourly_table(
        self,
        hourly: dict[str, Any],
        *,
        start_utc: datetime,
        end_utc: datetime,
        uv_override: dict[datetime, float | None] | None = None,
    ) -> list[OpenMeteoRecord]:
        times = hourly.get("time")
        if not isinstance(times, list) or not times:
            return []

        def _at(col: str, idx: int) -> Any:
            arr = hourly.get(col)
            if isinstance(arr, list) and idx < len(arr):
                return arr[idx]
            return None

        by_hour: dict[datetime, OpenMeteoRecord] = {}
        for i, t_str in enumerate(times):
            if not isinstance(t_str, str):
                continue
            hour_dt = floor_to_utc_hour(t_str, assume_utc_if_naive=True)
            if hour_dt < start_utc or hour_dt > end_utc:
                continue

            warnings: list[str] = []

            raw_uv = (
                uv_override.get(hour_dt)
                if uv_override is not None and hour_dt in uv_override
                else _at("uv_index", i)
            )
            uv_val, w = sanitize_sensor_metric("uv_index", raw_uv)
            if w:
                warnings.append(w)

            raw_pop_pct = _at("precipitation_probability", i)
            raw_pop = (
                float(raw_pop_pct) / 100.0
                if isinstance(raw_pop_pct, (int, float))
                and not isinstance(raw_pop_pct, bool)
                and math.isfinite(float(raw_pop_pct))
                else (None if raw_pop_pct is None else raw_pop_pct)
            )
            rain_prob, w = sanitize_sensor_metric("rain_prob", raw_pop)
            if w:
                warnings.append(w)

            precip_mm, w = sanitize_sensor_metric("precip_mm", _at("precipitation", i))
            if w:
                warnings.append(w)

            temp_c, w = sanitize_sensor_metric("temperature_c", _at("temperature_2m", i))
            if w:
                warnings.append(w)

            humidity, w = sanitize_sensor_metric(
                "humidity_pct", _at("relative_humidity_2m", i)
            )
            if w:
                warnings.append(w)

            wind_speed, w = sanitize_sensor_metric(
                "wind_speed_ms", _at("wind_speed_10m", i)
            )
            if w:
                warnings.append(w)

            wind_dir, w = sanitize_sensor_metric(
                "wind_dir_deg", _at("wind_direction_10m", i)
            )
            if w:
                warnings.append(w)

            by_hour[hour_dt] = OpenMeteoRecord(
                timestamp_utc=hour_dt,
                observed_at_utc=hour_dt,
                uv_index=uv_val,
                rain_prob=rain_prob,
                precip_mm=precip_mm,
                temperature_c=temp_c,
                humidity_pct=humidity,
                wind_speed_ms=wind_speed,
                wind_dir_deg=wind_dir,
                is_stale=False,
                quality_warnings=tuple(warnings),
            )

        return [by_hour[h] for h in sorted(by_hour)]

    def fetch_live(
        self,
        *,
        session: requests.Session | None = None,
        reference_utc: datetime | None = None,
    ) -> OpenMeteoRecord:
        """Fetch live hourly UV Index, rain probability, and backup weather for Lahore."""
        ref_utc = (
            ensure_utc(reference_utc)
            if reference_utc is not None
            else datetime.now(tz=UTC_TZ)
        )
        target_hour = floor_to_utc_hour(ref_utc)

        payload = fetch_json(
            _OPEN_METEO_FORECAST_URL,
            params={
                "latitude": self.lat,
                "longitude": self.lon,
                "hourly": (
                    "uv_index,precipitation_probability,precipitation,"
                    "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
                ),
                "wind_speed_unit": "ms",
                "timezone": "UTC",
                "past_days": 1,
                "forecast_days": 2,
            },
            session=session,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            sleep_fn=self.sleep_fn,
        )

        hourly = payload.get("hourly")
        if not isinstance(hourly, dict):
            raise IngestionAPIError("Open-Meteo payload missing 'hourly' object.")

        records = self._parse_hourly_table(
            hourly,
            start_utc=target_hour - timedelta(hours=24),
            end_utc=target_hour,
        )
        if not records:
            raise IngestionAPIError(
                f"Open-Meteo returned no hourly rows up to {target_hour.isoformat()}."
            )

        latest = records[-1]
        is_stale = check_is_stale(
            latest.observed_at_utc, ref_utc, max_age_hours=self.stale_threshold_hours
        )
        if is_stale == latest.is_stale:
            return latest
        return OpenMeteoRecord(
            **{**latest.__dict__, "is_stale": is_stale},
        )

    def fetch_historical_weather_and_uv(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        session: requests.Session | None = None,
    ) -> list[OpenMeteoRecord]:
        """Fetch historical hourly weather + UV Index for Lahore backfill (R4)."""
        start = floor_to_utc_hour(start_utc)
        end = floor_to_utc_hour(end_utc)
        if end < start:
            raise ValueError("end_utc must be >= start_utc")

        start_date = start.strftime("%Y-%m-%d")
        end_date = end.strftime("%Y-%m-%d")

        weather_payload = fetch_json(
            _OPEN_METEO_ARCHIVE_URL,
            params={
                "latitude": self.lat,
                "longitude": self.lon,
                "start_date": start_date,
                "end_date": end_date,
                "hourly": (
                    "temperature_2m,relative_humidity_2m,precipitation,"
                    "wind_speed_10m,wind_direction_10m"
                ),
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            },
            session=session,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            sleep_fn=self.sleep_fn,
        )
        weather_hourly = weather_payload.get("hourly")
        if not isinstance(weather_hourly, dict):
            raise IngestionAPIError("Open-Meteo archive payload missing 'hourly' object.")

        # Fetch historical hourly UV index from Open-Meteo Air Quality archive.
        uv_by_hour: dict[datetime, float | None] = {}
        try:
            aq_payload = fetch_json(
                _OPEN_METEO_AIR_QUALITY_URL,
                params={
                    "latitude": self.lat,
                    "longitude": self.lon,
                    "start_date": start_date,
                    "end_date": end_date,
                    "hourly": "uv_index",
                    "timezone": "UTC",
                },
                session=session,
                timeout_seconds=self.timeout_seconds,
                max_retries=self.max_retries,
                sleep_fn=self.sleep_fn,
            )
            aq_hourly = aq_payload.get("hourly")
            if isinstance(aq_hourly, dict):
                aq_times = aq_hourly.get("time") or []
                aq_uvs = aq_hourly.get("uv_index") or []
                for idx, t_str in enumerate(aq_times):
                    if isinstance(t_str, str) and idx < len(aq_uvs):
                        h_dt = floor_to_utc_hour(t_str, assume_utc_if_naive=True)
                        uv_by_hour[h_dt] = aq_uvs[idx]
        except IngestionAPIError:
            # Leave UV missing so R3 causal imputation handles gaps transparently without inventing data.
            uv_by_hour = {}

        return self._parse_hourly_table(
            weather_hourly,
            start_utc=start,
            end_utc=end,
            uv_override=uv_by_hour if uv_by_hour else None,
        )


# =============================================================================
# 4. FAULT-ISOLATED MULTI-SOURCE LIVE FETCHER (Rule 5)
# =============================================================================
def fetch_all_live_sources(
    settings: Settings,
    *,
    session: requests.Session | None = None,
    reference_utc: datetime | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> LiveIngestionBundle:
    """Fetch live Lahore observations across OpenWeather, AQICN, and Open-Meteo.

    Isolates per-source failures so one or two unavailable APIs never crash the
    hourly pipeline, and sanitizes all error strings before returning.
    """
    ref_utc = (
        ensure_utc(reference_utc)
        if reference_utc is not None
        else datetime.now(tz=UTC_TZ)
    )
    errors: dict[str, str] = {}
    ow_rec: OpenWeatherRecord | None = None
    aqicn_rec: AQICNRecord | None = None
    om_rec: OpenMeteoRecord | None = None

    ow_key = settings.openweather_api_key.get_secret_value()
    aqi_key = settings.aqicn_api_key.get_secret_value()
    known_secrets = [s for s in (ow_key, aqi_key) if s]

    try:
        ow_client = OpenWeatherClient(
            ow_key,
            lat=settings.target_lat,
            lon=settings.target_lon,
            sleep_fn=sleep_fn,
        )
        ow_rec = ow_client.fetch_live(session=session, reference_utc=ref_utc)
    except Exception as exc:  # noqa: BLE001
        errors["openweather"] = redact_exception(exc, extra_secrets=known_secrets)

    try:
        aqicn_client = AQICNClient(
            aqi_key,
            lat=settings.target_lat,
            lon=settings.target_lon,
            sleep_fn=sleep_fn,
        )
        aqicn_rec = aqicn_client.fetch_live(session=session, reference_utc=ref_utc)
    except Exception as exc:  # noqa: BLE001
        errors["aqicn"] = redact_exception(exc, extra_secrets=known_secrets)

    try:
        om_client = OpenMeteoClient(
            lat=settings.target_lat,
            lon=settings.target_lon,
            sleep_fn=sleep_fn,
        )
        om_rec = om_client.fetch_live(session=session, reference_utc=ref_utc)
    except Exception as exc:  # noqa: BLE001
        errors["open_meteo"] = redact_exception(exc, extra_secrets=known_secrets)

    return LiveIngestionBundle(
        fetched_at_utc=ref_utc,
        openweather=ow_rec,
        aqicn=aqicn_rec,
        open_meteo=om_rec,
        errors=errors,
    )
