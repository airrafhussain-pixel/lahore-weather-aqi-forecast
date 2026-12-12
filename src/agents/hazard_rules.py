"""Fixed authoritative hazard rules across all 6 metric groups & 3 audiences (R6, R10, Rule 5)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from src.config import ensure_utc, format_karachi

AUDIENCES: tuple[str, ...] = (
    "general_public",
    "sensitive_groups",
    "outdoor_workers",
)

_SEVERITY_RANK: dict[str, int] = {
    "advisory": 1,
    "moderate": 2,
    "high": 3,
    "very_high": 4,
    "extreme": 5,
}


@dataclass(frozen=True)
class HazardEvent:
    """Single audience-targeted hazard triggered by fixed deterministic threshold rules."""

    metric_group: str
    metric_name: str
    audience: str
    severity: str
    peak_value: float
    unit: str
    rule_description: str
    authority_source: str
    peak_time_utc: str
    peak_time_pkt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _register_candidate(
    best_by_key: dict[tuple[str, str], HazardEvent],
    event: HazardEvent,
) -> None:
    key = (event.metric_group, event.audience)
    prev = best_by_key.get(key)
    if prev is None:
        best_by_key[key] = event
        return
    if _SEVERITY_RANK[event.severity] > _SEVERITY_RANK[prev.severity]:
        best_by_key[key] = event
    elif (
        _SEVERITY_RANK[event.severity] == _SEVERITY_RANK[prev.severity]
        and abs(event.peak_value) > abs(prev.peak_value)
    ):
        best_by_key[key] = event


def evaluate_single_hour_point(
    point: dict[str, float],
    target_time_utc: datetime,
) -> list[HazardEvent]:
    """Evaluate fixed hazard thresholds for one forecasted timestamp across all 6 metrics."""
    ts_utc_str = ensure_utc(target_time_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_pkt_str = format_karachi(target_time_utc)
    found: list[HazardEvent] = []

    def _emit(
        group: str,
        metric: str,
        aud: str,
        sev: str,
        val: float,
        unit: str,
        rule: str,
        src: str,
    ) -> None:
        found.append(
            HazardEvent(
                metric_group=group,
                metric_name=metric,
                audience=aud,
                severity=sev,
                peak_value=round(float(val), 3),
                unit=unit,
                rule_description=rule,
                authority_source=src,
                peak_time_utc=ts_utc_str,
                peak_time_pkt=ts_pkt_str,
            )
        )

    # 1. AQI (US-EPA / Punjab EPD)
    aqi = point.get("aqi")
    if aqi is not None:
        if aqi >= 301.0:
            for aud in AUDIENCES:
                _emit("aqi", "aqi", aud, "extreme", aqi, "AQI", "AQI >= 301 (Hazardous)", "US-EPA / Punjab EPD")
        elif aqi >= 201.0:
            for aud in AUDIENCES:
                _emit("aqi", "aqi", aud, "very_high", aqi, "AQI", "AQI >= 201 (Very Unhealthy)", "US-EPA / Punjab EPD")
        elif aqi >= 151.0:
            for aud in AUDIENCES:
                _emit("aqi", "aqi", aud, "high", aqi, "AQI", "AQI >= 151 (Unhealthy)", "US-EPA / Punjab EPD")
        elif aqi >= 101.0:
            _emit(
                "aqi",
                "aqi",
                "sensitive_groups",
                "moderate",
                aqi,
                "AQI",
                "AQI >= 101 (Unhealthy for Sensitive Groups)",
                "US-EPA / Punjab EPD",
            )

    # 2. Temperature (PMD Pakistan / OSHA-NIOSH)
    temp = point.get("temperature_c")
    if temp is not None:
        if temp >= 45.0:
            for aud in AUDIENCES:
                _emit("temperature", "temperature_c", aud, "extreme", temp, "°C", "Temp >= 45°C (Severe Heatwave)", "PMD / WHO")
        elif temp >= 40.0:
            for aud in AUDIENCES:
                _emit("temperature", "temperature_c", aud, "very_high", temp, "°C", "Temp >= 40°C (Heatwave)", "PMD / OSHA")
        else:
            if temp >= 38.0:
                _emit("temperature", "temperature_c", "sensitive_groups", "high", temp, "°C", "Temp >= 38°C (Heat Stress)", "PMD / WHO")
            if temp >= 36.0:
                _emit("temperature", "temperature_c", "outdoor_workers", "moderate", temp, "°C", "Temp >= 36°C (Occupational Heat Precaution)", "OSHA-NIOSH")

        if temp <= 2.0:
            for aud in AUDIENCES:
                _emit("temperature", "temperature_c", aud, "high", temp, "°C", "Temp <= 2°C (Cold Wave)", "PMD / WHO")
        elif temp <= 4.0:
            _emit("temperature", "temperature_c", "sensitive_groups", "moderate", temp, "°C", "Temp <= 4°C (Chilly / Hypothermia Precaution)", "WHO")

    # 3. Precipitation (mm/h & rain_prob) (WMO / PMD)
    precip = point.get("precip_mm", 0.0)
    rain_prob = point.get("rain_prob", 0.0)
    if precip is not None and precip >= 7.6:
        for aud in AUDIENCES:
            _emit("precipitation", "precip_mm", aud, "very_high", precip, "mm/h", "Precip >= 7.6 mm/h (Heavy Rain)", "WMO / PMD")
    elif rain_prob is not None and rain_prob >= 0.80:
        for aud in AUDIENCES:
            _emit("precipitation", "rain_prob", aud, "high", rain_prob * 100.0, "%", "Rain Probability >= 80%", "WMO / PMD")
    else:
        if precip is not None and precip >= 2.5:
            for aud in ("sensitive_groups", "outdoor_workers"):
                _emit("precipitation", "precip_mm", aud, "moderate", precip, "mm/h", "Precip >= 2.5 mm/h (Moderate Rain)", "WMO / PMD")
        elif rain_prob is not None and rain_prob >= 0.70:
            for aud in ("sensitive_groups", "outdoor_workers"):
                _emit("precipitation", "rain_prob", aud, "advisory", rain_prob * 100.0, "%", "Rain Probability >= 70%", "WMO / PMD")

    # 4. Humidity (NOAA / WHO / OSHA)
    hum = point.get("humidity_pct")
    if hum is not None:
        if hum >= 90.0:
            for aud in AUDIENCES:
                _emit("humidity", "humidity_pct", aud, "high", hum, "%", "Humidity >= 90% (Dense Fog / Thermal Muggy Risk)", "NOAA / PMD")
        else:
            if hum >= 85.0:
                _emit("humidity", "humidity_pct", "sensitive_groups", "moderate", hum, "%", "Humidity >= 85% (Respiratory / Asthma Trigger)", "WHO")
            if hum >= 80.0 and temp is not None and temp >= 32.0:
                _emit("humidity", "humidity_pct", "outdoor_workers", "high", hum, "%", "Humidity >= 80% with Temp >= 32°C (Heat-Index Hazard)", "OSHA / NOAA")

        if hum <= 15.0:
            for aud in AUDIENCES:
                _emit("humidity", "humidity_pct", aud, "moderate", hum, "%", "Humidity <= 15% (Extreme Dryness / Dehydration Risk)", "WHO")
        elif hum <= 20.0:
            _emit("humidity", "humidity_pct", "sensitive_groups", "advisory", hum, "%", "Humidity <= 20% (Dry Airway Irritation)", "WHO")

    # 5. UV Index (WHO / WMO Global Solar UV Index)
    uv = point.get("uv_index")
    if uv is not None:
        if uv >= 11.0:
            for aud in AUDIENCES:
                _emit("uv_index", "uv_index", aud, "extreme", uv, "UVI", "UV Index >= 11 (Extreme UV)", "WHO / WMO")
        elif uv >= 8.0:
            for aud in AUDIENCES:
                _emit("uv_index", "uv_index", aud, "very_high", uv, "UVI", "UV Index >= 8 (Very High UV)", "WHO / WMO")
        else:
            if uv >= 6.0:
                _emit("uv_index", "uv_index", "outdoor_workers", "high", uv, "UVI", "UV Index >= 6 (High UV — Midday Shade/PPE)", "WHO / WMO")
                _emit("uv_index", "uv_index", "sensitive_groups", "high", uv, "UVI", "UV Index >= 6 (High UV)", "WHO / WMO")
            elif uv >= 3.0:
                _emit("uv_index", "uv_index", "sensitive_groups", "moderate", uv, "UVI", "UV Index >= 3 (Moderate UV — Sun Protection)", "WHO / WMO")

    # 6. Wind Speed (WMO Beaufort / PMD Dust-Storm Advisory)
    wind = point.get("wind_speed_ms")
    if wind is not None:
        if wind >= 17.2:
            for aud in AUDIENCES:
                _emit("wind", "wind_speed_ms", aud, "extreme", wind, "m/s", "Wind >= 17.2 m/s (Gale / Severe Dust Storm)", "WMO / PMD")
        elif wind >= 13.9:
            for aud in AUDIENCES:
                _emit("wind", "wind_speed_ms", aud, "very_high", wind, "m/s", "Wind >= 13.9 m/s (High Wind)", "WMO / PMD")
        else:
            if wind >= 10.8:
                _emit("wind", "wind_speed_ms", "outdoor_workers", "high", wind, "m/s", "Wind >= 10.8 m/s (Strong Breeze — Scaffolding/Crane Precaution)", "WMO / OSHA")
                _emit("wind", "wind_speed_ms", "sensitive_groups", "high", wind, "m/s", "Wind >= 10.8 m/s (Airborne Dust Risk)", "WMO / PMD")
            elif wind >= 8.0:
                _emit("wind", "wind_speed_ms", "sensitive_groups", "moderate", wind, "m/s", "Wind >= 8.0 m/s (Dust Suspension Precaution)", "WMO / PMD")

    return found


def evaluate_24h_forecast_hazards(
    forecast_rows: list[dict[str, Any]],
) -> tuple[list[HazardEvent], str]:
    """Evaluate all forecasted hours and aggregate worst peak hazard per `(metric_group, audience)`.

    Returns `(sorted_hazards, deterministic_alert_fingerprint)` so consecutive hours with the
    same active hazard tiers do not trigger redundant new-alert storms (Rule 5).
    """
    if not forecast_rows:
        return [], "none"

    by_target_hour: dict[datetime, dict[str, float]] = {}
    for row in forecast_rows:
        t_dt = ensure_utc(row["target_timestamp_utc"])
        bucket = by_target_hour.setdefault(t_dt, {})
        bucket[str(row["metric_name"])] = float(row["forecast_value"])

    best_by_key: dict[tuple[str, str], HazardEvent] = {}
    for t_dt in sorted(by_target_hour):
        for ev in evaluate_single_hour_point(by_target_hour[t_dt], t_dt):
            _register_candidate(best_by_key, ev)

    hazards = sorted(
        best_by_key.values(),
        key=lambda h: (-_SEVERITY_RANK[h.severity], h.metric_group, h.audience),
    )
    if not hazards:
        return [], "none"

    fingerprint = "|".join(
        sorted(f"{h.metric_group}:{h.audience}:{h.severity}" for h in hazards)
    )
    return hazards, fingerprint
