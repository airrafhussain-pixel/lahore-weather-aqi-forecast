"""Groq LLM client, deterministic fallbacks, and forecast-consistency verification (R6, R7, Rule 3, Rule 5)."""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime
from typing import Any, Callable

from src.analytics.eda import COMPASS_SECTORS
from src.config import Settings, format_karachi
from src.agents.hazard_rules import AUDIENCES, HazardEvent
from src.security.redaction import redact_exception, redact_text


class ReportContradictionError(ValueError):
    """Raised when an LLM-generated report contradicts the numerical 24-hour forecast."""


def _compass_label(deg: float) -> str:
    idx = int(((deg % 360.0) + 22.5) // 45.0) % 8
    return COMPASS_SECTORS[idx]


def summarize_24h_forecasts(forecast_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate 24-hour forecast trajectories into min/mean/max summary statistics per metric."""
    by_metric: dict[str, list[float]] = {}
    for row in forecast_rows:
        by_metric.setdefault(str(row["metric_name"]), []).append(
            float(row["forecast_value"])
        )

    summary: dict[str, Any] = {}
    for m, vals in by_metric.items():
        if not vals:
            continue
        summary[m] = {
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "mean": round(sum(vals) / len(vals), 2),
            "latest_24h": round(vals[-1], 2),
        }

    if "wind_dir_deg" in summary:
        summary["wind_dir_compass"] = _compass_label(summary["wind_dir_deg"]["latest_24h"])
    return summary


# =============================================================================
# DETERMINISTIC FALLBACK TEMPLATES (ALWAYS ACCURATE & NEVER CONTRADICT FORECASTS)
# =============================================================================
_AUDIENCE_TITLES: dict[str, str] = {
    "general_public": "General Public",
    "sensitive_groups": "Sensitive Groups (Children, Elderly, Asthma/Heart Patients)",
    "outdoor_workers": "Outdoor Workers (Construction, Traffic, Delivery, Agriculture)",
}

_ACTION_TIPS: dict[tuple[str, str], str] = {
    ("aqi", "general_public"): "Limit prolonged outdoor exertion, keep windows closed during evening/morning smog peaks, and wear a fitted N95/KN95 mask outdoors.",
    ("aqi", "sensitive_groups"): "Remain indoors in filtered air where possible, keep rescue inhalers accessible, and avoid outdoor exercise.",
    ("aqi", "outdoor_workers"): "Use N95/KN95 respiratory PPE, rotate heavy outdoor tasks away from peak smog hours, and take indoor clean-air breaks.",
    ("temperature", "general_public"): "Stay hydrated, avoid direct afternoon sun, and check on vulnerable neighbors during extreme temperatures.",
    ("temperature", "sensitive_groups"): "Maintain safe indoor thermal comfort and watch closely for dizziness, dehydration, or chill symptoms.",
    ("temperature", "outdoor_workers"): "Follow OSHA hydration/shade rest cycles every hour and schedule heavy physical work for cooler hours.",
    ("precipitation", "general_public"): "Expect wet roads and localized urban ponding in low-lying Lahore underpasses; allow extra travel time.",
    ("precipitation", "sensitive_groups"): "Avoid flood-prone streets and damp outdoor exposure during active rainfall.",
    ("precipitation", "outdoor_workers"): "Use waterproof high-visibility gear, secure electrical tools, and pause elevated work during heavy downpours.",
    ("humidity", "general_public"): "High moisture may reduce night/morning visibility via fog or increase mugginess; drive cautiously.",
    ("humidity", "sensitive_groups"): "Monitor airway comfort closely as extreme humidity or dryness can trigger respiratory irritation.",
    ("humidity", "outdoor_workers"): "Increase water/electrolyte intake and pace exertion when high humidity elevates heat stress.",
    ("uv_index", "general_public"): "Apply broad-spectrum SPF 30+ sunscreen, wear UV-blocking sunglasses, and seek shade around solar noon.",
    ("uv_index", "sensitive_groups"): "Minimize direct sun exposure between 11:00 and 15:00 PKT and wear protective long sleeves and hats.",
    ("uv_index", "outdoor_workers"): "Wear wide-brim sun protection, UV eyewear, and long breathable sleeves, using shaded rest areas midday.",
    ("wind", "general_public"): "Secure loose balcony/rooftop items and watch for blowing dust reducing road visibility.",
    ("wind", "sensitive_groups"): "Wear protective eyewear and masks outdoors to prevent windborne dust irritation.",
    ("wind", "outdoor_workers"): "Suspend crane/scaffolding lifts during strong gusts and wear dust goggles and respiratory protection.",
}


def build_deterministic_alerts(
    hazards: list[HazardEvent],
) -> dict[str, str]:
    """Generate deterministic audience-specific hazard alerts for all 3 audiences (R6)."""
    alerts: dict[str, str] = {}
    for aud in AUDIENCES:
        aud_hazards = [h for h in hazards if h.audience == aud]
        if not aud_hazards:
            alerts[aud] = (
                f"{_AUDIENCE_TITLES[aud]}: No weather or air-quality hazards exceed "
                "safety thresholds over the next 24 hours in Lahore."
            )
            continue

        lines = [f"{_AUDIENCE_TITLES[aud]} — {len(aud_hazards)} Active Advisory(s):"]
        for h in aud_hazards:
            tip = _ACTION_TIPS.get(
                (h.metric_group, aud),
                "Follow local safety precautions during peak hours.",
            )
            lines.append(
                f"- [{h.severity.upper()}] {h.rule_description}: peak {h.peak_value} {h.unit} "
                f"around {h.peak_time_pkt} ({h.authority_source}). {tip}"
            )
        alerts[aud] = "\n".join(lines)
    return alerts


def build_deterministic_weather_report(
    origin_utc: datetime,
    forecast_summary: dict[str, Any],
    hazards: list[HazardEvent],
    audience_alerts: dict[str, str],
) -> str:
    """Build a deterministic, numerically exact news-style Lahore weather & AQI report (R6)."""
    issued_pkt = format_karachi(origin_utc)
    aqi_s = forecast_summary.get("aqi", {"min": 0.0, "max": 0.0, "mean": 0.0})
    temp_s = forecast_summary.get("temperature_c", {"min": 0.0, "max": 0.0, "mean": 0.0})
    prec_s = forecast_summary.get("precip_mm", {"min": 0.0, "max": 0.0, "mean": 0.0})
    rprob_s = forecast_summary.get("rain_prob", {"min": 0.0, "max": 0.0, "mean": 0.0})
    hum_s = forecast_summary.get("humidity_pct", {"min": 0.0, "max": 0.0, "mean": 0.0})
    uv_s = forecast_summary.get("uv_index", {"min": 0.0, "max": 0.0, "mean": 0.0})
    wspd_s = forecast_summary.get("wind_speed_ms", {"min": 0.0, "max": 0.0, "mean": 0.0})
    wdir_s = forecast_summary.get("wind_dir_deg", {"latest_24h": 0.0})
    compass = forecast_summary.get("wind_dir_compass", "N")

    rain_pct_max = round(float(rprob_s["max"]) * 100.0, 1)

    headline = (
        f"LAHORE 24-HOUR WEATHER & AIR-QUALITY DESK ({issued_pkt}) — "
        + (
            f"Health and weather advisories are in effect across {len({h.metric_group for h in hazards})} metric group(s)."
            if hazards
            else "Calm, non-hazardous weather and air-quality conditions are projected over the next 24 hours."
        )
    )

    body = (
        f"Temperatures across Lahore are projected to range between {temp_s['min']}°C and "
        f"{temp_s['max']}°C (averaging {temp_s['mean']}°C), with relative humidity moving "
        f"between {hum_s['min']}% and {hum_s['max']}%. "
        f"Air quality on the US-EPA scale is forecast between AQI {aqi_s['min']} and "
        f"AQI {aqi_s['max']} (mean AQI {aqi_s['mean']}). "
        f"Hourly precipitation is forecast up to {prec_s['max']} mm with peak rain "
        f"probability at {rain_pct_max}%. "
        f"Daytime solar UV Index will peak at {uv_s['max']} UVI, accompanied by winds of "
        f"{wspd_s['min']} to {wspd_s['max']} m/s prevailing from the {compass} "
        f"({wdir_s.get('latest_24h', 0.0)}°)."
    )

    advisory_section = "\n\nPublic & Occupational Guidance:\n" + "\n".join(
        audience_alerts[aud] for aud in AUDIENCES if aud in audience_alerts
    )
    return f"{headline}\n\n{body}{advisory_section}"


# =============================================================================
# ANTI-HALLUCINATION / FORECAST CONSISTENCY VALIDATOR (Rule 5)
# =============================================================================
_HEAVY_RAIN_CLAIMS_RE = re.compile(
    r"\b(?:heavy\s+rain|torrential|downpour|thunderstorm|flash\s+flood|flooding)\b",
    re.IGNORECASE,
)
_RAIN_MENTION_RE = re.compile(
    r"\b(?:rain|rainfall|shower|showers|precipitation|downpour|storm|wet)\b",
    re.IGNORECASE,
)
_CLEAN_AIR_CLAIMS_RE = re.compile(
    r"\b(?:clean\s+air|good\s+air\s+quality|fresh\s+air|excellent\s+air\s+quality|healthy\s+air)\b",
    re.IGNORECASE,
)
_TOXIC_SMOG_CLAIMS_RE = re.compile(
    r"\b(?:hazardous\s+smog|toxic\s+air|severe\s+smog|dangerous\s+air\s+quality)\b",
    re.IGNORECASE,
)
_CELSIUS_NUMBER_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:°\s*C|degrees?\s+Celsius)\b", re.IGNORECASE)


def validate_report_consistency(
    report_text: str,
    forecast_summary: dict[str, Any],
    hazards: list[HazardEvent],
) -> None:
    """Verify an LLM-written report is coherent and does not contradict numerical forecasts (Rule 5)."""
    cleaned = (report_text or "").strip()
    if len(cleaned) < 50:
        raise ReportContradictionError("LLM report is empty or too short (< 50 characters).")

    max_precip = float(forecast_summary.get("precip_mm", {}).get("max", 0.0))
    max_rprob = float(forecast_summary.get("rain_prob", {}).get("max", 0.0))
    max_aqi = float(forecast_summary.get("aqi", {}).get("max", 0.0))

    # 1. Precipitation contradiction checks (heavy rain/flooding claims require >= moderate rain threshold).
    if max_precip < 2.5 and max_rprob < 0.70 and _HEAVY_RAIN_CLAIMS_RE.search(cleaned):
        raise ReportContradictionError(
            f"Report claims heavy rain/storms despite low rain forecast (max_precip={max_precip} mm, "
            f"max_rain_prob={max_rprob})."
        )
    has_heavy_rain_hazard = any(
        h.metric_group == "precipitation" and h.severity in ("high", "very_high", "extreme")
        for h in hazards
    )
    if has_heavy_rain_hazard and not _RAIN_MENTION_RE.search(cleaned):
        raise ReportContradictionError(
            "Report omitted precipitation warning despite an active high-severity rain hazard."
        )

    # 2. AQI contradiction checks.
    if max_aqi >= 151.0 and _CLEAN_AIR_CLAIMS_RE.search(cleaned):
        raise ReportContradictionError(
            f"Report claims clean/good air quality despite unhealthy forecasted AQI ({max_aqi})."
        )
    if 0.0 < max_aqi <= 50.0 and _TOXIC_SMOG_CLAIMS_RE.search(cleaned):
        raise ReportContradictionError(
            f"Report claims hazardous/toxic smog despite Good forecasted AQI ({max_aqi})."
        )

    # 3. Temperature numerical bounds check when °C numbers are cited.
    temp_info = forecast_summary.get("temperature_c")
    if isinstance(temp_info, dict) and "min" in temp_info and "max" in temp_info:
        lo_allowed = float(temp_info["min"]) - 4.0
        hi_allowed = float(temp_info["max"]) + 4.0
        cited_temps = [float(m) for m in _CELSIUS_NUMBER_RE.findall(cleaned)]
        if cited_temps and all(t < lo_allowed or t > hi_allowed for t in cited_temps):
            raise ReportContradictionError(
                f"Cited Celsius temperatures {cited_temps} contradict forecast range "
                f"[{temp_info['min']}°C, {temp_info['max']}°C]."
            )


# =============================================================================
# GROQ LLM CALLER WITH FULL TELEMETRY & FALLBACK LOGGING (R6, R7, Rule 3)
# =============================================================================
class GroqReasoningClient:
    """Executes Groq LLM calls with latency telemetry, secret stripping, and deterministic fallbacks."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm_invoke_fn: Callable[[str], str] | None = None,
    ) -> None:
        self._settings = settings
        self._llm_invoke_fn = llm_invoke_fn

    @property
    def _secrets(self) -> tuple[str, ...]:
        groq_key = self._settings.groq_api_key.get_secret_value()
        return (groq_key,) if groq_key else ()

    def _invoke_raw_llm(self, prompt: str) -> str:
        if self._llm_invoke_fn is not None:
            return self._llm_invoke_fn(prompt)

        api_key = self._settings.groq_api_key.get_secret_value().strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is unset; switching to deterministic fallback.")

        from langchain_groq import ChatGroq

        chat = ChatGroq(
            api_key=api_key,  # type: ignore[arg-type]
            model=self._settings.groq_model,
            temperature=0.2,
            max_retries=1,
            timeout=20.0,
        )
        msg = chat.invoke(prompt)
        content = getattr(msg, "content", msg)
        return str(content) if content is not None else ""

    def generate_alerts_with_fallback(
        self,
        *,
        run_id: str,
        logged_at_utc: datetime,
        hazards: list[HazardEvent],
        forecast_summary: dict[str, Any],
    ) -> tuple[dict[str, str], bool, dict[str, Any], dict[str, Any] | None]:
        """Produce 3-audience alerts via Groq JSON output, falling back deterministically on any error."""
        fallback_alerts = build_deterministic_alerts(hazards)

        if not hazards:
            # Zero hazards -> deterministic clean status without wasting free-tier LLM quota.
            call_log = {
                "call_id": f"{run_id}__alert_agent__{uuid.uuid4().hex[:8]}",
                "run_id": run_id,
                "logged_at_utc": logged_at_utc,
                "agent_name": "alert_agent",
                "call_type": "agent_decision",
                "prompt": "Fixed hazard rule check across 6 metrics: 0 hazards triggered.",
                "response": json.dumps(fallback_alerts),
                "latency_ms": 0.0,
                "status": "no_hazards_deterministic",
                "used_fallback": 0,
                "decision_summary": "0 hazards detected across 6 metrics; emitted all-clear status.",
            }
            return fallback_alerts, False, call_log, None

        prompt = (
            "You are a public-health and meteorological safety specialist for Lahore, Pakistan.\n"
            "Write concise, actionable hazard alerts strictly matching these triggered rules.\n"
            "Return ONLY a valid JSON object with exact keys: "
            '"general_public", "sensitive_groups", "outdoor_workers".\n'
            f"Forecast summary: {json.dumps(forecast_summary)}\n"
            f"Triggered hazards: {json.dumps([h.to_dict() for h in hazards])}"
        )

        t0 = time.perf_counter()
        try:
            raw_reply = self._invoke_raw_llm(prompt)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cleaned_json = raw_reply.strip()
            if cleaned_json.startswith("```"):
                cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned_json).strip()
            parsed = json.loads(cleaned_json)
            if not isinstance(parsed, dict) or not all(
                isinstance(parsed.get(aud), str) and len(parsed[aud].strip()) >= 15
                for aud in AUDIENCES
            ):
                raise ValueError("LLM alert JSON missing required audience keys or empty strings.")

            alerts = {aud: redact_text(parsed[aud].strip(), extra_secrets=self._secrets) for aud in AUDIENCES}
            call_log = {
                "call_id": f"{run_id}__alert_agent__{uuid.uuid4().hex[:8]}",
                "run_id": run_id,
                "logged_at_utc": logged_at_utc,
                "agent_name": "alert_agent",
                "call_type": "llm_call",
                "prompt": redact_text(prompt, extra_secrets=self._secrets),
                "response": json.dumps(alerts),
                "latency_ms": latency_ms,
                "status": "success",
                "used_fallback": 0,
                "decision_summary": f"Generated LLM alerts for {len(hazards)} active hazard(s).",
            }
            return alerts, False, call_log, None
        except Exception as exc:  # noqa: BLE001
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_msg = redact_exception(exc, extra_secrets=self._secrets)
            call_log = {
                "call_id": f"{run_id}__alert_agent__{uuid.uuid4().hex[:8]}",
                "run_id": run_id,
                "logged_at_utc": logged_at_utc,
                "agent_name": "alert_agent",
                "call_type": "llm_call",
                "prompt": redact_text(prompt, extra_secrets=self._secrets),
                "response": json.dumps(fallback_alerts),
                "latency_ms": latency_ms,
                "status": "fallback_used",
                "used_fallback": 1,
                "decision_summary": f"LLM failed ({type(exc).__name__}); used deterministic alert rules.",
            }
            failure_log = {
                "failure_id": f"{run_id}__alert_fail__{uuid.uuid4().hex[:8]}",
                "run_id": run_id,
                "failed_at_utc": logged_at_utc,
                "agent_name": "alert_agent",
                "error_type": type(exc).__name__,
                "sanitized_error": err_msg,
                "prompt_snippet": redact_text(prompt[:240], extra_secrets=self._secrets),
                "fallback_action": "deterministic_hazard_templates",
            }
            return fallback_alerts, True, call_log, failure_log

    def generate_weather_report_with_fallback(
        self,
        *,
        run_id: str,
        logged_at_utc: datetime,
        forecast_summary: dict[str, Any],
        hazards: list[HazardEvent],
        audience_alerts: dict[str, str],
    ) -> tuple[str, bool, dict[str, Any], dict[str, Any] | None]:
        """Write one news-style Lahore weather report via Groq, verifying numerical consistency."""
        fallback_report = build_deterministic_weather_report(
            logged_at_utc, forecast_summary, hazards, audience_alerts
        )
        prompt = (
            "You are a senior broadcast weather journalist reporting for Lahore, Pakistan (PKT).\n"
            "Write ONE concise, engaging 2-3 paragraph news-style 24-hour weather and air-quality "
            "report covering all six metrics (US-EPA AQI, temperature in °C, precipitation in mm "
            "and rain probability %, humidity %, UV Index, and wind speed/direction) plus active alerts.\n"
            "CRITICAL RULE: Every number and condition MUST strictly match the provided forecast JSON. "
            "Never invent rain on a dry forecast or claim clean air when AQI >= 151.\n"
            f"Forecast summary: {json.dumps(forecast_summary)}\n"
            f"Active alerts: {json.dumps(audience_alerts)}"
        )

        t0 = time.perf_counter()
        try:
            raw_reply = self._invoke_raw_llm(prompt)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cleaned_report = redact_text(raw_reply.strip(), extra_secrets=self._secrets)
            validate_report_consistency(cleaned_report, forecast_summary, hazards)

            call_log = {
                "call_id": f"{run_id}__report_agent__{uuid.uuid4().hex[:8]}",
                "run_id": run_id,
                "logged_at_utc": logged_at_utc,
                "agent_name": "weather_report_agent",
                "call_type": "llm_call",
                "prompt": redact_text(prompt, extra_secrets=self._secrets),
                "response": cleaned_report,
                "latency_ms": latency_ms,
                "status": "success",
                "used_fallback": 0,
                "decision_summary": "Generated verified news-style Lahore weather report via LLM.",
            }
            return cleaned_report, False, call_log, None
        except Exception as exc:  # noqa: BLE001
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_msg = redact_exception(exc, extra_secrets=self._secrets)
            call_log = {
                "call_id": f"{run_id}__report_agent__{uuid.uuid4().hex[:8]}",
                "run_id": run_id,
                "logged_at_utc": logged_at_utc,
                "agent_name": "weather_report_agent",
                "call_type": "llm_call",
                "prompt": redact_text(prompt, extra_secrets=self._secrets),
                "response": fallback_report,
                "latency_ms": latency_ms,
                "status": "fallback_used",
                "used_fallback": 1,
                "decision_summary": (
                    f"LLM report failed/rejected ({type(exc).__name__}); "
                    "emitted deterministic news bulletin."
                ),
            }
            failure_log = {
                "failure_id": f"{run_id}__report_fail__{uuid.uuid4().hex[:8]}",
                "run_id": run_id,
                "failed_at_utc": logged_at_utc,
                "agent_name": "weather_report_agent",
                "error_type": type(exc).__name__,
                "sanitized_error": err_msg,
                "prompt_snippet": redact_text(prompt[:240], extra_secrets=self._secrets),
                "fallback_action": "deterministic_news_weather_report",
            }
            return fallback_report, True, call_log, failure_log
