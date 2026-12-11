"""Official US-EPA 0-500 AQI calculation from raw pollutant concentrations (R2, R3).

OpenWeather's /air_pollution endpoint returns `main.aqi` on a discrete 1-5 scale,
whereas AQICN reports the US-EPA 0-500 scale. Per project rules, we NEVER average
or mix the 1-5 index with 0-500. Instead, we convert OpenWeather's raw pollutant
concentrations (ug/m^3) directly into US-EPA 0-500 sub-indices using official EPA
piecewise linear breakpoints and take the maximum sub-index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Standard molar volume (L/mol) at 25 C and 1 atm used by US-EPA gas conversions.
_MOLAR_VOLUME_25C = 24.45
_MW_NO2 = 46.0055
_MW_SO2 = 64.066
_MW_CO = 28.0101
_MW_O3 = 48.00

# Upper physical cap matching METRIC_SPECS["aqi"].max_value for extreme Lahore smog (>500).
_MAX_AQI_CAP = 1000.0

# Breakpoint tuple format: (bp_lo, bp_hi, aqi_lo, aqi_hi)
_BreakpointTable = tuple[tuple[float, float, int, int], ...]

_PM25_BREAKPOINTS: _BreakpointTable = (
    (0.0, 12.0, 0, 50),
    (12.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 150.4, 151, 200),
    (150.5, 250.4, 201, 300),
    (250.5, 350.4, 301, 400),
    (350.5, 500.4, 401, 500),
)

_PM10_BREAKPOINTS: _BreakpointTable = (
    (0.0, 54.0, 0, 50),
    (55.0, 154.0, 51, 100),
    (155.0, 254.0, 101, 150),
    (255.0, 354.0, 151, 200),
    (355.0, 424.0, 201, 300),
    (425.0, 504.0, 301, 400),
    (505.0, 604.0, 401, 500),
)

# NO2 in ppb (truncated to integer)
_NO2_PPB_BREAKPOINTS: _BreakpointTable = (
    (0.0, 53.0, 0, 50),
    (54.0, 100.0, 51, 100),
    (101.0, 360.0, 101, 150),
    (361.0, 649.0, 151, 200),
    (650.0, 1249.0, 201, 300),
    (1250.0, 1649.0, 301, 400),
    (1650.0, 2049.0, 401, 500),
)

# SO2 in ppb (truncated to integer)
_SO2_PPB_BREAKPOINTS: _BreakpointTable = (
    (0.0, 35.0, 0, 50),
    (36.0, 75.0, 51, 100),
    (76.0, 185.0, 101, 150),
    (186.0, 304.0, 151, 200),
    (305.0, 604.0, 201, 300),
    (605.0, 804.0, 301, 400),
    (805.0, 1004.0, 401, 500),
)

# CO in ppm (truncated to 0.1 ppm)
_CO_PPM_BREAKPOINTS: _BreakpointTable = (
    (0.0, 4.4, 0, 50),
    (4.5, 9.4, 51, 100),
    (9.5, 12.4, 101, 150),
    (12.5, 15.4, 151, 200),
    (15.5, 30.4, 201, 300),
    (30.5, 40.4, 301, 400),
    (40.5, 50.4, 401, 500),
)

# O3 in ppm (truncated to 0.001 ppm; combined 8h <= 0.200 and 1h > 0.200 EPA ranges)
_O3_PPM_BREAKPOINTS: _BreakpointTable = (
    (0.000, 0.054, 0, 50),
    (0.055, 0.070, 51, 100),
    (0.071, 0.085, 101, 150),
    (0.086, 0.105, 151, 200),
    (0.106, 0.200, 201, 300),
    (0.201, 0.404, 301, 400),
    (0.405, 0.604, 401, 500),
)


@dataclass(frozen=True)
class AQIBreakdown:
    """Result of US-EPA AQI calculation across available pollutants."""

    aqi: float | None
    dominant_pollutant: str | None
    sub_indices: dict[str, float]


def _truncate(value: float, decimals: int) -> float:
    """Truncate non-negative float to `decimals` places per US-EPA AQI specification."""
    if decimals == 0:
        return float(math.floor(value + 1e-9))
    factor = 10.0**decimals
    return math.floor(value * factor + 1e-9) / factor


def _valid_concentration(value: float | int | None) -> float | None:
    """Return non-negative finite float or None if missing/negative/non-finite."""
    if value is None or isinstance(value, bool):
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _piecewise_aqi(cp: float, table: _BreakpointTable) -> float:
    """Evaluate EPA piecewise linear AQI, extrapolating above the top table tier up to 1000."""
    for bp_lo, bp_hi, i_lo, i_hi in table:
        if bp_lo <= cp <= bp_hi:
            raw = ((i_hi - i_lo) / (bp_hi - bp_lo)) * (cp - bp_lo) + i_lo
            return float(round(raw))

    # Severe smog beyond the 500 breakpoint (common in Lahore winter PM2.5 > 500.4 ug/m^3).
    last_lo, last_hi, last_i_lo, last_i_hi = table[-1]
    if cp > last_hi:
        slope = (last_i_hi - last_i_lo) / (last_hi - last_lo)
        extrapolated = last_i_hi + slope * (cp - last_hi)
        return float(min(round(extrapolated), _MAX_AQI_CAP))

    return 0.0


def compute_us_epa_aqi(
    *,
    pm2_5: float | int | None = None,
    pm10: float | int | None = None,
    o3: float | int | None = None,
    no2: float | int | None = None,
    so2: float | int | None = None,
    co: float | int | None = None,
) -> AQIBreakdown:
    """Convert raw pollutant concentrations (in ug/m^3) to US-EPA AQI (0-500+ scale)."""
    sub_indices: dict[str, float] = {}

    v_pm25 = _valid_concentration(pm2_5)
    if v_pm25 is not None:
        sub_indices["pm2_5"] = _piecewise_aqi(_truncate(v_pm25, 1), _PM25_BREAKPOINTS)

    v_pm10 = _valid_concentration(pm10)
    if v_pm10 is not None:
        sub_indices["pm10"] = _piecewise_aqi(_truncate(v_pm10, 0), _PM10_BREAKPOINTS)

    v_no2 = _valid_concentration(no2)
    if v_no2 is not None:
        no2_ppb = v_no2 * _MOLAR_VOLUME_25C / _MW_NO2
        sub_indices["no2"] = _piecewise_aqi(_truncate(no2_ppb, 0), _NO2_PPB_BREAKPOINTS)

    v_so2 = _valid_concentration(so2)
    if v_so2 is not None:
        so2_ppb = v_so2 * _MOLAR_VOLUME_25C / _MW_SO2
        sub_indices["so2"] = _piecewise_aqi(_truncate(so2_ppb, 0), _SO2_PPB_BREAKPOINTS)

    v_co = _valid_concentration(co)
    if v_co is not None:
        co_ppm = (v_co / 1000.0) * _MOLAR_VOLUME_25C / _MW_CO
        sub_indices["co"] = _piecewise_aqi(_truncate(co_ppm, 1), _CO_PPM_BREAKPOINTS)

    v_o3 = _valid_concentration(o3)
    if v_o3 is not None:
        o3_ppm = (v_o3 / 1000.0) * _MOLAR_VOLUME_25C / _MW_O3
        sub_indices["o3"] = _piecewise_aqi(_truncate(o3_ppm, 3), _O3_PPM_BREAKPOINTS)

    if not sub_indices:
        return AQIBreakdown(aqi=None, dominant_pollutant=None, sub_indices={})

    dominant_pollutant, max_aqi = max(sub_indices.items(), key=lambda kv: kv[1])
    return AQIBreakdown(
        aqi=max_aqi,
        dominant_pollutant=dominant_pollutant,
        sub_indices=sub_indices,
    )
