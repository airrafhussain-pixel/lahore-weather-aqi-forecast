# System Requirements Specification (`R1`–`R11`)

## Project Objective
A fully managed serverless machine learning and agentic system that forecasts **six weather and air-quality metrics for Lahore** (`31.5204° N, 74.3587° E`) **24 hours ahead**, powered by Hopsworks Feature Store & Model Registry, a 4-node LangGraph agent layer, GitHub Actions CI/CD, and a public Streamlit dashboard.

---

## R1: Technology Stack
- **Runtime:** Python 3.11 (all timestamps stored in `UTC` and displayed in `Asia/Karachi`).
- **Feature Store & Model Registry:** Hopsworks Serverless.
- **Data APIs (100% Free Tier):**
  - **OpenWeather Free API:** Current weather (`/data/2.5/weather`), 5-day/3-hour forecast (`pop` via `/data/2.5/forecast`), live air pollution (`/data/2.5/air_pollution`), and historical air pollution (`/data/2.5/air_pollution/history`).
  - **AQICN Free API:** Live Lahore US-EPA AQI & pollutant sub-indices (`/feed/geo:31.5204;74.3587/`).
  - **Open-Meteo Free API (Approved Supplement):** Historical hourly weather/UV archive (`archive-api.open-meteo.com`) for backfill and live hourly UV Index (`api.open-meteo.com`), which cardless OpenWeather/AQICN free tiers do not provide.
- **Model Families:**
  - Statistical: **SARIMAX** (`statsmodels`)
  - Classical ML: **Ridge Regression** and **Random Forest** (`scikit-learn`)
  - Deep Learning: **LSTM** (`torch` CPU)
- **Explainability:** **SHAP** (`shap`).
- **Agent Orchestration & LLM:** **LangGraph** + **Groq API** (`llama-3.3-70b-versatile`) with deterministic template fallbacks.
- **CI/CD:** **GitHub Actions** running from default branch `develop` (never touching `main`).
- **Web Dashboard:** **Streamlit** deployed on **Streamlit Community Cloud**.
- **Testing:** `pytest` & `pytest-cov` with mocked external services and edge-case coverage.

---

## R2: Target Metrics (24-Hour-Ahead Forecasts for Lahore)

| # | Metric Group | Target Column(s) | Units & Valid Bounds | Modeling / Scale Notes |
|---|---|---|---|---|
| 1 | **AQI** | `aqi` | US-EPA AQI (`[0, 500+]`, clip `< 0` to `0`) | OpenWeather raw pollutants (`pm2_5`, `pm10`, `o3`, `no2`, `so2`, `co` in $\mu\text{g/m}^3$) converted to **US-EPA 0–500 AQI** via official EPA piecewise linear breakpoints; never averaged raw against OpenWeather's `1–5` index. |
| 2 | **Temperature** | `temperature_c` | `°C` (`[-20, 60]`) | Continuous regression. |
| 3 | **Precipitation** | `precip_mm`, `rain_prob` | `mm/h` (`>= 0`), probability (`[0.0, 1.0]` / `0–100%`) | `rain_prob` ground truth at $t+24\text{h}$ is binary rain occurrence $\mathbb{I}(\text{precip\_mm}_{t+24} \ge 0.1\text{ mm})$; model outputs calibrated probability $\hat{p} \in [0,1]$. |
| 4 | **Humidity** | `humidity_pct` | `%` (`[0, 100]`) | Continuous regression, clipped to `[0, 100]`. |
| 5 | **UV Index** | `uv_index` | Index (`[0, 18]`, `0` at night) | Continuous regression, clipped `>= 0`. |
| 6 | **Wind** | `wind_speed_ms`, `wind_dir_deg` | Speed `m/s` (`>= 0`), Direction `[0, 360)` degrees | Circular wind direction modeled via $(\sin\theta, \cos\theta)$ components, reconstructed with $\operatorname{atan2}(\hat{s}_{\sin}, \hat{s}_{\cos}) \bmod 360^\circ$. |

---

## R3: Feature Pipeline (Hourly)
- Fetch raw hourly weather and pollutant observations for Lahore.
- **Source Fusion & Alignment:** Floor/align observations to hourly UTC timestamps (`timestamp_utc`). Prioritize fresh AQICN US-EPA AQI when within staleness window, fuse/fallback with EPA-converted OpenWeather AQI, fuse live weather from OpenWeather + Open-Meteo UV, and retain source-quality flags.
- **Causal Imputation (Zero Future Leakage):** Forward-fill / causal linear extrapolate short gaps using **past observations only** (never centered or backward-looking windows), falling back to historical same-hour-of-day medians computed strictly on past/training data.
- **Engineered Features:**
  - Time features: `hour`, `day`, `month`, `day_of_week`, and cyclical encodings (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`).
  - Derived features (strictly causal `<= t`): 1h, 3h, 6h, 24h lags; 1h and 3h rates of change; causal rolling means and standard deviations (`3h`, `6h`, `12h`, `24h`).
- **Storage:** Upsert idempotently into Hopsworks Feature Store (raw observations + engineered features) every hour.

---

## R4: Historical Data Backfill
- Run the exact same causal feature engineering & US-EPA AQI pipeline over historical hourly dates.
- Construct supervised 24-hour-ahead targets by shifting observations by `-24` hours ($y_t = x_{t + 24\text{h}}$).
- Keep the **newest 24 hours** (where $t + 24\text{h}$ has not occurred yet and targets are `NaN`) strictly for live forecasting.

---

## R5: Training Pipeline & Model Registry
- Load features and +24h targets from Hopsworks Feature Store.
- Use a strictly **chronological train/validation split** (with a 24h embargo/horizon gap as needed to prevent target overlap leakage).
- Train & evaluate **at least three model families** per target:
  1. **Statistical:** SARIMAX (including separate $\sin\theta$ and $\cos\theta$ models for wind direction)
  2. **Classical ML:** Ridge and Random Forest
  3. **Deep Learning:** PyTorch LSTM
- Benchmark every model against the **24-hour naive baseline** ($\hat{y}_{t+24} = x_t$).
- Compute **RMSE**, **MAE**, and **R²** for every metric:
  - Standard continuous metrics for AQI, Temperature, Precipitation (`mm`), Humidity, UV Index, Wind Speed, and Rain Probability ($\hat{p} \in [0,1]$ vs. binary rain event $\mathbb{I}(\text{precip\_mm} \ge 0.1)$).
  - **Wrapped circular angular residuals** $\Delta\theta \in [-180^\circ, 180^\circ]$ for Wind Direction RMSE, MAE, and circular R².
- Store artifacts and metrics in **Hopsworks Model Registry**; promote/replace the production model **only** when the candidate strictly improves validation RMSE over the active registered model.
- Schedule **daily** and on-demand when triggered by the **Drift Agent**.

---

## R6: Agentic Reasoning Layer (4 Nodes in One LangGraph Graph)
Single stateful `StateGraph` sharing persistent cross-run context via the **Forecast Ledger** in Hopsworks:
1. **Forecast Agent (Hourly after ingestion):** Loads latest inference features and best registered models, produces 24-hour-ahead forecasts for all 6 metric groups, clips to valid physical bounds, writes to Forecast Ledger, and passes state downstream.
2. **Alert Agent (Hourly):** Evaluates fixed authoritative hazard rules across all 6 metrics and generates tailored advisories for **General Public**, **Sensitive Groups**, and **Outdoor Workers** using Groq LLM with deterministic template fallback:
   - **AQI (US-EPA / Punjab EPD):** Sensitive `>= 101`; Outdoor Workers `>= 151`; General Public `>= 151` (Unhealthy), `>= 201` (Very Unhealthy), `>= 301` (Hazardous).
   - **Temperature (PMD / OSHA):** Sensitive `>= 38°C` or `<= 4°C`; Outdoor Workers `>= 36°C` or `<= 2°C`; General Public `>= 40°C` / `>= 45°C` or `<= 2°C`.
   - **Precipitation (WMO / PMD):** Sensitive & Outdoor Workers `>= 2.5 mm/h` or `rain_prob >= 0.70`; General Public `>= 7.6 mm/h` or `rain_prob >= 0.80`.
   - **Humidity (NOAA / WHO):** Sensitive `>= 85%` or `<= 20%`; Outdoor Workers `>= 80%` (when `temp >= 32°C`) or `<= 15%`; General Public `>= 90%` or `<= 15%`.
   - **UV Index (WHO / WMO):** Sensitive `>= 3`; Outdoor Workers `>= 6`; General Public `>= 8` (Very High), `>= 11` (Extreme).
   - **Wind Speed (WMO Beaufort / PMD):** Sensitive `>= 8.0 m/s`; Outdoor Workers `>= 10.8 m/s`; General Public `>= 13.9 m/s`.
3. **Weather Report Agent (Daily & on new alert):** Produces one cohesive news-style weather & air-quality report consistent with numerical forecasts and active alerts, with numerical consistency checks and deterministic fallback if Groq fails or hallucinates contradictory figures.
4. **Drift Agent (Hourly):**
   - **Data Drift:** Population Stability Index (**PSI**) + two-sample **KS test** between rolling 72h live features and training distribution (`warn >= 0.20`; `retrain >= 0.25` with `KS p < 0.01`).
   - **Model Drift:** Rolling 24h realized forecast **RMSE ratio** ($\text{RMSE}_{\text{recent}} / \text{RMSE}_{\text{val}}$) across $\ge 6$ matched forecasts (`warn >= 1.25`; `retrain >= 1.50`).
   - Enforces a **24-hour retraining cooldown** to avoid duplicate retraining storms, alerts the team, and dispatches the training workflow when actionable drift occurs.

---

## R7: Logging & Monitoring (Stored in Hopsworks Feature Store)
All logs strip secrets/keys before persistence:
- **Forecast Ledger:** Timestamp, target timestamp, metric, forecast value, model family/version, run ID.
- **Agent Call Log:** Timestamp, agent node, sanitized prompt, sanitized response, latency (ms), status, fallback flag, and decision summary (every agent decision logged).
- **Failure Log:** Dedicated record of failed LLM/API/agent calls with sanitized error type and fallback action.
- **Drift Log:** Timestamp, metric/feature, drift type (`data` or `model`), score, threshold, and action taken (`ok`, `warn`, `retrain_triggered`, `cooldown_skipped`).

---

## R8: Automated CI/CD (GitHub Actions on `develop`)
- **Hourly Workflow:** Runs data ingestion, feature engineering, Hopsworks upsert, and the LangGraph pipeline (Forecast → Alert → conditional Weather Report → Drift).
- **Daily & Drift-Triggered Workflow:** Runs on daily schedule plus `repository_dispatch` / `workflow_dispatch` for model training, evaluation, conditional Model Registry replacement, SHAP refresh, and daily Weather Report.

---

## R9: Public Web Application Dashboard (Streamlit Community Cloud)
- Displays timestamps in `Asia/Karachi` (`PKT, UTC+5`), responsive across desktop and mobile, with safe empty, loading, stale-data, and error states:
  1. **24-Hour Forecasts & News Report:** All 6 metric groups + news-style weather report.
  2. **Agent Activity & Alerts Panel:** Audience-specific hazard alerts (General Public, Sensitive Groups, Outdoor Workers) and agent decision timeline.
  3. **EDA & Model Explainability:** Metric distributions/seasonality/correlations and **SHAP** feature importance & local explanations.
  4. **Drift & Reliability Monitor:** Data/model drift events & trends vs. thresholds, plus failed LLM/agent calls from the Failure Log.

---

## R10: Advanced Analytics
- Pre-modeling **EDA** covering all 6 metric groups (missingness, diurnal/seasonal patterns in Lahore, smog/weather correlations, outlier distributions).
- **SHAP** global and local explanations for trained models.
- Authoritative multi-audience hazard alerting across all 6 metrics.

---

## R11: Final Submission Deliverables
- Single public **GitHub Repository URL** (`https://github.com/airrafhussain-pixel/lahore-weather-aqi-forecast`) containing:
  - Working end-to-end automated forecasting & LangGraph system
  - Publicly accessible deployed **Streamlit Dashboard URL**
  - Comprehensive technical report (`docs/REPORT.md`) covering data sources, scale conversion, causal imputation, model benchmarks, issues & fixes, and agent performance (alert accuracy, drift detection, LLM call failures & fallbacks).
