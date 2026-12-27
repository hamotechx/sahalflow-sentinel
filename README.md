# SahalFlow Sentinel: Mobile Money & Remittance Liquidity + Fraud Intelligence Platform

**An end-to-end data engineering, time-series forecasting, and explainable fraud detection platform built for regional mobile money and remittance operations.**

**Live Demo:** [hamotechx.github.io/sahalflow-sentinel](https://hamotechx.github.io/sahalflow-sentinel/)

---

## Overview

Mobile money and remittance networks face two recurring operational problems:
1. **Branch Cash Imbalances:** Branches run short on physical cash during payday windows and peak cycles, halting customer withdrawals, or sit on excess idle float that raises holding and security costs.
2. **High-Velocity Fraud vs. Merchant Overlap:** Account takeovers, rapid split cash-outs, and remittance spikes must be caught quickly without burying analysts under false positives from legitimate high-volume merchant agents.

**SahalFlow Sentinel** connects a 3-layer Medallion warehouse (`DuckDB` / `SQL`) with 14-day branch cash forecasting (`LightGBM`), calibrated fraud detection (`XGBoost` + isotonic calibration + `SHAP`), a FastAPI REST layer, and a 4-view operations dashboard.

*Synthetic dataset notice: Transaction records are deterministically generated (`seed 42`) to emulate realistic mobile money behavior, merchant-agent overlap, and unannounced liquidity shocks without exposing private customer data.*

---

## Repository Structure

```text
sahalflow-sentinel/
├── data/                        # Generated locally (git-ignored): raw CSVs + warehouse.duckdb
├── docs/
│   └── model_card.md            # Evaluation splits, metrics, SHAP drivers, and limitations
├── frontend/
│   └── index.html               # 4-view operations dashboard (with bundled live snapshot)
├── models/                      # Binaries git-ignored; diagnostics JSON tracked
│   ├── fraud_diagnostics.json
│   └── liquidity_diagnostics.json
├── sql/
│   ├── 01_bronze_schema.sql     # Raw ingestion tables
│   ├── 02_silver_cleaning.sql   # Deduplication, validation, and quarantine rules
│   └── 03_gold_marts.sql        # Branch daily liquidity mart + leakage-free fraud features
├── src/
│   ├── data_generator.py        # Synthetic generator (6,000 customers, 8 branches, merchant overlap)
│   ├── etl_pipeline.py          # Bronze -> Silver -> Gold runner + 23 automated DQ checks
│   ├── train_liquidity.py       # LightGBM multi-step forecaster (14-day horizon, 80% intervals)
│   ├── train_fraud.py           # Calibrated XGBoost fraud detector + SHAP explanations
│   ├── api.py                   # FastAPI REST endpoints
│   └── build_demo_snapshot.py   # Bakes live API outputs into frontend/index.html + root index.html
├── index.html                   # Root copy for GitHub Pages static preview
├── requirements.txt
└── README.md
```

---

## Data Pipeline & Quality Gate (23 Automated Checks)

The ETL pipeline (`src/etl_pipeline.py`) builds `data/warehouse.duckdb` across three Medallion layers and validates **23 automated SQL/Python assertions** every run:

* **Bronze (`150,870` raw rows across 8 branches, Jan 1 - Jun 29, 2026):** Loads generated raw transaction logs (`seed 42`, `6,000` customers, including `481` `MERCHANT_AGENT` accounts generating `14,144` high-velocity burst/settlement/trade transactions, plus `23` unannounced branch liquidity shock days).
* **Silver (`150,000` clean rows + `870` quarantined rows):** Enforces unique `tx_id`, non-null required fields, positive amounts, valid transaction types, balance reconciliation (`new = old +/- amount`), branch foreign-key integrity, and remittance consistency. Quarantine breakdown: `750` `DUPLICATE_TX_ID`, `70` `NULL_REQUIRED_FIELD`, `30` `NON_POSITIVE_AMOUNT`, `20` `BALANCE_MISMATCH`.
* **Gold (`1,440` branch-day liquidity rows + `150,000` fraud feature rows):** Produces complete `(date, branch_id)` grids reconciling cash-in/cash-out totals back to Silver (`OPTIMAL`: 617, `LOW_CASH_WARNING`: 576, `EXCESS_FLOAT`: 247 branch-days), plus leakage-free fraud features verified free of simulation metadata (`fraud_pattern` and `sender_segment` explicitly asserted absent).

---

## Validation Results (Strict Chronological Splits)

### 1. Branch Cash Liquidity Forecaster (`LightGBM`, 16 features)
* **Train:** `2026-01-01` - `2026-05-30` (150 days) | **Validation:** `2026-05-31` - `2026-06-29` (30 days, 8 branches)

| Target | Mode | Model / Baseline | MAE (USD) | RMSE (USD) | MAE vs. Baseline |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `net_cash_outflow` | Next-day | 7-day rolling mean | $920 | $1,168 | - |
| `net_cash_outflow` | Next-day | Seasonal naive | $1,253 | $1,628 | +36.2% |
| `net_cash_outflow` | Next-day | **LightGBM** | **$896** | **$1,192** | **-2.6%** |
| `net_cash_outflow` | 30-day recursive | 7-day mean (frozen) | $1,225 | $1,560 | - |
| `net_cash_outflow` | 30-day recursive | **LightGBM** | **$874** | **$1,145** | **-28.7%** |
| `total_cash_out` | Next-day | 7-day rolling mean | $764 | $1,041 | - |
| `total_cash_out` | Next-day | Seasonal naive | $1,148 | $1,582 | +50.3% |
| `total_cash_out` | Next-day | **LightGBM** | **$513** | **$677** | **-32.7%** |
| `total_cash_out` | 30-day recursive | 7-day mean (frozen) | $2,164 | $2,480 | - |
| `total_cash_out` | 30-day recursive | **LightGBM** | **$542** | **$695** | **-75.0%** |

* **80% Prediction Interval Coverage (next-day validation):** `82.5%` (`net_cash_outflow`), `91.7%` (`total_cash_out`).
* **14-Day Forecast (`2026-06-30` - `2026-07-13`, 112 branch-days):** `OPTIMAL` 82, `EXCESS_FLOAT` 27, `LOW_CASH_WARNING` 3 (`BR01 Hargeisa Central`: 1 day, `BR07 Erigavo`: 2 days).

### 2. Calibrated Fraud Detector (`fraud-xgb-isotonic-v1`, 22 features)
* **Fit:** `2026-01-01` - `2026-04-30` (`99,049` rows, `1,040` fraud) | **Calibration:** `2026-05-01` - `2026-05-30` (`26,556` rows, `302` fraud) | **Validation:** `2026-05-31` - `2026-06-29` (`24,395` rows, `252` fraud / `1.03%`)

| Model Variant | PR-AUC | ROC-AUC | Brier Score | Mean Predicted Prob. |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost uncalibrated (`scale_pos_weight=94.2`) | 0.8667 | 0.9942 | 0.00484 | 1.72% |
| **XGBoost + isotonic calibration** | **0.8505** | **0.9930** | **0.00305** | **1.01%** *(vs. 1.03% actual)* |

* **Calibration Impact:** Isotonic calibration reduced Brier error by **36.9%** (`0.004835` -> `0.00305`), trading a small PR-AUC dip from step-function ties for calibrated risk scores.
* **Risk Tiers (`HIGH >= 0.70`, `MEDIUM >= 0.30`):** Flags `215` transactions (`0.88%` review rate; `163` HIGH, `52` MEDIUM) at **`87.0%` precision** and **`74.2%` recall**, catching **`77%` of fraudulent dollar volume** (`$43,258`: `$35,506` HIGH + `$7,753` MEDIUM).
* **Recall by Pattern (`HIGH+MEDIUM`):** `ACCOUNT_TAKEOVER` `82.5%` (`52/63`), `REMITTANCE_SPIKE` `76.9%` (`30/39`), `RAPID_CASHOUT_SPLIT` `70.0%` (`105/150`).
* **Error Audit (`p >= 0.30`):** `28` false positives (`14` `RETAIL`, `14` `MERCHANT_AGENT`) and `65` false negatives (`45` `RAPID_CASHOUT_SPLIT`, `11` `ACCOUNT_TAKEOVER`, `9` `REMITTANCE_SPIKE`).
* **Top Global Drivers (Mean `|SHAP|`):** `sender_balance_drain_pct` (`2.35`), `cash_out_sum_1h` (`1.86`), `amount_usd` (`1.12`), `old_balance` (`1.12`), `amount_to_user_30d_avg_ratio` (`0.90`).

---

## API Endpoints & Dashboard

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| GET | `/api/health` | Liveness plus DuckDB table counts and fraud model status |
| GET | `/api/kpis` | Executive KPIs, 30-day cash-in/cash-out trend, and branch summary |
| GET | `/api/forecast/{branch_id}` | 30-day history, 14-day forecast with 80% intervals, and rebalance plan |
| GET | `/api/alerts?risk_tier=&limit=&branch_id=` | Ranked fraud alerts with plain-English SHAP drivers |
| POST | `/api/simulate-transaction` | Real-time calibrated scoring plus SHAP drivers |
| GET | `/api/diagnostics` | Feature importance, validation metrics, calibration curve, and FP/FN audit cases |
| GET | `/docs` | Interactive Swagger UI |

The bundled dashboard (`frontend/index.html`, mirrored at root `index.html` for GitHub Pages) includes four views: **Executive operations**, **Liquidity planner**, **Fraud queue**, and **Risk simulator**. It queries the local FastAPI backend when running and falls back to the baked `150,000`-transaction snapshot (`163` HIGH, `52` MEDIUM) when served statically.

---

## Quickstart (Windows PowerShell)

```powershell
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Generate data, build Medallion warehouse, and run all 23 DQ checks
python src/data_generator.py
python src/etl_pipeline.py

# 3. Train forecasting and fraud models (writes models/*.joblib and *_diagnostics.json)
python src/train_liquidity.py
python src/train_fraud.py

# 4. Launch FastAPI backend (Terminal 1)
python -m uvicorn src.api:app --reload --port 8000

# 5. Optional: bake latest API snapshot into frontend/index.html + root index.html (Terminal 2)
python src/build_demo_snapshot.py

# 6. Serve local dashboard (Terminal 2) and open [http://127.0.0.1:3000](http://127.0.0.1:3000)
python -m http.server 3000 --bind 127.0.0.1 --directory frontend
```

Inspect diagnostics directly at `http://127.0.0.1:8000/api/diagnostics` and interactive docs at `http://127.0.0.1:8000/docs`.

---

## Tech Stack

* **Data Engineering:** Python, DuckDB, SQL, pandas, NumPy
* **Machine Learning & Explainability:** LightGBM, XGBoost, scikit-learn (isotonic calibration), SHAP
* **API & Frontend:** FastAPI, Uvicorn, Pydantic, HTML/JS, Chart.js

---

## Author

**Abdihamid Abdirisak Mohamoud**  
MSc Data Science Candidate, University of Malaya | BSc Computer Science, University of Hargeisa  
Former Database Administrator, Somaliland National Electoral Commission (SLNEC)  
* **LinkedIn:** [linkedin.com/in/abdihamid-abdirisak](https://www.linkedin.com/in/abdihamid-abdirisak)  
* **GitHub:** [github.com/hamotechx](https://github.com/hamotechx)