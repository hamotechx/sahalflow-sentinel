"""
SahalFlow Sentinel - Day 4: FastAPI serving layer
==================================================

Serves the DuckDB warehouse and the Day 3 fraud model to the web frontend.

Endpoints
---------
    GET  /api/health                     liveness + data/model status
    GET  /api/kpis                       executive KPIs, 30-day trend, branch summary
    GET  /api/forecast/{branch_id}       30-day history + 14-day forecast + rebalancing
    GET  /api/alerts?risk_tier=&limit=   ranked fraud alerts with SHAP reasons
    POST /api/simulate-transaction       live calibrated scoring + SHAP reasons
    GET  /api/diagnostics                what drives both models and where they err
    GET  /docs                           interactive Swagger UI

Run from the project root:
    uvicorn src.api:app --reload --port 8000

Configuration (environment variables, optional):
    SAHALFLOW_DB           path to warehouse.duckdb  (default data/warehouse.duckdb)
    SAHALFLOW_FRAUD_MODEL  path to fraud bundle      (default models/fraud_detector.joblib)

Concurrency: every request opens its own READ-ONLY DuckDB connection, so many
browser requests (and other read-only processes) can query the file at once.
Re-running the ETL or training scripts needs a write lock: stop the API first.
"""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.environ.get("SAHALFLOW_DB", PROJECT_ROOT / "data" / "warehouse.duckdb"))
FRAUD_MODEL_PATH = Path(os.environ.get("SAHALFLOW_FRAUD_MODEL",
                                       PROJECT_ROOT / "models" / "fraud_detector.joblib"))
MODELS_DIR = FRAUD_MODEL_PATH.parent
DIAGNOSTIC_FILES = {"liquidity": MODELS_DIR / "liquidity_diagnostics.json",
                    "fraud": MODELS_DIR / "fraud_diagnostics.json"}

TREND_DAYS = 30
TIER_SUMMARY = {
    "HIGH": "High risk: hold the transaction and escalate to compliance review.",
    "MEDIUM": "Elevated risk: queue for analyst review before settlement.",
    "LOW": "Within normal behaviour; the listed drivers only nudge the score slightly.",
}
# Rebalancing target: bring the float to 1.5x the predicted 7-day cash demand,
# the middle of the OPTIMAL band (between 1/0.85 = 1.18x and 2.2x).
REBALANCE_TARGET_MULTIPLE = 1.5
REBALANCE_ROUNDING_USD = 500

# Simulator defaults for inputs the form does not collect (median sender in
# the training window); returned to the caller under "assumptions".
DEFAULT_USER_30D_TX_COUNT = 5
DEFAULT_SECONDS_SINCE_LAST_TX = 300_000          # ~3.5 days, training median


# --------------------------------------------------------------------------- #
# Model state (loaded once at startup)
# --------------------------------------------------------------------------- #
class ModelState:
    bundle: dict | None = None
    explainer: Any = None
    load_error: str | None = None


STATE = ModelState()


def load_fraud_model() -> None:
    try:
        STATE.bundle = joblib.load(FRAUD_MODEL_PATH)
        STATE.explainer = shap.TreeExplainer(STATE.bundle["base_model"])
        STATE.load_error = None
    except Exception as exc:                       # API still serves the data views
        STATE.bundle, STATE.explainer = None, None
        STATE.load_error = f"{type(exc).__name__}: {exc}"


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_fraud_model()
    yield


app = FastAPI(
    title="SahalFlow Sentinel API",
    version="1.0.0",
    description="Mobile money & remittance liquidity forecasting and fraud intelligence.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# DuckDB helpers
# --------------------------------------------------------------------------- #
def connect() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise HTTPException(503, f"Warehouse not found at {DB_PATH}. Run the ETL first.")
    try:
        return duckdb.connect(str(DB_PATH), read_only=True)
    except duckdb.IOException as exc:
        raise HTTPException(503, f"Warehouse is locked or unreadable: {exc}") from exc


def query(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None
          ) -> list[dict]:
    try:
        cur = con.execute(sql, params or [])
    except duckdb.CatalogException as exc:
        raise HTTPException(503, f"Required table missing - run the pipeline: {exc}") from exc
    cols = [d[0] for d in cur.description]
    return [{c: clean(v) for c, v in zip(cols, row)} for row in cur.fetchall()]


def clean(v: Any) -> Any:
    """Make DuckDB values JSON-friendly (Decimal -> float, NaN -> None)."""
    if v is None:
        return None
    if isinstance(v, (int, str, bool, date, datetime)):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return None if math.isnan(f) else round(f, 4)


def iter_one(rows: list[dict]) -> dict:
    return rows[0] if rows else {}


# --------------------------------------------------------------------------- #
# Response schemas
# --------------------------------------------------------------------------- #
class DailyVolumePoint(BaseModel):
    date: date
    tx_count: int
    total_volume_usd: float
    cash_in_usd: float
    cash_out_usd: float
    net_flow_usd: float


class BranchSummary(BaseModel):
    branch_id: str
    branch_name: str
    region: str
    tier: str
    target_float_usd: float
    current_float_usd: float
    predicted_demand_7d: float | None
    liquidity_status: str | None
    high_risk_alerts: int


class KPIResponse(BaseModel):
    as_of_date: date
    period_start: date
    period_end: date
    total_volume_usd: float = Field(description="All clean transactions in the warehouse")
    total_transactions: int
    net_liquidity_usd: float = Field(description="Sum of all branch closing floats on as_of_date")
    net_flow_30d_usd: float = Field(description="Network cash-in minus cash-out, last 30 days")
    flagged_fraud_usd: float = Field(description="Amount of HIGH + MEDIUM risk transactions")
    flagged_fraud_count: int
    active_branches: int
    daily_volume_trend: list[DailyVolumePoint]
    branch_summary: list[BranchSummary]


class HistoryPoint(BaseModel):
    date: date
    cash_in_usd: float
    cash_out_usd: float
    net_cash_outflow: float
    closing_float: float
    liquidity_status: str


class ForecastPoint(BaseModel):
    date: date
    horizon_day: int
    predicted_outflow: float = Field(description="Predicted net cash outflow (out - in)")
    lower_bound: float
    upper_bound: float
    predicted_cash_out: float
    projected_float: float
    predicted_demand_7d: float
    liquidity_status: str


class RebalanceRecommendation(BaseModel):
    branch_id: str
    branch_name: str
    liquidity_status: str
    projected_float: float
    predicted_demand_7d: float
    recommended_float: float
    action: str
    amount_usd: float
    low_cash_days_next_14d: int
    message: str


class ForecastResponse(BaseModel):
    branch_id: str
    branch_name: str
    region: str
    tier: str
    target_float_usd: float
    current_liquidity_status: str
    predicted_demand_7d: float
    predicted_demand_14d: float
    model_version: str
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]
    rebalance_recommendations: list[RebalanceRecommendation]


class RiskTierFilter(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    ALL = "ALL"


class Alert(BaseModel):
    rank: int
    tx_id: str
    branch_id: str
    branch_name: str
    timestamp: datetime
    tx_type: str
    amount_usd: float
    fraud_probability: float
    risk_tier: str
    review_status: str
    summary: str
    shap_reasons: list[str]


class AlertsResponse(BaseModel):
    risk_tier: str
    total_matching: int
    returned: int
    alerts: list[Alert]


class TxType(str, Enum):
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    TRANSFER = "TRANSFER"
    PAYMENT = "PAYMENT"
    REMITTANCE = "REMITTANCE"


class SimulateRequest(BaseModel):
    branch_id: str = Field("BR01", examples=["BR01"])
    tx_type: TxType = Field(examples=["CASH_OUT"])
    amount_usd: float = Field(gt=0, examples=[950.0])
    sender_balance_usd: float = Field(ge=0, examples=[1000.0])
    user_30d_avg_usd: float = Field(ge=0, examples=[120.0],
                                    description="0 = no history in the last 30 days")
    tx_count_1h: int = Field(0, ge=0, le=500, examples=[4],
                             description="Sender's OTHER transactions in the last hour")
    tx_count_24h: int = Field(0, ge=0, le=5000, examples=[5],
                              description="Sender's OTHER transactions in the last 24 hours")
    is_new_recipient: bool = Field(examples=[True])
    hour_of_day: int = Field(ge=0, le=23, examples=[3])
    # Optional extras (sensible defaults are used and reported when omitted)
    user_30d_tx_count: int | None = Field(None, ge=0, description="Sender's tx in prior 30 days")
    seconds_since_last_tx: int | None = Field(None, ge=0)
    cash_out_sum_1h_usd: float | None = Field(None, ge=0,
                                              description="Cash withdrawn in the last hour, "
                                                          "including this transaction")
    tx_date: date | None = Field(None, description="Defaults to today (UTC)")

    @model_validator(mode="after")
    def _counts(self):
        if self.tx_count_24h < self.tx_count_1h:
            self.tx_count_24h = self.tx_count_1h
        return self


class SimulateResponse(BaseModel):
    fraud_probability: float
    raw_model_score: float
    risk_tier: str
    summary: str
    shap_reasons: list[str]
    top_drivers: list[dict]
    features: dict[str, float | None]
    assumptions: list[str]
    model_version: str
    latency_ms: float


# --------------------------------------------------------------------------- #
# Plain-English reasons from the bundle's data-only templates
# --------------------------------------------------------------------------- #
DOW_NAMES = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
             5: "Friday", 6: "Saturday", 7: "Sunday"}


def _format_value(value: float, kind: str) -> str:
    if kind == "pct":
        return f"{value:.0%}"
    if kind == "ratio":
        return f"{value:.1f}x"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "int":
        return f"{int(value)}"
    if kind == "hour":
        return f"{int(value):02d}:00"
    if kind == "dow":
        return DOW_NAMES.get(int(value), str(value))
    if kind == "duration":
        if value < 60:
            n = round(value)
            return f"Only {n} second{'s' if n != 1 else ''}"
        if value < 3600:
            n = round(value / 60)
            return f"Only {n} minute{'s' if n != 1 else ''}"
        if value < 86400:
            return f"{value / 3600:.1f} hours"
        return f"{value / 86400:.0f} days"
    return str(value)


def reason_text(feature: str, value: float | None, bundle: dict) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return bundle.get("no_history_text", {}).get(feature, f"Missing value for {feature}")
    templates = bundle["reason_templates"]
    on_text, off_text, kind = templates.get(feature, ("{v} ({f})", "{v} ({f})", "raw"))
    if kind == "flag":
        return on_text if value == 1 else off_text
    threshold = bundle.get("reason_notable_thresholds", {}).get(feature)
    if threshold is None:
        use_on = True
    elif feature in ("tx_count_1h", "tx_count_24h"):
        use_on = value >= threshold
    else:
        use_on = value > threshold
    text = on_text if use_on else off_text
    return text.replace("{v}", _format_value(float(value), kind)).replace("{f}", feature)


def risk_tier(p: float, bundle: dict) -> str:
    t = bundle["tier_thresholds"]
    return "HIGH" if p >= t["HIGH"] else "MEDIUM" if p >= t["MEDIUM"] else "LOW"


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/api/health")
def health():
    tables = {}
    if DB_PATH.exists():
        with connect() as con:
            for t in ("silver_clean_transactions", "gold_branch_daily_liquidity",
                      "gold_branch_forecast_14d", "gold_fraud_predictions"):
                try:
                    tables[t] = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                except duckdb.CatalogException:
                    tables[t] = None
    return {
        "status": "ok" if STATE.bundle is not None and all(tables.values() or [None])
        else "degraded",
        "database": str(DB_PATH),
        "tables": tables,
        "fraud_model_loaded": STATE.bundle is not None,
        "fraud_model_version": STATE.bundle["model_version"] if STATE.bundle else None,
        "fraud_model_error": STATE.load_error,
    }


@app.get("/api/kpis", response_model=KPIResponse)
def get_kpis():
    with connect() as con:
        head = iter_one(query(con, """
            SELECT MIN(tx_date) AS period_start, MAX(tx_date) AS period_end,
                   SUM(amount_usd) AS total_volume_usd, COUNT(*) AS total_transactions
            FROM silver_clean_transactions"""))
        as_of = head["period_end"]
        liq = iter_one(query(con, """
            SELECT SUM(closing_float) FILTER (WHERE "date" = ?) AS net_liquidity_usd,
                   SUM(net_flow) FILTER (WHERE "date" > ? - INTERVAL 30 DAY) AS net_flow_30d_usd,
                   COUNT(DISTINCT branch_id) FILTER (
                       WHERE "date" > ? - INTERVAL 30 DAY AND tx_count > 0) AS active_branches
            FROM gold_branch_daily_liquidity""", [as_of, as_of, as_of]))
        fraud = iter_one(query(con, """
            SELECT COALESCE(SUM(amount_usd), 0) AS flagged_fraud_usd,
                   COUNT(*) AS flagged_fraud_count
            FROM gold_fraud_predictions WHERE risk_tier IN ('HIGH', 'MEDIUM')"""))
        trend = query(con, """
            SELECT "date", SUM(tx_count) AS tx_count,
                   SUM(total_volume_usd) AS total_volume_usd,
                   SUM(total_cash_in) AS cash_in_usd, SUM(total_cash_out) AS cash_out_usd,
                   SUM(net_flow) AS net_flow_usd
            FROM gold_branch_daily_liquidity
            WHERE "date" > ? - INTERVAL 30 DAY
            GROUP BY "date" ORDER BY "date" """, [as_of])
        branches = query(con, """
            WITH cur AS (
                SELECT branch_id, closing_float FROM gold_branch_daily_liquidity
                WHERE "date" = ?),
            fc AS (
                SELECT branch_id, predicted_demand_7d, liquidity_status
                FROM gold_branch_forecast_14d WHERE horizon_day = 1),
            al AS (
                SELECT branch_id, COUNT(*) AS high_risk_alerts
                FROM gold_fraud_predictions WHERE risk_tier = 'HIGH' GROUP BY 1)
            SELECT b.branch_id, b.branch_name, b.region, b.tier, b.target_float_usd,
                   cur.closing_float AS current_float_usd,
                   fc.predicted_demand_7d, fc.liquidity_status,
                   COALESCE(al.high_risk_alerts, 0) AS high_risk_alerts
            FROM dim_branches b
            LEFT JOIN cur USING (branch_id)
            LEFT JOIN fc  USING (branch_id)
            LEFT JOIN al  USING (branch_id)
            ORDER BY b.branch_id""", [as_of])
    return {
        "as_of_date": as_of,
        "period_start": head["period_start"],
        "period_end": head["period_end"],
        "total_volume_usd": head["total_volume_usd"],
        "total_transactions": head["total_transactions"],
        "net_liquidity_usd": liq["net_liquidity_usd"],
        "net_flow_30d_usd": liq["net_flow_30d_usd"],
        "flagged_fraud_usd": fraud["flagged_fraud_usd"],
        "flagged_fraud_count": fraud["flagged_fraud_count"],
        "active_branches": liq["active_branches"],
        "daily_volume_trend": trend,
        "branch_summary": branches,
    }


def build_rebalance(con: duckdb.DuckDBPyConnection) -> list[dict]:
    rows = query(con, """
        SELECT f.branch_id, f.branch_name, f.liquidity_status, f.projected_float,
               f.predicted_demand_7d,
               (SELECT COUNT(*) FROM gold_branch_forecast_14d x
                 WHERE x.branch_id = f.branch_id
                   AND x.liquidity_status = 'LOW_CASH_WARNING') AS low_cash_days_next_14d
        FROM gold_branch_forecast_14d f
        WHERE f.horizon_day = 1
          AND f.liquidity_status IN ('LOW_CASH_WARNING', 'EXCESS_FLOAT')
        ORDER BY CASE f.liquidity_status WHEN 'LOW_CASH_WARNING' THEN 0 ELSE 1 END,
                 f.branch_id""")
    recs = []
    for r in rows:
        target = r["predicted_demand_7d"] * REBALANCE_TARGET_MULTIPLE
        gap = target - r["projected_float"]
        amount = math.ceil(abs(gap) / REBALANCE_ROUNDING_USD) * REBALANCE_ROUNDING_USD
        action = "SEND_CASH" if gap > 0 else "WITHDRAW_EXCESS"
        verb = "Send" if gap > 0 else "Withdraw"
        prep = "to" if gap > 0 else "from"
        recs.append({
            **r,
            "recommended_float": round(target, 2),
            "action": action,
            "amount_usd": float(amount),
            "message": (f"{verb} ${amount:,.0f} {prep} {r['branch_name']}: projected float "
                        f"${r['projected_float']:,.0f} vs 7-day cash demand "
                        f"${r['predicted_demand_7d']:,.0f}."),
        })
    return recs


@app.get("/api/forecast/{branch_id}", response_model=ForecastResponse)
def get_forecast(branch_id: str):
    branch_id = branch_id.strip().upper()
    with connect() as con:
        branch = iter_one(query(con, "SELECT * FROM dim_branches WHERE branch_id = ?",
                                [branch_id]))
        if not branch:
            valid = [r["branch_id"] for r in query(con, "SELECT branch_id FROM dim_branches "
                                                        "ORDER BY 1")]
            raise HTTPException(404, f"Unknown branch_id '{branch_id}'. Valid: {valid}")
        history = query(con, """
            SELECT "date", total_cash_in AS cash_in_usd, total_cash_out AS cash_out_usd,
                   net_cash_outflow, closing_float, liquidity_status
            FROM gold_branch_daily_liquidity
            WHERE branch_id = ?
              AND "date" > (SELECT MAX("date") FROM gold_branch_daily_liquidity)
                           - INTERVAL 30 DAY
            ORDER BY "date" """, [branch_id])
        forecast = query(con, """
            SELECT forecast_date AS "date", horizon_day,
                   predicted_net_cash_outflow AS predicted_outflow, lower_bound, upper_bound,
                   predicted_cash_out, projected_float, predicted_demand_7d,
                   predicted_demand_14d, liquidity_status, model_version
            FROM gold_branch_forecast_14d WHERE branch_id = ?
            ORDER BY forecast_date""", [branch_id])
        if not forecast:
            raise HTTPException(503, "No forecast found - run src/train_liquidity.py.")
        recs = build_rebalance(con)
    first = forecast[0]
    return {
        **branch,
        "current_liquidity_status": first["liquidity_status"],
        "predicted_demand_7d": first["predicted_demand_7d"],
        "predicted_demand_14d": first["predicted_demand_14d"],
        "model_version": first["model_version"],
        "history": history,
        "forecast": forecast,
        "rebalance_recommendations": recs,
    }


@app.get("/api/alerts", response_model=AlertsResponse)
def get_alerts(
    risk_tier: RiskTierFilter = Query(RiskTierFilter.ALL, description="HIGH, MEDIUM, LOW or ALL"),
    limit: int = Query(50, ge=1, le=1000),
    branch_id: str | None = Query(None, description="Optional branch filter, e.g. BR01"),
):
    where, params = [], []
    if risk_tier != RiskTierFilter.ALL:
        where.append("risk_tier = ?")
        params.append(risk_tier.value)
    if branch_id:
        where.append("branch_id = ?")
        params.append(branch_id.strip().upper())
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    with connect() as con:
        total = query(con, f"SELECT COUNT(*) AS n FROM gold_fraud_predictions {clause}",
                      params)[0]["n"]
        # label_is_fraud is deliberately never selected.
        rows = query(con, f"""
            SELECT tx_id, branch_id, branch_name, "timestamp", tx_type, amount_usd,
                   fraud_probability, risk_tier, review_status,
                   top_shap_reason_1, top_shap_reason_2, top_shap_reason_3
            FROM gold_fraud_predictions {clause}
            ORDER BY fraud_probability DESC, amount_usd DESC, tx_id
            LIMIT ?""", params + [limit])
    alerts = []
    for i, r in enumerate(rows, start=1):
        reasons = [r.pop(k) for k in ("top_shap_reason_1", "top_shap_reason_2",
                                      "top_shap_reason_3")]
        alerts.append({"rank": i, **r, "summary": TIER_SUMMARY[r["risk_tier"]],
                       "shap_reasons": [x for x in reasons if x]})
    return {"risk_tier": risk_tier.value, "total_matching": total,
            "returned": len(alerts), "alerts": alerts}


def build_features(req: SimulateRequest, bundle: dict) -> tuple[dict, list[str]]:
    """Recreate the 22 gold_fraud_features columns for a single transaction."""
    assumptions: list[str] = []
    tx_type = req.tx_type.value
    is_debit = 0 if tx_type == "CASH_IN" else 1
    the_date = req.tx_date or datetime.now(timezone.utc).date()
    if req.tx_date is None:
        assumptions.append(f"tx_date not given: using today ({the_date.isoformat()}).")

    tx_1h = req.tx_count_1h + 1                 # gold counts include the current tx
    tx_24h = req.tx_count_24h + 1

    if req.user_30d_tx_count is not None:
        prior_30d = req.user_30d_tx_count
    elif req.user_30d_avg_usd > 0:
        prior_30d = max(DEFAULT_USER_30D_TX_COUNT, req.tx_count_24h)
        assumptions.append(f"user_30d_tx_count not given: assuming {prior_30d} "
                           "(median sender).")
    else:
        prior_30d = 0
    avg_30d = req.user_30d_avg_usd if (req.user_30d_avg_usd > 0 and prior_30d > 0) else None
    ratio = req.amount_usd / avg_30d if avg_30d else None

    if req.seconds_since_last_tx is not None:
        since_last = float(req.seconds_since_last_tx)
    elif req.tx_count_1h > 0:
        since_last = 3600.0 / (req.tx_count_1h + 1)
        assumptions.append(f"seconds_since_last_tx not given: {req.tx_count_1h} tx in the last "
                           f"hour implies ~{since_last / 60:.0f} min spacing.")
    elif req.tx_count_24h > 0:
        since_last = 86400.0 / (req.tx_count_24h + 1)
        assumptions.append(f"seconds_since_last_tx not given: {req.tx_count_24h} tx in the last "
                           f"24h implies ~{since_last / 3600:.1f} h spacing.")
    elif prior_30d > 0:
        since_last = float(DEFAULT_SECONDS_SINCE_LAST_TX)
        assumptions.append("seconds_since_last_tx not given: using the median gap (~3.5 days).")
    else:
        since_last = None

    if req.cash_out_sum_1h_usd is not None:
        cash_out_1h = req.cash_out_sum_1h_usd
    else:
        cash_out_1h = req.amount_usd if tx_type == "CASH_OUT" else 0.0
        if tx_type == "CASH_OUT" and req.tx_count_1h > 0:
            assumptions.append("cash_out_sum_1h_usd not given: counting only this cash-out.")

    drain = (min(req.amount_usd / req.sender_balance_usd, 1.0)
             if is_debit and req.sender_balance_usd > 0 else 0.0)
    if is_debit and req.amount_usd > req.sender_balance_usd:
        assumptions.append("amount exceeds sender balance: drain capped at 100%.")

    feats = {
        "amount_usd": req.amount_usd,
        "old_balance": req.sender_balance_usd,
        "is_debit": is_debit,
        "is_remittance": 1 if tx_type == "REMITTANCE" else 0,
        "tx_count_1h": tx_1h,
        "tx_count_24h": tx_24h,
        "cash_out_sum_1h": cash_out_1h,
        "user_30d_prior_tx_count": prior_30d,
        "user_30d_avg_amount": avg_30d,
        "amount_to_user_30d_avg_ratio": ratio,
        "sender_balance_drain_pct": drain,
        "is_new_recipient": int(req.is_new_recipient),
        "time_since_last_tx_sec": since_last,
        "hour_of_day": req.hour_of_day,
        "is_night": 1 if (req.hour_of_day < 5 or req.hour_of_day == 23) else 0,
        "day_of_week_num": the_date.isoweekday(),
        "is_payday_window": 1 if (the_date.day >= 25 or the_date.day <= 3) else 0,
    }
    for t in bundle["tx_types"]:
        feats[f"tx_type_{t}"] = 1 if tx_type == t else 0
    missing = [f for f in bundle["features"] if f not in feats]
    if missing:
        raise HTTPException(500, f"Model expects unknown features: {missing}")
    return {f: feats[f] for f in bundle["features"]}, assumptions


@app.post("/api/simulate-transaction", response_model=SimulateResponse)
def simulate_transaction(req: SimulateRequest):
    t0 = time.perf_counter()
    bundle = STATE.bundle
    if bundle is None:
        raise HTTPException(503, f"Fraud model not loaded ({STATE.load_error}). "
                                 "Run src/train_fraud.py, then restart the API.")
    with connect() as con:
        ok = query(con, "SELECT 1 AS ok FROM dim_branches WHERE branch_id = ?",
                   [req.branch_id.strip().upper()])
    if not ok:
        raise HTTPException(404, f"Unknown branch_id '{req.branch_id}'.")

    feats, assumptions = build_features(req, bundle)
    X = pd.DataFrame([{k: (np.nan if v is None else float(v)) for k, v in feats.items()}],
                     columns=bundle["features"])
    p_cal = float(bundle["calibrated_model"].predict_proba(X)[:, 1][0])
    p_raw = float(bundle["base_model"].predict_proba(X)[:, 1][0])
    contrib = np.asarray(STATE.explainer.shap_values(X))[0]

    order = np.argsort(-contrib)
    reasons, drivers = [], []
    for i in order:
        if contrib[i] <= 0 or len(reasons) == 3:
            break
        feature = bundle["features"][i]
        text = reason_text(feature, feats[feature], bundle)
        if text not in reasons:
            reasons.append(text)
            drivers.append({"feature": feature, "value": feats[feature],
                            "shap_value": round(float(contrib[i]), 4)})
    tier = risk_tier(p_cal, bundle)
    summary = TIER_SUMMARY[tier]
    return {
        "fraud_probability": round(p_cal, 4),
        "raw_model_score": round(p_raw, 4),
        "risk_tier": tier,
        "summary": summary,
        "shap_reasons": reasons,
        "top_drivers": drivers,
        "features": {k: (None if v is None else round(float(v), 4)) for k, v in feats.items()},
        "assumptions": assumptions,
        "model_version": bundle["model_version"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# --------------------------------------------------------------------------- #
# Model diagnostics (exported by train_liquidity.py and train_fraud.py)
# --------------------------------------------------------------------------- #
_DIAG_CACHE: dict[str, tuple[float, dict]] = {}


def read_diagnostics(kind: str) -> dict:
    path = DIAGNOSTIC_FILES[kind]
    if not path.exists():
        script = "train_liquidity.py" if kind == "liquidity" else "train_fraud.py"
        raise HTTPException(503, f"{path.name} not found - run src/{script}.")
    mtime = path.stat().st_mtime
    cached = _DIAG_CACHE.get(kind)
    if cached and cached[0] == mtime:            # re-read only after retraining
        return cached[1]
    data = json.loads(path.read_text(encoding="utf-8"))
    _DIAG_CACHE[kind] = (mtime, data)
    return data


class LiquidityTarget(str, Enum):
    net_cash_outflow = "net_cash_outflow"
    total_cash_out = "total_cash_out"


@app.get("/api/diagnostics")
def get_diagnostics(
    liquidity_target: LiquidityTarget = Query(
        LiquidityTarget.net_cash_outflow,
        description="Liquidity model to describe: net_cash_outflow (headline) or total_cash_out"),
    error_type: str = Query("ALL", pattern="^(ALL|FALSE_POSITIVE|FALSE_NEGATIVE)$",
                            description="Filter fraud error_cases"),
):
    """Feature importance, validation metrics and error analysis for both models."""
    liq = read_diagnostics("liquidity")
    fr = read_diagnostics("fraud")
    t = liq["targets"][liquidity_target.value]
    headline = t["validation_metrics"]["recursive_30d"]
    cases = [c for c in fr["error_cases"] if error_type == "ALL" or c["error_type"] == error_type]
    return {
        "liquidity_diagnostics": {
            "model_version": liq["model_version"],
            "target": liquidity_target.value,
            "validation_window": liq["validation_window"],
            "feature_importance": t["feature_importance"],
            "importance_type": t["importance_type"],
            "validation_metrics": {
                "mode": "30-day recursive forecast vs frozen 7-day mean",
                **headline,
                "next_day": t["validation_metrics"]["next_day"],
                "interval_coverage_80": t["interval_coverage_80"],
            },
            "branch_error_breakdown": t["branch_error_breakdown"],
            "units": liq["units"],
        },
        "fraud_diagnostics": {
            "model_version": fr["model_version"],
            "validation_window": fr["validation_window"],
            "n_validation": fr["n_validation"],
            "n_fraud": fr["n_fraud"],
            "feature_importance": fr["feature_importance"],
            "importance_type": fr["importance_type"],
            "calibration_curve": fr["calibration_curve"],
            "calibration_curve_uncalibrated": fr["calibration_curve_uncalibrated"],
            "validation_metrics": fr["validation_metrics"],
            "confusion": fr["confusion"],
            "error_summary": fr["error_summary"],
            "error_cases": cases,
            "error_case_rules": fr["error_case_rules"],
        },
    }
