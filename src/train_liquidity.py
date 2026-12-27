"""
SahalFlow Sentinel - Day 2: Branch Cash Liquidity Forecaster
=============================================================

Trains a LightGBM regressor that forecasts each branch's daily cash position
and writes a 14-day forward forecast back to DuckDB for the API (Day 4).

Two targets are modelled with the same leak-free pipeline:

    net_cash_outflow   cash_out - cash_in per branch-day (headline forecast,
                       drives the projected branch float)
    total_cash_out     gross physical cash withdrawn (the "cash demand" the
                       business rules compare against the float)

Steps
-----
1. Leak-free features from ``gold_branch_daily_liquidity`` + ``dim_branches``.
   Every lag / rolling feature is built from values strictly BEFORE the target
   day (shift(1) before rolling), so a row never sees its own outcome.
   Targets are modelled per USD of branch target float (target / target_float)
   so the 8 branches of very different size share one set of patterns;
   predictions are converted back to USD before any metric is computed.
2. Chronological split: first 150 days train, final 30 days validation
   (no shuffling). Benchmarks on the validation window:
     * Day 1 baseline   - trailing 7-day mean (rolling_7d_mean)
     * Seasonal naive   - same weekday last week (lag_7d)
     * LightGBM         - next-day (one-step) and 30-day recursive multi-step
3. Refit on all 180 days, forecast 14 days recursively for all 8 branches with
   an 80% prediction interval (LightGBM quantile models at q=0.10 / q=0.90,
   widened by conformalized quantile regression (CQR): the margin is learned
   on the last 30 train days by a model fit on the first 120, then checked
   out-of-sample on the validation window),
   derive predicted_demand_7d / 14d and liquidity_status, and write
   ``gold_branch_forecast_14d`` (8 x 14 = 112 rows).
4. Persist the model bundle to ``models/liquidity_forecaster.joblib`` and the
   model diagnostics (feature importance, validation metrics, per-branch
   error and bias) to ``models/liquidity_diagnostics.json`` for /api/diagnostics.

Liquidity rules (same as Day 1, now model-driven):
    projected_float   = target float after the Saturday top-up
                        - cumulative predicted net outflow since that Saturday
    LOW_CASH_WARNING  : predicted_demand_7d > 0.85 x projected_float
    EXCESS_FLOAT      : projected_float     > 2.2  x predicted_demand_7d
    OPTIMAL           : otherwise

Usage (from the project root, after src/etl_pipeline.py):
    python src/train_liquidity.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "data" / "warehouse.duckdb"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "liquidity_forecaster.joblib"
DEFAULT_DIAGNOSTICS = PROJECT_ROOT / "models" / "liquidity_diagnostics.json"

SEED = 42
TRAIN_DAYS = 150
VALID_DAYS = 30
HORIZON = 14
INTERVAL_QUANTILES = (0.10, 0.90)          # 80% prediction interval
CALIBRATION_DAYS = 30                      # tail of the train window for CQR
LOW_CASH_RATIO = 0.85
EXCESS_FLOAT_RATIO = 2.2
MODEL_VERSION = "liquidity-lgbm-v1"

TARGETS = ["net_cash_outflow", "total_cash_out"]

# Known-in-advance calendar events (Eid al-Fitr, Eid al-Adha 2026).
EID_DATES = [date(2026, 3, 20), date(2026, 5, 27)]

CALENDAR_FEATURES = [
    "day_of_week", "is_friday", "is_saturday_topup", "days_since_saturday_topup",
    "is_payday_window", "day_of_month", "is_pre_eid",
]
STATIC_FEATURES = ["branch_code", "tier_code", "target_float_usd"]
LAG_FEATURES = ["lag_1d", "lag_7d", "lag_14d", "rolling_7d_mean", "rolling_14d_mean",
                "rolling_7d_std"]
FEATURES = CALENDAR_FEATURES + STATIC_FEATURES + LAG_FEATURES

LGB_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=15,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=SEED,
    n_jobs=-1,
    deterministic=True,
    force_row_wise=True,
    verbose=-1,
)


# --------------------------------------------------------------------------- #
# Data loading & feature engineering
# --------------------------------------------------------------------------- #
def load_history(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute("""
        SELECT g."date", g.branch_id, b.branch_name, b.tier,
               CAST(b.target_float_usd   AS DOUBLE) AS target_float_usd,
               CAST(g.net_cash_outflow   AS DOUBLE) AS net_cash_outflow,
               CAST(g.total_cash_out     AS DOUBLE) AS total_cash_out,
               CAST(g.closing_float      AS DOUBLE) AS closing_float
        FROM gold_branch_daily_liquidity AS g
        JOIN dim_branches AS b USING (branch_id)
        ORDER BY g.branch_id, g."date"
    """).df()
    df["date"] = pd.to_datetime(df["date"])
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"]
    df["day_of_week"] = d.dt.dayofweek                       # 0=Mon .. 6=Sun
    df["is_friday"] = (df["day_of_week"] == 4).astype(int)
    df["is_saturday_topup"] = (df["day_of_week"] == 5).astype(int)
    df["days_since_saturday_topup"] = (df["day_of_week"] - 5) % 7   # Sat=0 .. Fri=6
    df["day_of_month"] = d.dt.day
    df["is_payday_window"] = ((d.dt.day >= 25) | (d.dt.day <= 3)).astype(int)
    eids = pd.to_datetime(EID_DATES)
    df["is_pre_eid"] = 0
    for eid in eids:
        df.loc[(eid - d).dt.days.between(0, 4), "is_pre_eid"] = 1
    return df


def add_lag_features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Lag/rolling features from values strictly before each row's date."""
    df = df.sort_values(["branch_id", "date"]).copy()
    g = df.groupby("branch_id", sort=False)[target]
    prev = g.shift(1)                                        # yesterday and earlier only
    df["lag_1d"] = prev
    df["lag_7d"] = g.shift(7)
    df["lag_14d"] = g.shift(14)
    grp = prev.groupby(df["branch_id"], sort=False)
    df["rolling_7d_mean"] = grp.transform(lambda s: s.rolling(7, min_periods=7).mean())
    df["rolling_14d_mean"] = grp.transform(lambda s: s.rolling(14, min_periods=14).mean())
    df["rolling_7d_std"] = grp.transform(lambda s: s.rolling(7, min_periods=7).std())
    return df


def build_frame(history: pd.DataFrame, branch_codes: dict, tier_codes: dict,
                target: str) -> pd.DataFrame:
    df = add_calendar_features(history.copy())
    df["branch_code"] = df["branch_id"].map(branch_codes).astype(int)
    df["tier_code"] = df["tier"].map(tier_codes).astype(int)
    return add_lag_features(df, target)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def fit_models(X: pd.DataFrame, y: pd.Series) -> dict:
    point = lgb.LGBMRegressor(objective="regression_l1", **LGB_PARAMS).fit(X, y)
    lo = lgb.LGBMRegressor(objective="quantile", alpha=INTERVAL_QUANTILES[0],
                           **LGB_PARAMS).fit(X, y)
    hi = lgb.LGBMRegressor(objective="quantile", alpha=INTERVAL_QUANTILES[1],
                           **LGB_PARAMS).fit(X, y)
    return {"point": point, "lower": lo, "upper": hi}


def cqr_margin(models: dict, X: pd.DataFrame, y: pd.Series) -> float:
    """Split-conformal margin for a quantile interval (Romano et al., 2019)."""
    lo = models["lower"].predict(X)
    hi = models["upper"].predict(X)
    scores = np.maximum(lo - y.to_numpy(), y.to_numpy() - hi)
    level = INTERVAL_QUANTILES[1] - INTERVAL_QUANTILES[0]
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(scores, q, method="higher"))


def predict_bounds(models: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = models.get("cqr_margin", 0.0)
    p = models["point"].predict(X)
    lo = models["lower"].predict(X) - m
    hi = models["upper"].predict(X) + m
    # Guard against quantile crossing.
    return p, np.minimum(lo, p), np.maximum(hi, p)


def recursive_forecast(history: pd.DataFrame, models: dict, target: str,
                       start: pd.Timestamp, n_days: int, branch_codes: dict,
                       tier_codes: dict) -> pd.DataFrame:
    """Forecast ``n_days`` from ``start`` feeding each prediction back as a lag.

    ``history`` must contain actuals for every date before ``start``; anything
    on/after ``start`` is ignored, so this is safe to use for back-testing.
    """
    hist = history[history["date"] < start].copy()
    branches = hist.drop_duplicates("branch_id")[
        ["branch_id", "branch_name", "tier", "target_float_usd"]]
    out = []
    for step in range(n_days):
        day = start + pd.Timedelta(days=step)
        new = branches.assign(date=day, **{t: np.nan for t in TARGETS},
                              closing_float=np.nan)
        hist = pd.concat([hist, new], ignore_index=True)
        frame = build_frame(hist, branch_codes, tier_codes, target)
        rows = frame[frame["date"] == day]
        p, lo, hi = predict_bounds(models, rows[FEATURES])
        # write the point prediction back into history (aligned by branch)
        pred = pd.Series(p, index=rows["branch_id"].values)
        mask = hist["date"] == day
        hist.loc[mask, target] = hist.loc[mask, "branch_id"].map(pred).values
        out.append(pd.DataFrame({"date": day, "branch_id": rows["branch_id"].values,
                                 "pred": p, "lower": lo, "upper": hi,
                                 "horizon_day": step + 1}))
    return pd.concat(out, ignore_index=True)


def metrics(y_true, y_pred) -> tuple[float, float]:
    return (float(mean_absolute_error(y_true, y_pred)),
            float(np.sqrt(mean_squared_error(y_true, y_pred))))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Train the SahalFlow liquidity forecaster.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if not args.db.exists():
        print(f"ERROR: {args.db} not found. Run src/etl_pipeline.py first.", file=sys.stderr)
        return 1

    with duckdb.connect(str(args.db), read_only=True) as con:
        history = load_history(con)

    dates = np.sort(history["date"].unique())
    n_days = len(dates)
    if n_days < TRAIN_DAYS + VALID_DAYS:
        print(f"ERROR: need {TRAIN_DAYS + VALID_DAYS} days of history, found {n_days}.",
              file=sys.stderr)
        return 1
    valid_start = pd.Timestamp(dates[n_days - VALID_DAYS])
    train_end = pd.Timestamp(dates[n_days - VALID_DAYS - 1])
    last_date = pd.Timestamp(dates[-1])
    train_start = pd.Timestamp(dates[n_days - VALID_DAYS - TRAIN_DAYS])

    branch_codes = {b: i for i, b in enumerate(sorted(history["branch_id"].unique()))}
    tier_codes = {t: i for i, t in enumerate(sorted(history["tier"].unique()))}

    print("SahalFlow Sentinel - Day 2 liquidity forecaster")
    print(f"  history    : {history['date'].min():%Y-%m-%d} .. {last_date:%Y-%m-%d} "
          f"({n_days} days x {len(branch_codes)} branches = {len(history):,} rows)")
    print(f"  train      : {train_start:%Y-%m-%d} .. {train_end:%Y-%m-%d} ({TRAIN_DAYS} days)")
    print(f"  validation : {valid_start:%Y-%m-%d} .. {last_date:%Y-%m-%d} ({VALID_DAYS} days)")
    print(f"  features   : {len(FEATURES)}  ({', '.join(FEATURES)})")

    # Scale-free targets: USD per USD of branch target float.
    scaled = history.copy()
    for t in TARGETS:
        scaled[t] = scaled[t] / scaled["target_float_usd"]
    calib_start = pd.Timestamp(dates[n_days - VALID_DAYS - CALIBRATION_DAYS])

    def to_usd(frame_or_rec: pd.DataFrame, col: str) -> np.ndarray:
        return (frame_or_rec[col] * frame_or_rec["target_float_usd"]).to_numpy()

    results, bundle_models, val_coverage, branch_errors = [], {}, {}, {}
    names = history.drop_duplicates("branch_id").set_index("branch_id")["branch_name"]
    for target in TARGETS:
        frame = build_frame(scaled, branch_codes, tier_codes, target)
        train = frame[(frame["date"] >= train_start) & (frame["date"] <= train_end)]
        valid = frame[frame["date"] >= valid_start].copy()

        # CQR margin: quantile models fit on the first 120 train days, scored
        # on the last 30 train days. Validation data is never touched here.
        proper = train[train["date"] < calib_start]
        calib = train[train["date"] >= calib_start]
        margin = cqr_margin(fit_models(proper[FEATURES], proper[target]),
                            calib[FEATURES], calib[target])

        val_models = fit_models(train[FEATURES], train[target])
        val_models["cqr_margin"] = margin
        y = to_usd(valid, target)

        # One-step (next-day) predictions use actual lags - standard benchmark.
        p, lo, hi = predict_bounds(val_models, valid[FEATURES])
        f = valid["target_float_usd"].to_numpy()
        p, lo, hi = p * f, lo * f, hi * f
        val_coverage[target] = float(np.mean((y >= lo) & (y <= hi)))

        # Recursive multi-step over the whole validation window (harder test).
        rec = recursive_forecast(scaled, val_models, target, valid_start, VALID_DAYS,
                                 branch_codes, tier_codes)
        rec = rec.merge(valid[["date", "branch_id", target, "target_float_usd"]],
                        on=["date", "branch_id"])
        # Matching multi-step baseline: freeze the last observed 7-day mean.
        frozen = valid.loc[valid["date"] == valid_start, ["branch_id", "rolling_7d_mean"]]
        rec = rec.merge(frozen.rename(columns={"rolling_7d_mean": "frozen_7d"}),
                        on="branch_id")
        y_rec = to_usd(rec, target)

        # Per-branch error of the 30-day recursive forecast (bias = pred - actual).
        err = pd.DataFrame({"branch_id": rec["branch_id"], "actual": y_rec,
                            "pred": to_usd(rec, "pred")})
        err["e"] = err["pred"] - err["actual"]
        branch_errors[target] = [
            {"branch_id": b, "branch_name": str(names[b]),
             "mae": round(float(g["e"].abs().mean()), 2),
             "rmse": round(float(np.sqrt((g["e"] ** 2).mean())), 2),
             "bias": round(float(g["e"].mean()), 2),
             "mean_actual": round(float(g["actual"].mean()), 2)}
            for b, g in err.groupby("branch_id")]

        rows = [
            ("Day 1 baseline: 7-day rolling mean", "next-day",
             *metrics(y, to_usd(valid, "rolling_7d_mean"))),
            ("Seasonal naive: same weekday last week", "next-day",
             *metrics(y, to_usd(valid, "lag_7d"))),
            ("LightGBM", "next-day", *metrics(y, p)),
            ("Day 1 baseline: 7-day mean, frozen", "30-day recursive",
             *metrics(y_rec, to_usd(rec, "frozen_7d"))),
            ("LightGBM", "30-day recursive", *metrics(y_rec, to_usd(rec, "pred"))),
        ]
        for name, mode, mae, rmse in rows:
            results.append({"target": target, "method": name, "mode": mode,
                            "mae": mae, "rmse": rmse})

        # Refit on all available history for production forecasting; reuse the
        # CQR margin learned before the validation window.
        full = frame[frame["date"] >= train_start]
        bundle_models[target] = fit_models(full[FEATURES], full[target])
        bundle_models[target]["cqr_margin"] = margin

    res = pd.DataFrame(results)

    # ---- diagnostics export -------------------------------------------- #
    def pick(target, mode, method_prefix):
        r = res[(res["target"] == target) & (res["mode"] == mode)
                & res["method"].str.startswith(method_prefix)].iloc[0]
        return float(r["mae"]), float(r["rmse"])

    diag_targets = {}
    for target in TARGETS:
        booster = bundle_models[target]["point"].booster_
        gain = booster.feature_importance(importance_type="gain")
        share = gain / gain.sum() if gain.sum() else gain
        importance = sorted(
            [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(FEATURES, share)],
            key=lambda d: -d["importance"])
        metrics_by_mode = {}
        for mode, key in (("next-day", "next_day"), ("30-day recursive", "recursive_30d")):
            b_mae, b_rmse = pick(target, mode, "Day 1")
            m_mae, m_rmse = pick(target, mode, "LightGBM")
            metrics_by_mode[key] = {
                "baseline_mae": round(b_mae, 2), "model_mae": round(m_mae, 2),
                "baseline_rmse": round(b_rmse, 2), "model_rmse": round(m_rmse, 2),
                "mae_reduction_pct": round(100 * (b_mae - m_mae) / b_mae, 1)}
        diag_targets[target] = {
            "feature_importance": importance,
            "importance_type": "LightGBM gain share (production model)",
            "validation_metrics": metrics_by_mode,
            "interval_coverage_80": round(val_coverage[target], 4),
            "branch_error_breakdown": branch_errors[target],
        }
    diagnostics = {
        "model_version": MODEL_VERSION,
        "validation_window": [str(valid_start.date()), str(last_date.date())],
        "primary_target": "net_cash_outflow",
        "units": "USD per branch-day; bias = predicted - actual (30-day recursive)",
        "targets": diag_targets,
    }

    # ---- validation comparison table ------------------------------------ #
    print("\nValidation results (last 30 days, 8 branches, USD per branch-day)")
    header = f"  {'target':<17} {'mode':<17} {'method':<40} {'MAE':>9} {'RMSE':>9}  {'MAE vs base':>11}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for target in TARGETS:
        for mode in ("next-day", "30-day recursive"):
            sub = res[(res["target"] == target) & (res["mode"] == mode)]
            base_mae = sub.iloc[0]["mae"]
            for _, r in sub.iterrows():
                delta = "" if r["method"].startswith("Day 1") else \
                    f"{(r['mae'] - base_mae) / base_mae:+.1%}"
                print(f"  {target:<17} {mode:<17} {r['method']:<40} "
                      f"{r['mae']:>9,.0f} {r['rmse']:>9,.0f}  {delta:>11}")
        print(f"  {target:<17} 80% interval coverage on validation (next-day): "
              f"{val_coverage[target]:.1%}")

    # ---- 14-day production forecast ------------------------------------- #
    fc_start = last_date + pd.Timedelta(days=1)
    fc = {}
    for target in TARGETS:
        rec = recursive_forecast(scaled, bundle_models[target], target, fc_start,
                                 HORIZON, branch_codes, tier_codes)
        floats = rec["branch_id"].map(
            history.drop_duplicates("branch_id").set_index("branch_id")["target_float_usd"])
        for col in ("pred", "lower", "upper"):
            rec[col] = rec[col] * floats
        fc[target] = rec
    net = fc["net_cash_outflow"].rename(columns={
        "pred": "predicted_net_cash_outflow", "lower": "lower_bound", "upper": "upper_bound"})
    out = fc["total_cash_out"].rename(columns={
        "pred": "predicted_cash_out", "lower": "cash_out_lower_bound",
        "upper": "cash_out_upper_bound"}).drop(columns="horizon_day")
    forecast = net.merge(out, on=["date", "branch_id"])
    forecast["predicted_cash_out"] = forecast["predicted_cash_out"].clip(lower=0)
    forecast["cash_out_lower_bound"] = forecast["cash_out_lower_bound"].clip(lower=0)

    meta = history.drop_duplicates("branch_id").set_index("branch_id")
    forecast["branch_name"] = forecast["branch_id"].map(meta["branch_name"])
    forecast["target_float_usd"] = forecast["branch_id"].map(meta["target_float_usd"])
    forecast = add_calendar_features(forecast).sort_values(["branch_id", "date"])

    # Projected float: start from the last observed closing float, reset to the
    # target float on each Saturday top-up, then subtract predicted net outflow.
    last_float = history[history["date"] == last_date].set_index("branch_id")["closing_float"]
    proj = []
    for b, grp in forecast.groupby("branch_id", sort=False):
        f = float(last_float[b])
        for _, r in grp.iterrows():
            if r["is_saturday_topup"]:
                f = float(r["target_float_usd"])
            f -= float(r["predicted_net_cash_outflow"])
            proj.append(f)
    forecast["projected_float"] = proj

    # Forward-looking demand from each forecast day. Near the end of the
    # 14-day horizon the window is shorter, so scale the available mean.
    def forward_sum(s: pd.Series, k: int) -> pd.Series:
        rev = s[::-1]
        return (rev.rolling(k, min_periods=1).mean()[::-1]) * k

    g = forecast.groupby("branch_id", sort=False)["predicted_cash_out"]
    forecast["predicted_demand_7d"] = g.transform(lambda s: forward_sum(s, 7))
    forecast["predicted_demand_14d"] = g.transform(lambda s: forward_sum(s, 14))
    forecast["liquidity_status"] = np.select(
        [forecast["predicted_demand_7d"] > LOW_CASH_RATIO * forecast["projected_float"],
         forecast["projected_float"] > EXCESS_FLOAT_RATIO * forecast["predicted_demand_7d"]],
        ["LOW_CASH_WARNING", "EXCESS_FLOAT"], default="OPTIMAL")

    generated_at = datetime.now(timezone.utc).replace(tzinfo=None)
    table = pd.DataFrame({
        "forecast_date": forecast["date"].dt.date,
        "branch_id": forecast["branch_id"],
        "branch_name": forecast["branch_name"],
        "horizon_day": forecast["horizon_day"].astype(int),
        "day_of_week": forecast["date"].dt.day_name(),
        "is_payday_window": forecast["is_payday_window"].astype(int),
        "predicted_net_cash_outflow": forecast["predicted_net_cash_outflow"].round(2),
        "lower_bound": forecast["lower_bound"].round(2),
        "upper_bound": forecast["upper_bound"].round(2),
        "predicted_cash_out": forecast["predicted_cash_out"].round(2),
        "cash_out_lower_bound": forecast["cash_out_lower_bound"].round(2),
        "cash_out_upper_bound": forecast["cash_out_upper_bound"].round(2),
        "target_float_usd": forecast["target_float_usd"].round(2),
        "projected_float": forecast["projected_float"].round(2),
        "predicted_demand_7d": forecast["predicted_demand_7d"].round(2),
        "predicted_demand_14d": forecast["predicted_demand_14d"].round(2),
        "liquidity_status": forecast["liquidity_status"],
        "model_version": MODEL_VERSION,
        "generated_at": generated_at,
    })

    with duckdb.connect(str(args.db)) as con:
        con.register("forecast_df", table)
        con.execute("""
            CREATE OR REPLACE TABLE gold_branch_forecast_14d AS
            SELECT
                forecast_date, branch_id, branch_name, horizon_day, day_of_week,
                is_payday_window,
                CAST(predicted_net_cash_outflow AS DECIMAL(18,2)) AS predicted_net_cash_outflow,
                CAST(lower_bound          AS DECIMAL(18,2)) AS lower_bound,
                CAST(upper_bound          AS DECIMAL(18,2)) AS upper_bound,
                CAST(predicted_cash_out   AS DECIMAL(18,2)) AS predicted_cash_out,
                CAST(cash_out_lower_bound AS DECIMAL(18,2)) AS cash_out_lower_bound,
                CAST(cash_out_upper_bound AS DECIMAL(18,2)) AS cash_out_upper_bound,
                CAST(target_float_usd     AS DECIMAL(18,2)) AS target_float_usd,
                CAST(projected_float      AS DECIMAL(18,2)) AS projected_float,
                CAST(predicted_demand_7d  AS DECIMAL(18,2)) AS predicted_demand_7d,
                CAST(predicted_demand_14d AS DECIMAL(18,2)) AS predicted_demand_14d,
                liquidity_status, model_version, generated_at
            FROM forecast_df
            ORDER BY branch_id, forecast_date
        """)
        con.unregister("forecast_df")
        n_rows = con.execute("SELECT COUNT(*) FROM gold_branch_forecast_14d").fetchone()[0]
        status_counts = con.execute("""
            SELECT liquidity_status, COUNT(*) FROM gold_branch_forecast_14d
            GROUP BY 1 ORDER BY 1""").fetchall()
        summary = con.execute("""
            SELECT branch_id, branch_name,
                   ROUND(SUM(predicted_net_cash_outflow), 0) AS net_outflow_14d,
                   MAX(predicted_demand_14d) FILTER (WHERE horizon_day = 1) AS demand_14d,
                   MAX(predicted_demand_7d)  FILTER (WHERE horizon_day = 1) AS demand_7d,
                   MAX(projected_float)      FILTER (WHERE horizon_day = 1) AS float_day1,
                   MAX(liquidity_status)     FILTER (WHERE horizon_day = 1) AS status_day1,
                   COUNT(*) FILTER (WHERE liquidity_status = 'LOW_CASH_WARNING') AS warn_days
            FROM gold_branch_forecast_14d GROUP BY 1, 2 ORDER BY 1""").fetchall()

    print(f"\n14-day forecast {fc_start:%Y-%m-%d} .. "
          f"{fc_start + pd.Timedelta(days=HORIZON - 1):%Y-%m-%d}  ->  gold_branch_forecast_14d "
          f"({n_rows} rows)")
    print(f"  {'branch':<22} {'demand_7d':>10} {'demand_14d':>11} {'float_d1':>10} "
          f"{'status_d1':<17} {'warn_days':>9}")
    for b, name, _, d14, d7, f1, s1, w in summary:
        print(f"  {b} {name:<17} {float(d7):>10,.0f} {float(d14):>11,.0f} "
              f"{float(f1):>10,.0f} {s1:<17} {w:>9}")
    print("  status counts: " + ", ".join(f"{s} {n}" for s, n in status_counts))

    # ---- persist ---------------------------------------------------------- #
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_version": MODEL_VERSION,
        "models": bundle_models,              # {target: {point, lower, upper, cqr_margin}}
        "target_scaling": "target / target_float_usd (multiply predictions back)",
        "targets": TARGETS,
        "features": FEATURES,
        "branch_codes": branch_codes,
        "tier_codes": tier_codes,
        "eid_dates": EID_DATES,
        "interval_quantiles": INTERVAL_QUANTILES,
        "thresholds": {"low_cash_ratio": LOW_CASH_RATIO,
                       "excess_float_ratio": EXCESS_FLOAT_RATIO},
        "lgb_params": LGB_PARAMS,
        "trained_from": str(train_start.date()),
        "trained_through": str(last_date.date()),
        "validation": {"window": [str(valid_start.date()), str(last_date.date())],
                       "metrics": results, "interval_coverage": val_coverage},
        "versions": {"lightgbm": lgb.__version__, "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "created_at": generated_at.isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, args.model_out, compress=3)
    diag_path = args.model_out.parent / DEFAULT_DIAGNOSTICS.name
    diag_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(f"Saved diagnostics  -> {diag_path}")
    print(f"\nSaved model bundle -> {args.model_out}")
    print(f"Finished in {time.perf_counter() - t0:.1f}s")
    if n_rows != len(branch_codes) * HORIZON:
        print(f"ERROR: expected {len(branch_codes) * HORIZON} forecast rows, got {n_rows}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
