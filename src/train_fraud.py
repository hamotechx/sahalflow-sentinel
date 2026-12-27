"""
SahalFlow Sentinel - Day 3: Calibrated Fraud Detector + SHAP Compliance Explainer
==================================================================================

Trains an XGBoost fraud classifier on ``gold_fraud_features``, calibrates its
scores into real probabilities, explains every scored transaction with SHAP,
and writes an alert table for the API (Day 4).

Time windows (same cutoff as Day 2, no shuffling anywhere)
----------------------------------------------------------
    fit          2026-01-01 .. 2026-04-30   XGBoost learns here (120 days)
    calibration  2026-05-01 .. 2026-05-30   isotonic calibration (30 days)
    validation   2026-05-31 .. 2026-06-29   untouched test window (30 days)

The training period of Day 2 (Jan 1 - May 30) is split into fit + calibration
because a calibrator must be fitted on data the classifier has not seen. The
fitted XGBoost model is frozen (sklearn ``FrozenEstimator``) and wrapped in
``CalibratedClassifierCV``. Validation is only used for reporting.

Outputs
-------
    gold_fraud_predictions        one row per validation transaction
    models/fraud_detector.joblib  calibrated model, base XGBoost, features,
                                  SHAP reason templates, tier thresholds
    models/fraud_diagnostics.json global mean |SHAP| importance, 10-bin
                                  calibration curves, validation metrics,
                                  confusion counts and the top 10 false
                                  positives / false negatives with reasons

Usage (from the project root, after src/etl_pipeline.py):
    python src/train_fraud.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "data" / "warehouse.duckdb"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "fraud_detector.joblib"
DIAGNOSTICS_NAME = "fraud_diagnostics.json"

SEED = 42
FIT_END = pd.Timestamp("2026-04-30")        # inclusive
TRAIN_END = pd.Timestamp("2026-05-30")      # inclusive (same cutoff as Day 2)
VALID_START = pd.Timestamp("2026-05-31")
CALIBRATION_METHOD = "isotonic"
MODEL_VERSION = "fraud-xgb-isotonic-v1"

TIER_HIGH = 0.70
TIER_MEDIUM = 0.30
TX_TYPES = ["CASH_IN", "CASH_OUT", "TRANSFER", "PAYMENT", "REMITTANCE"]

NUMERIC_FEATURES = [
    "amount_usd", "old_balance", "is_debit", "is_remittance",
    "tx_count_1h", "tx_count_24h", "cash_out_sum_1h",
    "user_30d_prior_tx_count", "user_30d_avg_amount", "amount_to_user_30d_avg_ratio",
    "sender_balance_drain_pct", "is_new_recipient", "time_since_last_tx_sec",
    "hour_of_day", "is_night", "day_of_week_num", "is_payday_window",
]
TX_TYPE_FEATURES = [f"tx_type_{t}" for t in TX_TYPES]
FEATURES = NUMERIC_FEATURES + TX_TYPE_FEATURES

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=2,
    reg_lambda=1.0,
    tree_method="hist",
    eval_metric="aucpr",
    n_jobs=-1,
    random_state=SEED,
)

# --------------------------------------------------------------------------- #
# Plain-English reason templates (pure data, so the bundle loads anywhere).
# Each feature maps to (text when flag/value is "on", text otherwise, formatter).
# {v} is replaced by the formatted feature value.
# --------------------------------------------------------------------------- #
REASON_TEMPLATES: dict[str, tuple[str, str, str]] = {
    "sender_balance_drain_pct": (
        "Moves {v} of the sender's available balance in a single transaction",
        "Moves {v} of the sender's available balance", "pct"),
    "amount_to_user_30d_avg_ratio": (
        "Amount is {v} the sender's 30-day average transaction",
        "Amount is {v} the sender's 30-day average transaction", "ratio"),
    "tx_count_1h": (
        "High velocity: {v} transactions by this sender within 60 minutes",
        "{v} transaction(s) by this sender within 60 minutes", "int"),
    "tx_count_24h": (
        "Elevated daily velocity: {v} transactions by this sender in 24 hours",
        "{v} transaction(s) by this sender in 24 hours", "int"),
    "cash_out_sum_1h": (
        "{v} withdrawn in cash by this sender within the last hour",
        "{v} withdrawn in cash by this sender within the last hour", "money"),
    "is_new_recipient": (
        "First-time transfer to a previously unseen recipient account",
        "Payment to a recipient this sender has used before", "flag"),
    "is_remittance": (
        "Cross-border remittance leaving the network",
        "Domestic (non-remittance) transaction", "flag"),
    "tx_type_REMITTANCE": (
        "Cross-border remittance leaving the network",
        "Not a remittance", "flag"),
    "tx_type_CASH_OUT": (
        "Immediate cash-out of funds at an agent",
        "Not a cash-out", "flag"),
    "tx_type_TRANSFER": (
        "Wallet-to-wallet transfer that moves funds out of the account",
        "Not a wallet transfer", "flag"),
    "tx_type_PAYMENT": ("Merchant payment", "Not a merchant payment", "flag"),
    "tx_type_CASH_IN": ("Cash deposit", "Not a cash deposit", "flag"),
    "is_night": (
        "Initiated during night hours (23:00-05:00)",
        "Initiated during daytime hours", "flag"),
    "hour_of_day": (
        "Unusual time of day ({v})", "Initiated at {v}", "hour"),
    "time_since_last_tx_sec": (
        "{v} since the sender's previous transaction",
        "{v} since the sender's previous transaction", "duration"),
    "amount_usd": ("Large transaction amount ({v})", "Transaction amount {v}", "money"),
    "old_balance": (
        "Account holds a large balance ({v}) at the time of transfer",
        "Account balance of {v} before the transaction", "money"),
    "user_30d_avg_amount": (
        "Sender's usual 30-day ticket is only {v}",
        "Sender's usual 30-day ticket is {v}", "money"),
    "user_30d_prior_tx_count": (
        "Sparse history: {v} transaction(s) by the sender in the prior 30 days",
        "{v} transaction(s) by the sender in the prior 30 days", "int"),
    "is_debit": ("Funds leaving the account", "Funds entering the account", "flag"),
    "is_payday_window": (
        "Occurs in the salary window (25th-3rd)", "Occurs outside the salary window", "flag"),
    "day_of_week_num": ("Unusual day of week ({v})", "Day of week: {v}", "dow"),
}
DOW_NAMES = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
             5: "Friday", 6: "Saturday", 7: "Sunday"}


def format_value(value, kind: str) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "no prior history"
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
        s = float(value)
        if s < 60:
            n = round(s)
            return f"Only {n} second{'s' if n != 1 else ''}"
        if s < 3600:
            n = round(s / 60)
            return f"Only {n} minute{'s' if n != 1 else ''}"
        if s < 86400:
            return f"{s / 3600:.1f} hours"
        return f"{s / 86400:.0f} days"
    return str(value)


NO_HISTORY_TEXT = {
    "amount_to_user_30d_avg_ratio":
        "No 30-day transaction history to compare against (new or dormant sender)",
    "user_30d_avg_amount":
        "No 30-day transaction history to compare against (new or dormant sender)",
    "time_since_last_tx_sec": "First recorded transaction by this sender",
}


def reason_text(feature: str, value, templates: dict = REASON_TEMPLATES,
                neutral: bool = False) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return NO_HISTORY_TEXT.get(feature, f"Missing value for {feature}")
    on_text, off_text, kind = templates.get(feature, ("{v} ({f})", "{v} ({f})", "raw"))
    if kind == "flag":
        return on_text if value == 1 else off_text
    # Highlight wording ("on") applies when the value is notable.
    notable = {
        "sender_balance_drain_pct": lambda v: v > 0.85,
        "amount_to_user_30d_avg_ratio": lambda v: v > 3.5,
        "tx_count_1h": lambda v: v >= 4,
        "tx_count_24h": lambda v: v >= 6,
    }.get(feature, lambda v: True)
    try:
        use_on = value is not None and not np.isnan(value) and notable(value)
    except TypeError:
        use_on = True
    text = on_text if (use_on and not neutral) else off_text
    return text.replace("{v}", format_value(value, kind)).replace("{f}", feature)


def explain_negative(shap_row: np.ndarray, x_row: pd.Series, top_k: int = 3) -> list[str]:
    """Top-k features that pushed the score DOWN (why the model thought it was safe)."""
    reasons: list[str] = []
    for i in np.argsort(shap_row):
        if shap_row[i] >= 0 or len(reasons) == top_k:
            break
        text = reason_text(FEATURES[i], x_row.iloc[i], neutral=True)
        if text not in reasons:
            reasons.append(text)
    return reasons


def calibration_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Uniform-width reliability bins on [0, 1]; empty bins report count 0."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        out.append({"bin_center": round(float((edges[b] + edges[b + 1]) / 2), 2),
                    "mean_predicted": round(float(p[m].mean()), 4) if n else None,
                    "observed_rate": round(float(y[m].mean()), 4) if n else None,
                    "count": n})
    return out


def explain_row(shap_row: np.ndarray, x_row: pd.Series, top_k: int = 3) -> list[str]:
    """Top-k positive SHAP drivers as plain-English reasons (duplicates merged)."""
    order = np.argsort(-shap_row)
    reasons: list[str] = []
    for i in order:
        if shap_row[i] <= 0 or len(reasons) == top_k:
            break
        text = reason_text(FEATURES[i], x_row.iloc[i])
        if text not in reasons:
            reasons.append(text)
    return reasons + [None] * (top_k - len(reasons))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute("""
        SELECT g.*, s.fraud_pattern, s.sender_segment, b.branch_name
        FROM gold_fraud_features AS g
        JOIN silver_clean_transactions AS s USING (tx_id)
        JOIN dim_branches AS b ON b.branch_id = g.branch_id
        ORDER BY g.tx_timestamp, g.tx_id
    """).df()
    df["tx_date"] = pd.to_datetime(df["tx_date"])
    return df


def make_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC_FEATURES].astype(float).copy()
    for t in TX_TYPES:
        X[f"tx_type_{t}"] = (df["tx_type"] == t).astype(float)
    return X[FEATURES]


def risk_tier(p: np.ndarray) -> np.ndarray:
    return np.select([p >= TIER_HIGH, p >= TIER_MEDIUM], ["HIGH", "MEDIUM"], default="LOW")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Train the SahalFlow fraud detector.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if not args.db.exists():
        print(f"ERROR: {args.db} not found. Run src/etl_pipeline.py first.", file=sys.stderr)
        return 1

    with duckdb.connect(str(args.db), read_only=True) as con:
        df = load_data(con)

    fit_df = df[df["tx_date"] <= FIT_END]
    cal_df = df[(df["tx_date"] > FIT_END) & (df["tx_date"] <= TRAIN_END)]
    val_df = df[df["tx_date"] >= VALID_START].reset_index(drop=True)
    X_fit, y_fit = make_matrix(fit_df), fit_df["is_fraud"].to_numpy()
    X_cal, y_cal = make_matrix(cal_df), cal_df["is_fraud"].to_numpy()
    X_val, y_val = make_matrix(val_df), val_df["is_fraud"].to_numpy()

    print("SahalFlow Sentinel - Day 3 calibrated fraud detector")
    print(f"  rows loaded : {len(df):,}  fraud {int(df['is_fraud'].sum()):,} "
          f"({df['is_fraud'].mean():.2%})")
    for name, part in (("fit", fit_df), ("calibration", cal_df), ("validation", val_df)):
        print(f"  {name:<11} : {part['tx_date'].min():%Y-%m-%d} .. "
              f"{part['tx_date'].max():%Y-%m-%d}  {len(part):>7,} rows  "
              f"{int(part['is_fraud'].sum()):>5,} fraud ({part['is_fraud'].mean():.2%})")

    # ---- 1. XGBoost with class-imbalance weighting ------------------------- #
    spw = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
    base = xgb.XGBClassifier(scale_pos_weight=spw, **XGB_PARAMS)
    base.fit(X_fit, y_fit)
    print(f"  scale_pos_weight = {spw:.1f}  ({len(FEATURES)} features)")

    # ---- 2. Calibration on the held-out calibration window ------------------- #
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method=CALIBRATION_METHOD)
    calibrated.fit(X_cal, y_cal)

    p_raw = base.predict_proba(X_val)[:, 1]
    p_cal = calibrated.predict_proba(X_val)[:, 1]

    print(f"\nValidation metrics ({len(val_df):,} transactions, {int(y_val.sum())} fraud)")
    print(f"  {'model':<30} {'PR-AUC':>8} {'ROC-AUC':>8} {'Brier':>9} {'mean p':>8}")
    for name, p in (("XGBoost uncalibrated", p_raw),
                    (f"XGBoost + {CALIBRATION_METHOD} calibration", p_cal)):
        print(f"  {name:<30} {average_precision_score(y_val, p):>8.4f} "
              f"{roc_auc_score(y_val, p):>8.4f} {brier_score_loss(y_val, p):>9.5f} "
              f"{p.mean():>8.4f}")
    print(f"  {'(observed fraud rate)':<30} {'':>8} {'':>8} {'':>9} {y_val.mean():>8.4f}")

    # ---- risk tiers ---------------------------------------------------------- #
    tiers = risk_tier(p_cal)
    total_fraud = int(y_val.sum())
    total_fraud_usd = float(val_df.loc[y_val == 1, "amount_usd"].sum())
    print(f"\nRisk tiers (calibrated; HIGH >= {TIER_HIGH:.2f}, MEDIUM >= {TIER_MEDIUM:.2f})")
    print(f"  {'tier':<14} {'tx':>7} {'fraud':>6} {'precision':>10} {'recall':>8} "
          f"{'fraud USD caught':>17}")
    tier_stats = {}
    for label, mask in (("HIGH", tiers == "HIGH"), ("MEDIUM", tiers == "MEDIUM"),
                        ("LOW", tiers == "LOW"),
                        ("HIGH+MEDIUM", tiers != "LOW")):
        n = int(mask.sum())
        tp = int(y_val[mask].sum())
        prec = tp / n if n else float("nan")
        rec = tp / total_fraud if total_fraud else float("nan")
        usd = float(val_df.loc[mask & (y_val == 1), "amount_usd"].sum())
        tier_stats[label] = {"n": n, "fraud": tp, "precision": prec, "recall": rec,
                             "fraud_usd": usd}
        print(f"  {label:<14} {n:>7,} {tp:>6} {prec:>10.1%} {rec:>8.1%} "
              f"{usd:>12,.0f} ({usd / total_fraud_usd:.0%})")

    print("\nRecall by fraud pattern (HIGH+MEDIUM)")
    flagged = tiers != "LOW"
    for pattern, grp in val_df[y_val == 1].groupby("fraud_pattern"):
        caught = int(flagged[grp.index].sum())
        print(f"  {pattern:<22} {caught:>4} / {len(grp):<4} ({caught / len(grp):.1%})")

    # ---- 3. SHAP explanations --------------------------------------------- #
    explainer = shap.TreeExplainer(base)
    shap_values = np.asarray(explainer.shap_values(X_val))
    reasons = [explain_row(shap_values[i], X_val.iloc[i]) for i in range(len(X_val))]
    reasons = np.array(reasons, dtype=object)

    # ---- 4. Alert table ---------------------------------------------------- #
    scored_at = datetime.now(timezone.utc).replace(tzinfo=None)
    out = pd.DataFrame({
        "tx_id": val_df["tx_id"],
        "branch_id": val_df["branch_id"],
        "branch_name": val_df["branch_name"],
        "timestamp": val_df["tx_timestamp"],
        "tx_type": val_df["tx_type"],
        "amount_usd": val_df["amount_usd"].round(2),
        "fraud_probability": np.round(p_cal, 4),
        "raw_model_score": np.round(p_raw, 4),
        "risk_tier": tiers,
        "top_shap_reason_1": reasons[:, 0],
        "top_shap_reason_2": reasons[:, 1],
        "top_shap_reason_3": reasons[:, 2],
        "review_status": np.where(tiers == "LOW", "AUTO_CLEARED", "PENDING_REVIEW"),
        "label_is_fraud": y_val.astype(int),     # simulation ground truth, for evaluation
        "model_version": MODEL_VERSION,
        "scored_at": scored_at,
    })
    with duckdb.connect(str(args.db)) as con:
        con.register("pred_df", out)
        con.execute("""
            CREATE OR REPLACE TABLE gold_fraud_predictions AS
            SELECT tx_id, branch_id, branch_name, "timestamp", tx_type,
                   CAST(amount_usd AS DECIMAL(18,2)) AS amount_usd,
                   fraud_probability, raw_model_score, risk_tier,
                   top_shap_reason_1, top_shap_reason_2, top_shap_reason_3,
                   review_status, label_is_fraud, model_version, scored_at
            FROM pred_df
            ORDER BY fraud_probability DESC, "timestamp" DESC
        """)
        con.unregister("pred_df")
        n_rows = con.execute("SELECT COUNT(*) FROM gold_fraud_predictions").fetchone()[0]
        tier_counts = con.execute("""SELECT risk_tier, COUNT(*) FROM gold_fraud_predictions
                                     GROUP BY 1 ORDER BY 1""").fetchall()
        examples = con.execute("""
            SELECT tx_id, branch_name, tx_type, amount_usd, fraud_probability,
                   top_shap_reason_1, top_shap_reason_2, top_shap_reason_3
            FROM gold_fraud_predictions WHERE risk_tier = 'HIGH'
            ORDER BY fraud_probability DESC, amount_usd DESC LIMIT 3""").fetchall()

    print(f"\ngold_fraud_predictions: {n_rows:,} rows  ("
          + ", ".join(f"{t} {n:,}" for t, n in tier_counts) + ")")
    print("Example HIGH-risk alerts")
    for tx, branch, tx_type, amt, prob, r1, r2, r3 in examples:
        print(f"  {tx}  {branch} | {tx_type} ${float(amt):,.2f} | p={prob:.2f}")
        for r in (r1, r2, r3):
            if r:
                print(f"      - {r}")

    # ---- model bundle -------------------------------------------------------- #
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_version": MODEL_VERSION,
        "calibrated_model": calibrated,          # use .predict_proba(X)[:, 1]
        "base_model": base,                      # XGBClassifier for shap.TreeExplainer
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "tx_types": TX_TYPES,
        "reason_templates": REASON_TEMPLATES,    # feature -> (on_text, off_text, format)
        "no_history_text": NO_HISTORY_TEXT,
        "reason_notable_thresholds": {"sender_balance_drain_pct": 0.85,
                                      "amount_to_user_30d_avg_ratio": 3.5,
                                      "tx_count_1h": 4, "tx_count_24h": 6},
        "tier_thresholds": {"HIGH": TIER_HIGH, "MEDIUM": TIER_MEDIUM},
        "calibration_method": CALIBRATION_METHOD,
        "scale_pos_weight": spw,
        "xgb_params": XGB_PARAMS,
        "windows": {"fit": ["2026-01-01", str(FIT_END.date())],
                    "calibration": [str((FIT_END + pd.Timedelta(days=1)).date()),
                                    str(TRAIN_END.date())],
                    "validation": [str(VALID_START.date()),
                                   str(val_df["tx_date"].max().date())]},
        "validation_metrics": {
            "pr_auc_raw": float(average_precision_score(y_val, p_raw)),
            "pr_auc_calibrated": float(average_precision_score(y_val, p_cal)),
            "roc_auc_raw": float(roc_auc_score(y_val, p_raw)),
            "roc_auc_calibrated": float(roc_auc_score(y_val, p_cal)),
            "brier_raw": float(brier_score_loss(y_val, p_raw)),
            "brier_calibrated": float(brier_score_loss(y_val, p_cal)),
            "tiers": tier_stats,
        },
        "versions": {"xgboost": xgb.__version__, "scikit-learn": sklearn.__version__,
                     "shap": shap.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__},
        "created_at": scored_at.isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, args.model_out, compress=3)
    print(f"\nSaved model bundle -> {args.model_out}")

    # ---- diagnostics export -------------------------------------------- #
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = sorted([{"feature": f, "mean_abs_shap": round(float(v), 4)}
                         for f, v in zip(FEATURES, mean_abs)], key=lambda d: -d["mean_abs_shap"])

    def confusion(threshold: float) -> dict:
        pred = p_cal >= threshold
        tp = int((pred & (y_val == 1)).sum()); fp = int((pred & (y_val == 0)).sum())
        fn = int((~pred & (y_val == 1)).sum()); tn = int((~pred & (y_val == 0)).sum())
        return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "recall": round(tp / (tp + fn), 4) if tp + fn else None}

    def case(i: int, error_type: str) -> dict:
        r = val_df.iloc[i]
        return {
            "error_type": error_type,
            "tx_id": r["tx_id"], "branch_id": r["branch_id"], "branch_name": r["branch_name"],
            "timestamp": r["tx_timestamp"].isoformat(), "tx_type": r["tx_type"],
            "amount_usd": round(float(r["amount_usd"]), 2),
            "fraud_probability": round(float(p_cal[i]), 4), "risk_tier": str(tiers[i]),
            "actual_label": int(y_val[i]),
            "fraud_pattern": r["fraud_pattern"] if isinstance(r["fraud_pattern"], str) else None,
            "sender_segment": r["sender_segment"],
            "shap_reasons": [x for x in reasons[i] if x],
            "mitigating_reasons": explain_negative(shap_values[i], X_val.iloc[i]),
        }

    flag = TIER_MEDIUM
    fp_idx = [int(i) for i in np.argsort(-p_cal) if y_val[i] == 0][:10]
    fn_idx = [int(i) for i in np.argsort(p_cal, kind="stable") if y_val[i] == 1][:10]
    fp_all = (p_cal >= flag) & (y_val == 0)
    fn_all = (p_cal < flag) & (y_val == 1)
    diagnostics = {
        "model_version": MODEL_VERSION,
        "validation_window": bundle["windows"]["validation"],
        "n_validation": int(len(y_val)), "n_fraud": int(y_val.sum()),
        "feature_importance": importance,
        "importance_type": "mean |SHAP| on validation (base XGBoost, log-odds)",
        "calibration_curve": calibration_curve(y_val, p_cal),
        "calibration_curve_uncalibrated": calibration_curve(y_val, p_raw),
        "validation_metrics": {
            "pr_auc": round(float(average_precision_score(y_val, p_cal)), 4),
            "roc_auc": round(float(roc_auc_score(y_val, p_cal)), 4),
            "pr_auc_uncalibrated": round(float(average_precision_score(y_val, p_raw)), 4),
            "roc_auc_uncalibrated": round(float(roc_auc_score(y_val, p_raw)), 4),
            "brier_uncalibrated": round(float(brier_score_loss(y_val, p_raw)), 6),
            "brier_calibrated": round(float(brier_score_loss(y_val, p_cal)), 6),
            "mean_predicted": round(float(p_cal.mean()), 4),
            "observed_rate": round(float(y_val.mean()), 4),
        },
        "confusion": {"medium_and_above": confusion(TIER_MEDIUM), "high": confusion(TIER_HIGH)},
        "error_summary": {
            "flag_threshold": flag,
            "false_positives": int(fp_all.sum()),
            "false_positives_by_segment": val_df.loc[fp_all, "sender_segment"].value_counts().to_dict(),
            "false_negatives": int(fn_all.sum()),
            "false_negatives_by_pattern": val_df.loc[fn_all, "fraud_pattern"].value_counts().to_dict(),
        },
        "error_cases": [case(i, "FALSE_POSITIVE") for i in fp_idx]
                       + [case(i, "FALSE_NEGATIVE") for i in fn_idx],
        "error_case_rules": "Top 10 non-fraud by highest calibrated probability and top 10 "
                            "fraud by lowest probability; sender_segment and fraud_pattern "
                            "are simulation metadata, not model inputs.",
    }
    diag_path = args.model_out.parent / DIAGNOSTICS_NAME
    diag_path.write_text(json.dumps(diagnostics, indent=2, default=str), encoding="utf-8")
    print(f"Saved diagnostics  -> {diag_path}")
    es = diagnostics["error_summary"]
    print(f"\nErrors at p >= {flag:.2f}: {es['false_positives']} false positives "
          f"{es['false_positives_by_segment']}, {es['false_negatives']} false negatives "
          f"{es['false_negatives_by_pattern']}")
    print("Top mean |SHAP| features: " + ", ".join(
        f"{d['feature']} {d['mean_abs_shap']:.2f}" for d in importance[:5]))
    print(f"Finished in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
