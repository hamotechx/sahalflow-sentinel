"""
SahalFlow Sentinel - Medallion ETL Pipeline (Bronze -> Silver -> Gold)
======================================================================

Runs the three SQL layers against ``data/warehouse.duckdb`` and then executes
automated data-quality assertions. The process exits with code 1 if any
assertion fails, so it can gate CI or a scheduler.

    sql/01_bronze_schema.sql   raw CSV  -> bronze_branches, bronze_raw_transactions
    sql/02_silver_cleaning.sql Bronze   -> dim_branches, silver_clean_transactions,
                                           silver_quarantine_transactions,
                                           fact_transactions (view)
    sql/03_gold_marts.sql      Silver   -> gold_branch_daily_liquidity,
                                           gold_fraud_features

Usage (from anywhere; paths are resolved from the project root):
    python src/data_generator.py
    python src/etl_pipeline.py
    python src/etl_pipeline.py --db data/warehouse.duckdb --generate
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = PROJECT_ROOT / "sql"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_DB = PROJECT_ROOT / "data" / "warehouse.duckdb"

SQL_STEPS = [
    ("BRONZE", "01_bronze_schema.sql"),
    ("SILVER", "02_silver_cleaning.sql"),
    ("GOLD", "03_gold_marts.sql"),
]

REPORT_TABLES = [
    "bronze_branches",
    "bronze_raw_transactions",
    "dim_branches",
    "silver_clean_transactions",
    "silver_quarantine_transactions",
    "gold_branch_daily_liquidity",
    "gold_fraud_features",
]

# --------------------------------------------------------------------------- #
# Data-quality assertions
# Each query returns a single integer = number of violating rows (expect 0).
# --------------------------------------------------------------------------- #
DQ_CHECKS: list[tuple[str, str]] = [
    # ---- Silver integrity ------------------------------------------------- #
    ("silver: tx_id is unique",
     "SELECT COUNT(*) - COUNT(DISTINCT tx_id) FROM silver_clean_transactions"),
    ("silver: no nulls in required fields",
     """SELECT COUNT(*) FROM silver_clean_transactions
        WHERE tx_id IS NULL OR tx_timestamp IS NULL OR branch_id IS NULL
           OR sender_id IS NULL OR tx_type IS NULL OR amount_usd IS NULL
           OR old_balance IS NULL OR new_balance IS NULL"""),
    ("silver: amount_usd > 0",
     "SELECT COUNT(*) FROM silver_clean_transactions WHERE amount_usd <= 0"),
    ("silver: valid tx_type domain",
     """SELECT COUNT(*) FROM silver_clean_transactions
        WHERE tx_type NOT IN ('CASH_IN','CASH_OUT','TRANSFER','PAYMENT','REMITTANCE')"""),
    ("silver: balance reconciliation (new = old +/- amount)",
     """SELECT COUNT(*) FROM silver_clean_transactions
        WHERE ABS(new_balance - (old_balance + CASE WHEN tx_type = 'CASH_IN'
                                 THEN amount_usd ELSE -amount_usd END)) > 0.01"""),
    ("silver: every branch_id exists in dim_branches",
     """SELECT COUNT(*) FROM silver_clean_transactions s
        LEFT JOIN dim_branches b USING (branch_id) WHERE b.branch_id IS NULL"""),
    ("silver: is_remittance consistent with tx_type",
     """SELECT COUNT(*) FROM silver_clean_transactions
        WHERE (tx_type = 'REMITTANCE') <> (is_remittance = 1)"""),
    ("lineage: bronze = silver_clean + quarantine",
     """SELECT ABS((SELECT COUNT(*) FROM bronze_raw_transactions)
                 - (SELECT COUNT(*) FROM silver_clean_transactions)
                 - (SELECT COUNT(*) FROM silver_quarantine_transactions))"""),
    ("lineage: every quarantined row has a dq_reason",
     "SELECT COUNT(*) FROM silver_quarantine_transactions WHERE dq_reason IS NULL"),
    # ---- Gold liquidity --------------------------------------------------- #
    ("gold liquidity: complete branch x day grid",
     """SELECT ABS(COUNT(*) - (SELECT COUNT(*) FROM dim_branches)
                 * (SELECT COUNT(DISTINCT tx_date) FROM silver_clean_transactions))
        FROM gold_branch_daily_liquidity"""),
    ("gold liquidity: (date, branch_id) is unique",
     """SELECT COUNT(*) - COUNT(DISTINCT ("date", branch_id))
        FROM gold_branch_daily_liquidity"""),
    ("gold liquidity: cash-in total reconciles to silver",
     """SELECT CASE WHEN ABS((SELECT SUM(total_cash_in) FROM gold_branch_daily_liquidity)
                 - (SELECT SUM(amount_usd) FROM silver_clean_transactions
                    WHERE tx_type = 'CASH_IN')) > 0.01 THEN 1 ELSE 0 END"""),
    ("gold liquidity: cash-out total reconciles to silver",
     """SELECT CASE WHEN ABS((SELECT SUM(total_cash_out) FROM gold_branch_daily_liquidity)
                 - (SELECT SUM(amount_usd) FROM silver_clean_transactions
                    WHERE tx_type = 'CASH_OUT')) > 0.01 THEN 1 ELSE 0 END"""),
    ("gold liquidity: net_flow = cash_in - cash_out",
     """SELECT COUNT(*) FROM gold_branch_daily_liquidity
        WHERE ABS(net_flow - (total_cash_in - total_cash_out)) > 0.01"""),
    ("gold liquidity: valid liquidity_status",
     """SELECT COUNT(*) FROM gold_branch_daily_liquidity
        WHERE liquidity_status NOT IN ('OPTIMAL','LOW_CASH_WARNING','EXCESS_FLOAT')"""),
    # ---- Gold fraud features ---------------------------------------------- #
    ("gold fraud: one feature row per clean transaction",
     """SELECT ABS((SELECT COUNT(*) FROM gold_fraud_features)
                 - (SELECT COUNT(*) FROM silver_clean_transactions))"""),
    ("gold fraud: tx_id is unique",
     "SELECT COUNT(*) - COUNT(DISTINCT tx_id) FROM gold_fraud_features"),
    ("gold fraud: fraud labels match silver",
     """SELECT ABS((SELECT SUM(is_fraud) FROM gold_fraud_features)
                 - (SELECT SUM(is_fraud) FROM silver_clean_transactions))"""),
    ("gold fraud: velocity counts are >= 1 and ordered (1h <= 24h)",
     """SELECT COUNT(*) FROM gold_fraud_features
        WHERE tx_count_1h < 1 OR tx_count_24h < tx_count_1h"""),
    ("gold fraud: balance drain pct within [0, 1]",
     """SELECT COUNT(*) FROM gold_fraud_features
        WHERE sender_balance_drain_pct < 0 OR sender_balance_drain_pct > 1"""),
    ("gold fraud: no label leakage column (fraud_pattern absent)",
     """SELECT COUNT(*) FROM information_schema.columns
        WHERE table_name = 'gold_fraud_features' AND column_name = 'fraud_pattern'"""),
    ("gold fraud: no simulation metadata column (sender_segment absent)",
     """SELECT COUNT(*) FROM information_schema.columns
        WHERE table_name = 'gold_fraud_features' AND column_name = 'sender_segment'"""),
    ("silver: sender_segment domain",
     """SELECT COUNT(*) FROM silver_clean_transactions
        WHERE sender_segment NOT IN ('RETAIL', 'MERCHANT_AGENT')"""),
]


def run_sql_file(con: duckdb.DuckDBPyConnection, layer: str, filename: str) -> float:
    path = SQL_DIR / filename
    t0 = time.perf_counter()
    con.execute(path.read_text(encoding="utf-8"))
    elapsed = time.perf_counter() - t0
    print(f"  [{layer:<6}] {filename:<26} OK  ({elapsed:.2f}s)")
    return elapsed


def run_dq_checks(con: duckdb.DuckDBPyConnection) -> int:
    failures = 0
    for name, query in DQ_CHECKS:
        violations = int(con.execute(query).fetchone()[0] or 0)
        status = "PASS" if violations == 0 else "FAIL"
        failures += violations != 0
        detail = "" if violations == 0 else f"  ({violations:,} violating rows)"
        print(f"  [{status}] {name}{detail}")
    return failures


def print_report(con: duckdb.DuckDBPyConnection) -> None:
    print("\nRow counts")
    for table in REPORT_TABLES:
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table:<32} {n:>9,}")

    print("\nQuarantine breakdown")
    for reason, n in con.execute(
            "SELECT dq_reason, COUNT(*) FROM silver_quarantine_transactions "
            "GROUP BY 1 ORDER BY 1").fetchall():
        print(f"  {reason:<32} {n:>9,}")

    n_fraud, rate = con.execute(
        "SELECT SUM(is_fraud), AVG(is_fraud) FROM gold_fraud_features").fetchone()
    print(f"\nFraud labels: {int(n_fraud):,} ({rate:.2%} of clean transactions)")

    print("\nLiquidity status (branch-days)")
    for status, n in con.execute(
            "SELECT liquidity_status, COUNT(*) FROM gold_branch_daily_liquidity "
            "GROUP BY 1 ORDER BY 1").fetchall():
        print(f"  {status:<32} {n:>9,}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the SahalFlow Medallion ETL.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="DuckDB file path")
    ap.add_argument("--generate", action="store_true",
                    help="run src/data_generator.py first")
    args = ap.parse_args()

    # SQL files use paths relative to the project root (data/raw/...).
    os.chdir(PROJECT_ROOT)

    if args.generate:
        subprocess.run([sys.executable, str(PROJECT_ROOT / "src" / "data_generator.py")],
                       check=True)

    for f in ("transactions_raw.csv", "branches.csv"):
        if not (RAW_DIR / f).exists():
            print(f"ERROR: {RAW_DIR / f} not found. Run `python src/data_generator.py` "
                  "first (or pass --generate).", file=sys.stderr)
            return 1

    db_path = args.db if args.db.is_absolute() else PROJECT_ROOT / args.db
    db_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"SahalFlow Sentinel ETL  ->  {db_path}")
    t0 = time.perf_counter()
    with duckdb.connect(str(db_path)) as con:
        for layer, filename in SQL_STEPS:
            run_sql_file(con, layer, filename)

        print("\nData quality checks")
        failures = run_dq_checks(con)
        print_report(con)

    print(f"\nFinished in {time.perf_counter() - t0:.1f}s")
    if failures:
        print(f"\n{failures} data quality check(s) FAILED.", file=sys.stderr)
        return 1
    print(f"All {len(DQ_CHECKS)} data quality checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
