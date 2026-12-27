-- =============================================================================
-- SahalFlow Sentinel | 02 SILVER LAYER - typed, deduplicated, reconciled
-- =============================================================================
-- Inputs  : bronze_branches, bronze_raw_transactions
-- Outputs : dim_branches                    typed branch dimension
--           silver_clean_transactions       one valid row per tx_id
--           silver_quarantine_transactions  every rejected Bronze row + reason
--           fact_transactions (view)        blueprint alias of the clean table
--
-- Rules (in order; the first failing rule becomes the dq_reason):
--   1. DUPLICATE_TX_ID      keep the first arrival of each tx_id, quarantine the rest
--   2. NULL_REQUIRED_FIELD  tx_id, timestamp, branch_id, sender_id, tx_type, amount_usd
--   3. INVALID_TX_TYPE      must be one of the 5 supported types
--   4. UNKNOWN_BRANCH       branch_id must exist in dim_branches
--   5. NON_POSITIVE_AMOUNT  amount_usd must be > 0
--   6. BALANCE_MISMATCH     new_balance must equal old_balance +/- amount_usd
--                           (credit for CASH_IN, debit for every other type)
-- Invariant checked by etl_pipeline.py:
--   bronze rows = silver_clean rows + silver_quarantine rows
-- =============================================================================

-- Branch dimension -------------------------------------------------------------
CREATE OR REPLACE TABLE dim_branches AS
SELECT
    TRIM(branch_id)                          AS branch_id,
    TRIM(branch_name)                        AS branch_name,
    TRIM(region)                             AS region,
    UPPER(TRIM(tier))                        AS tier,
    CAST(target_float_usd AS DECIMAL(18, 2)) AS target_float_usd
FROM bronze_branches;

-- Step 1: type + normalise every Bronze row ----------------------------------------
-- TRY_CAST turns unparseable values into NULL so they fail rule 2 instead of
-- crashing the pipeline. 'T'-separated ISO timestamps are aligned to the
-- standard 'YYYY-MM-DD HH:MM:SS' form; tx_type is trimmed and upper-cased.
CREATE OR REPLACE TEMP TABLE _silver_typed AS
SELECT
    NULLIF(TRIM(tx_id), '')                                       AS tx_id,
    TRY_CAST(REPLACE(TRIM("timestamp"), 'T', ' ') AS TIMESTAMP)   AS tx_timestamp,
    NULLIF(UPPER(TRIM(branch_id)), '')                            AS branch_id,
    NULLIF(UPPER(TRIM(sender_id)), '')                            AS sender_id,
    NULLIF(UPPER(TRIM(receiver_id)), '')                          AS receiver_id,
    NULLIF(UPPER(TRIM(tx_type)), '')                              AS tx_type,
    TRY_CAST(amount_usd  AS DECIMAL(18, 2))                       AS amount_usd,
    TRY_CAST(old_balance AS DECIMAL(18, 2))                       AS old_balance,
    TRY_CAST(new_balance AS DECIMAL(18, 2))                       AS new_balance,
    NULLIF(UPPER(TRIM(corridor)), '')                             AS corridor,
    COALESCE(TRY_CAST(is_remittance AS INTEGER), 0)               AS is_remittance,
    COALESCE(TRY_CAST(is_fraud AS INTEGER), 0)                    AS is_fraud,
    NULLIF(TRIM(fraud_pattern), '')                               AS fraud_pattern,
    COALESCE(NULLIF(UPPER(TRIM(sender_segment)), ''), 'RETAIL')   AS sender_segment,
    _source_row,
    _ingested_at,
    -- first arrival wins; later copies of the same tx_id are duplicates
    ROW_NUMBER() OVER (PARTITION BY TRIM(tx_id) ORDER BY _source_row) AS _dup_rank
FROM bronze_raw_transactions;

-- Step 2: evaluate data-quality rules --------------------------------------------
CREATE OR REPLACE TEMP TABLE _silver_validated AS
SELECT
    t.*,
    CASE
        WHEN t._dup_rank > 1
            THEN 'DUPLICATE_TX_ID'
        WHEN t.tx_id IS NULL OR t.tx_timestamp IS NULL OR t.branch_id IS NULL
          OR t.sender_id IS NULL OR t.tx_type IS NULL OR t.amount_usd IS NULL
            THEN 'NULL_REQUIRED_FIELD'
        WHEN t.tx_type NOT IN ('CASH_IN', 'CASH_OUT', 'TRANSFER', 'PAYMENT', 'REMITTANCE')
            THEN 'INVALID_TX_TYPE'
        WHEN b.branch_id IS NULL
            THEN 'UNKNOWN_BRANCH'
        WHEN t.amount_usd <= 0
            THEN 'NON_POSITIVE_AMOUNT'
        WHEN t.old_balance IS NULL OR t.new_balance IS NULL
          OR ABS(t.new_balance - (t.old_balance
                 + CASE WHEN t.tx_type = 'CASH_IN' THEN t.amount_usd
                        ELSE -t.amount_usd END)) > 0.01
            THEN 'BALANCE_MISMATCH'
        ELSE NULL
    END AS dq_reason
FROM _silver_typed AS t
LEFT JOIN dim_branches AS b USING (branch_id);

-- Step 3a: clean, analytics-ready transactions -------------------------------------
CREATE OR REPLACE TABLE silver_clean_transactions AS
SELECT
    tx_id,
    tx_timestamp,
    CAST(tx_timestamp AS DATE)                              AS tx_date,
    branch_id,
    sender_id,
    receiver_id,
    tx_type,
    amount_usd,
    old_balance,
    new_balance,
    CASE WHEN tx_type = 'CASH_IN' THEN 0 ELSE 1 END         AS is_debit,
    corridor,
    is_remittance,
    is_fraud,
    fraud_pattern,          -- simulation label metadata; NOT a model feature
    sender_segment,         -- simulation metadata (RETAIL / MERCHANT_AGENT); NOT a feature
    _source_row,
    _ingested_at
FROM _silver_validated
WHERE dq_reason IS NULL
ORDER BY tx_timestamp, tx_id;

-- Step 3b: quarantine - nothing is silently dropped --------------------------------
CREATE OR REPLACE TABLE silver_quarantine_transactions AS
SELECT
    dq_reason,
    tx_id, tx_timestamp, branch_id, sender_id, receiver_id, tx_type,
    amount_usd, old_balance, new_balance, corridor, is_remittance, is_fraud,
    _source_row, _ingested_at,
    CURRENT_TIMESTAMP AS _quarantined_at
FROM _silver_validated
WHERE dq_reason IS NOT NULL
ORDER BY _source_row;

-- Blueprint-friendly alias (Section 3: fact_transactions) --------------------------
CREATE OR REPLACE VIEW fact_transactions AS
SELECT tx_id, tx_timestamp AS "timestamp", branch_id, sender_id, receiver_id,
       tx_type, amount_usd, old_balance, new_balance, is_remittance, is_fraud
FROM silver_clean_transactions;

DROP TABLE IF EXISTS _silver_typed;
DROP TABLE IF EXISTS _silver_validated;
