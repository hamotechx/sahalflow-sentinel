-- =============================================================================
-- SahalFlow Sentinel | 01 BRONZE LAYER - raw landing tables
-- =============================================================================
-- Purpose : Land the raw CSV files exactly as received. Every source column is
--           stored as VARCHAR so that nothing is lost or silently coerced at
--           ingestion time; typing, cleaning and validation happen in Silver.
-- Inputs  : data/raw/branches.csv, data/raw/transactions_raw.csv
-- Outputs : bronze_branches, bronze_raw_transactions
-- Run from the project root (paths are relative), e.g.
--           duckdb data/warehouse.duckdb < sql/01_bronze_schema.sql
-- Idempotent: CREATE OR REPLACE rebuilds the tables on every run.
-- =============================================================================

-- Branch reference data ------------------------------------------------------
CREATE OR REPLACE TABLE bronze_branches AS
SELECT
    src.*,
    ROW_NUMBER() OVER ()             AS _source_row,
    'data/raw/branches.csv'          AS _source_file,
    CURRENT_TIMESTAMP                AS _ingested_at
FROM read_csv(
        'data/raw/branches.csv',
        header      = true,
        all_varchar = true
     ) AS src;

-- Raw transaction log ----------------------------------------------------------
-- Duplicates, nulls, bad amounts and formatting noise are kept on purpose:
-- Bronze is an immutable, auditable copy of what the source system sent.
CREATE OR REPLACE TABLE bronze_raw_transactions AS
SELECT
    src.*,
    ROW_NUMBER() OVER ()             AS _source_row,   -- arrival order in the file
    'data/raw/transactions_raw.csv'  AS _source_file,
    CURRENT_TIMESTAMP                AS _ingested_at
FROM read_csv(
        'data/raw/transactions_raw.csv',
        header      = true,
        all_varchar = true,
        columns     = {
            'tx_id'         : 'VARCHAR',
            'timestamp'     : 'VARCHAR',
            'branch_id'     : 'VARCHAR',
            'sender_id'     : 'VARCHAR',
            'receiver_id'   : 'VARCHAR',
            'tx_type'       : 'VARCHAR',
            'amount_usd'    : 'VARCHAR',
            'old_balance'   : 'VARCHAR',
            'new_balance'   : 'VARCHAR',
            'corridor'      : 'VARCHAR',
            'is_remittance' : 'VARCHAR',
            'is_fraud'      : 'VARCHAR',
            'fraud_pattern' : 'VARCHAR',
            'sender_segment': 'VARCHAR'
        }
     ) AS src;
