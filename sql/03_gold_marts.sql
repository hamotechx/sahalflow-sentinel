-- =============================================================================
-- SahalFlow Sentinel | 03 GOLD LAYER - analytics & ML feature marts
-- =============================================================================
-- Inputs  : silver_clean_transactions, dim_branches
-- Outputs : gold_branch_daily_liquidity   one row per branch per calendar day
--           gold_fraud_features           one row per clean transaction
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. gold_branch_daily_liquidity
-- -----------------------------------------------------------------------------
-- Physical cash at a branch goes UP on CASH_IN (customer hands over cash) and
-- DOWN on CASH_OUT (customer withdraws cash).
--
-- Float assumption: treasury rebalances every branch back to its
-- target_float_usd at the start of each Somaliland working week (Saturday).
-- closing_float = target_float + cumulative net cash flow since that Saturday.
--
-- liquidity_status (business rules from the architecture doc):
--   LOW_CASH_WARNING : projected 7-day cash outflow  > 85% of closing float
--   EXCESS_FLOAT     : closing float > 2.2x projected 7-day cash outflow
--   OPTIMAL          : otherwise
-- Until the Day 2 model fills predicted_demand_7d, the projection is a naive
-- trailing one: average daily cash-out of the last 7 days x 7.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE gold_branch_daily_liquidity AS
WITH calendar AS (            -- complete branch x day grid, zero-filled
    SELECT CAST(d AS DATE) AS "date"
    FROM generate_series(
        (SELECT MIN(tx_date) FROM silver_clean_transactions),
        (SELECT MAX(tx_date) FROM silver_clean_transactions),
        INTERVAL 1 DAY
    ) AS g(d)
),
grid AS (
    SELECT c."date", b.branch_id, b.branch_name, b.region, b.tier, b.target_float_usd
    FROM calendar AS c CROSS JOIN dim_branches AS b
),
daily AS (
    SELECT
        tx_date                                                        AS "date",
        branch_id,
        COUNT(*)                                                       AS tx_count,
        SUM(amount_usd)                                                AS total_volume_usd,
        SUM(CASE WHEN tx_type = 'CASH_IN'    THEN amount_usd ELSE 0 END) AS total_cash_in,
        SUM(CASE WHEN tx_type = 'CASH_OUT'   THEN amount_usd ELSE 0 END) AS total_cash_out,
        SUM(CASE WHEN tx_type = 'REMITTANCE' THEN amount_usd ELSE 0 END) AS total_remittance_usd,
        SUM(is_fraud)                                                  AS fraud_tx_count
    FROM silver_clean_transactions
    GROUP BY ALL
),
joined AS (
    SELECT
        g.*,
        COALESCE(d.tx_count, 0)                         AS tx_count,
        COALESCE(d.total_volume_usd, 0)                 AS total_volume_usd,
        COALESCE(d.total_cash_in, 0)                    AS total_cash_in,
        COALESCE(d.total_cash_out, 0)                   AS total_cash_out,
        COALESCE(d.total_remittance_usd, 0)             AS total_remittance_usd,
        COALESCE(d.fraud_tx_count, 0)                   AS fraud_tx_count,
        -- Saturday-start week: dayofweek() is 0=Sun .. 6=Sat
        g."date" - CAST((dayofweek(g."date") + 1) % 7 AS INTEGER) AS week_start
    FROM grid AS g
    LEFT JOIN daily AS d USING ("date", branch_id)
),
flows AS (
    SELECT
        *,
        total_cash_in - total_cash_out                  AS net_flow,
        total_cash_out - total_cash_in                  AS net_cash_outflow,
        target_float_usd + SUM(total_cash_in - total_cash_out) OVER (
            PARTITION BY branch_id, week_start ORDER BY "date"
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        )                                               AS closing_float,
        SUM(total_cash_out) OVER w7                     AS rolling_7d_outflow,
        AVG(total_cash_out) OVER w7 * 7                 AS projected_7d_outflow,
        SUM(total_cash_out - total_cash_in) OVER w7     AS rolling_7d_net_outflow,
        SUM(total_cash_out - total_cash_in) OVER w14    AS rolling_14d_net_outflow,
        SUM(total_cash_out - total_cash_in) OVER w30    AS rolling_30d_net_outflow
    FROM joined
    WINDOW
        w7  AS (PARTITION BY branch_id ORDER BY "date" ROWS BETWEEN 6  PRECEDING AND CURRENT ROW),
        w14 AS (PARTITION BY branch_id ORDER BY "date" ROWS BETWEEN 13 PRECEDING AND CURRENT ROW),
        w30 AS (PARTITION BY branch_id ORDER BY "date" ROWS BETWEEN 29 PRECEDING AND CURRENT ROW)
)
SELECT
    "date",
    branch_id,
    branch_name,
    region,
    tier,
    tx_count,
    CAST(total_volume_usd        AS DECIMAL(18, 2)) AS total_volume_usd,
    CAST(total_cash_in           AS DECIMAL(18, 2)) AS total_cash_in,
    CAST(total_cash_out          AS DECIMAL(18, 2)) AS total_cash_out,
    CAST(net_flow                AS DECIMAL(18, 2)) AS net_flow,
    CAST(net_cash_outflow        AS DECIMAL(18, 2)) AS net_cash_outflow,
    CAST(total_remittance_usd    AS DECIMAL(18, 2)) AS total_remittance_usd,
    fraud_tx_count,
    CAST(target_float_usd        AS DECIMAL(18, 2)) AS target_float_usd,
    CAST(closing_float           AS DECIMAL(18, 2)) AS closing_float,
    CAST(rolling_7d_outflow      AS DECIMAL(18, 2)) AS rolling_7d_outflow,
    CAST(rolling_7d_net_outflow  AS DECIMAL(18, 2)) AS rolling_7d_net_outflow,
    CAST(rolling_14d_net_outflow AS DECIMAL(18, 2)) AS rolling_14d_net_outflow,
    CAST(rolling_30d_net_outflow AS DECIMAL(18, 2)) AS rolling_30d_net_outflow,
    CAST(projected_7d_outflow    AS DECIMAL(18, 2)) AS projected_7d_outflow,
    CAST(NULL AS DECIMAL(18, 2))                    AS predicted_demand_7d,  -- filled on Day 2
    CASE WHEN day("date") >= 25 OR day("date") <= 3 THEN 1 ELSE 0 END AS is_payday_window,
    dayname("date")                                 AS day_of_week,
    isodow("date")                                  AS day_of_week_num,       -- 1=Mon .. 7=Sun
    CASE WHEN dayofweek("date") = 5 THEN 1 ELSE 0 END AS is_friday,
    CASE
        WHEN projected_7d_outflow > 0.85 * closing_float THEN 'LOW_CASH_WARNING'
        WHEN closing_float > 2.2 * projected_7d_outflow  THEN 'EXCESS_FLOAT'
        ELSE 'OPTIMAL'
    END                                             AS liquidity_status
FROM flows
ORDER BY branch_id, "date";

-- -----------------------------------------------------------------------------
-- 2. gold_fraud_features
-- -----------------------------------------------------------------------------
-- One row per clean transaction with behavioural features computed strictly
-- from the sender's history up to and including that moment (no look-ahead).
--   tx_count_1h / tx_count_24h        sender velocity (includes current tx)
--   cash_out_sum_1h                   cash withdrawn by sender in last hour
--   user_30d_avg_amount               sender's mean amount over the prior 30
--                                     days, EXCLUDING the current tx (NULL if
--                                     no history)
--   amount_to_user_30d_avg_ratio      amount / user_30d_avg_amount
--   sender_balance_drain_pct          share of the opening balance moved out
--   is_new_recipient                  first time this sender pays this receiver
--   time_since_last_tx_sec            seconds since sender's previous tx
-- fraud_pattern and sender_segment are intentionally excluded: the first
-- leaks the label, the second is simulation metadata a live system would not
-- reliably have, and it would make merchant look-alikes trivially separable.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE gold_fraud_features AS
WITH base AS (
    SELECT
        tx_id, tx_timestamp, tx_date, branch_id, sender_id, receiver_id, tx_type,
        CAST(amount_usd  AS DOUBLE) AS amount_usd,
        CAST(old_balance AS DOUBLE) AS old_balance,
        CAST(new_balance AS DOUBLE) AS new_balance,
        is_debit, is_remittance, corridor, is_fraud
    FROM silver_clean_transactions
),
windows AS (
    SELECT
        *,
        COUNT(*)        OVER w1h  AS tx_count_1h,
        COUNT(*)        OVER w24h AS tx_count_24h,
        SUM(CASE WHEN tx_type = 'CASH_OUT' THEN amount_usd ELSE 0 END) OVER w1h AS cash_out_sum_1h,
        COUNT(*)        OVER w30d AS _cnt_30d,
        SUM(amount_usd) OVER w30d AS _sum_30d,
        ROW_NUMBER() OVER (PARTITION BY sender_id, receiver_id
                           ORDER BY tx_timestamp, tx_id)                   AS _pair_seq,
        LAG(tx_timestamp) OVER (PARTITION BY sender_id
                                ORDER BY tx_timestamp, tx_id)              AS _prev_ts
    FROM base
    WINDOW
        w1h  AS (PARTITION BY sender_id ORDER BY tx_timestamp
                 RANGE BETWEEN INTERVAL 1 HOUR   PRECEDING AND CURRENT ROW),
        w24h AS (PARTITION BY sender_id ORDER BY tx_timestamp
                 RANGE BETWEEN INTERVAL 24 HOURS PRECEDING AND CURRENT ROW),
        w30d AS (PARTITION BY sender_id ORDER BY tx_timestamp
                 RANGE BETWEEN INTERVAL 30 DAYS  PRECEDING AND CURRENT ROW)
)
SELECT
    tx_id,
    tx_timestamp,
    tx_date,
    branch_id,
    sender_id,
    receiver_id,
    tx_type,
    ROUND(amount_usd, 2)                                     AS amount_usd,
    ROUND(old_balance, 2)                                    AS old_balance,
    is_debit,
    is_remittance,
    corridor,
    tx_count_1h,
    tx_count_24h,
    ROUND(cash_out_sum_1h, 2)                                AS cash_out_sum_1h,
    _cnt_30d - 1                                             AS user_30d_prior_tx_count,
    ROUND((_sum_30d - amount_usd) / NULLIF(_cnt_30d - 1, 0), 2) AS user_30d_avg_amount,
    ROUND(amount_usd / NULLIF((_sum_30d - amount_usd) / NULLIF(_cnt_30d - 1, 0), 0), 4)
                                                             AS amount_to_user_30d_avg_ratio,
    CASE WHEN is_debit = 1 AND old_balance > 0
         THEN ROUND(LEAST(amount_usd / old_balance, 1.0), 4)
         ELSE 0.0 END                                        AS sender_balance_drain_pct,
    CASE WHEN _pair_seq = 1 THEN 1 ELSE 0 END                AS is_new_recipient,
    CAST(epoch(tx_timestamp) - epoch(_prev_ts) AS BIGINT)    AS time_since_last_tx_sec,
    hour(tx_timestamp)                                       AS hour_of_day,
    CASE WHEN hour(tx_timestamp) < 5 OR hour(tx_timestamp) = 23 THEN 1 ELSE 0 END AS is_night,
    isodow(tx_timestamp)                                     AS day_of_week_num,
    CASE WHEN day(tx_timestamp) >= 25 OR day(tx_timestamp) <= 3 THEN 1 ELSE 0 END AS is_payday_window,
    is_fraud                                                 -- label
FROM windows
ORDER BY tx_timestamp, tx_id;
