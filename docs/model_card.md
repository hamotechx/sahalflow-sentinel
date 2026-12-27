# Model Card: SahalFlow Sentinel (v1)

## 1. Overview & Intended Use
SahalFlow Sentinel combines two supervised ML models for mobile money and remittance operations across 8 regional branches:
1. **Branch Cash Liquidity Forecaster (`LightGBM`, 16 features):** Multi-step regressor forecasting daily branch `net_cash_outflow` and `total_cash_out` across a 14-day horizon to guide physical cash rebalancing.
2. **Calibrated Fraud Detector (`fraud-xgb-isotonic-v1`, 22 features):** Imbalance-aware XGBoost binary classifier (`scale_pos_weight=94.2`) wrapped in isotonic probability calibration with SHAP feature attributions for analyst triage.

**Intended Scope:** Treasury liquidity planning and human-in-the-loop compliance triage. Not intended for automated account freezes without analyst review.

---

## 2. Dataset, Behavioral Realism & Split Hygiene
* **Source:** Deterministically generated synthetic dataset (`seed 42`), `2026-01-01` to `2026-06-29`, `6,000` customers, `8` branches.
* **Volume & Quality:** `150,870` raw rows -> `150,000` clean rows (`1,594` labeled fraud events, `1.06%`) after quarantining `870` bad rows (`750` `DUPLICATE_TX_ID`, `70` `NULL_REQUIRED_FIELD`, `30` `NON_POSITIVE_AMOUNT`, `20` `BALANCE_MISMATCH`) via **23 automated SQL/Python DQ checks**.
* **Injected Realism:** `481` `MERCHANT_AGENT` accounts (`14,144` high-velocity burst/settlement/trade transactions overlapping fraud signals) and `23` unannounced branch liquidity shock days.
* **Leakage Prevention:** DQ checks explicitly confirm `fraud_pattern` and `sender_segment` are absent from `gold_fraud_features`. All splits are strictly chronological.

---

## 3. Validation Metrics

### Liquidity Forecaster (Holdout: `2026-05-31` - `2026-06-29`, 30 days x 8 branches)
| Target | Mode | Method | MAE (USD) | RMSE (USD) | MAE vs. Baseline |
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

* Next-day 80% interval coverage: `82.5%` (`net_cash_outflow`), `91.7%` (`total_cash_out`).

### Fraud Detector (Holdout: `2026-05-31` - `2026-06-29`, `24,395` tx, `252` fraud)
| Model Variant | PR-AUC | ROC-AUC | Brier Score | Mean Predicted Prob. |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost uncalibrated | 0.8667 | 0.9942 | 0.004835 | 1.72% |
| **XGBoost + isotonic calibration** | **0.8505** | **0.9930** | **0.003050** | **1.01%** *(obs. 1.03%)* |

* **Risk Tiers (`HIGH >= 0.70`, `MEDIUM >= 0.30`):**
  * `HIGH`: `163` tx, `156` fraud, `95.7%` precision, `61.9%` recall, `$35,506` (`63%` fraud USD)
  * `MEDIUM`: `52` tx, `31` fraud, `59.6%` precision, `12.3%` recall, `$7,753` (`14%` fraud USD)
  * `LOW`: `24,180` tx, `65` fraud, `0.3%` precision, `25.8%` recall, `$13,036` (`23%` fraud USD)
  * `HIGH+MEDIUM`: `215` tx, `187` fraud, `87.0%` precision, `74.2%` recall, `$43,258` (`77%` fraud USD)
* **Pattern Recall (`HIGH+MEDIUM`):** `ACCOUNT_TAKEOVER` `82.5%` (`52/63`), `RAPID_CASHOUT_SPLIT` `70.0%` (`105/150`), `REMITTANCE_SPIKE` `76.9%` (`30/39`).
* **Top Mean `|SHAP|` Drivers:** `sender_balance_drain_pct` (`2.35`), `cash_out_sum_1h` (`1.86`), `amount_usd` (`1.12`), `old_balance` (`1.12`), `amount_to_user_30d_avg_ratio` (`0.90`).
* **Error Audit (`p >= 0.30`):** `28` false positives (`14` `RETAIL`, `14` `MERCHANT_AGENT`) and `65` false negatives (`45` `RAPID_CASHOUT_SPLIT`, `11` `ACCOUNT_TAKEOVER`, `9` `REMITTANCE_SPIKE`).

---

## 4. Limitations & Next Steps
* **Synthetic Data:** Rules-generated merchant and fraud behavior remains cleaner than live mobile money logs; production deployment requires recalibration on confirmed chargebacks/SAR labels and drift monitoring.
* **Calibration Trade-off:** Isotonic regression lowered Brier error by `36.9%` while introducing minor score ties that moved PR-AUC from `0.8667` to `0.8505`.
* **Roadmap:** Expand to dual-currency (`USD`/`SLSH`) tracking, counterparty fan-in/fan-out graph features, and Server-Sent Events live streaming.