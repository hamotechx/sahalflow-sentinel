"""
SahalFlow Sentinel - Synthetic Mobile Money & Remittance Data Generator
=======================================================================

Generates a reproducible, realistic transaction log for 8 regional branches
over 180 days and writes the raw landing files to ``data/raw/``:

    data/raw/branches.csv            8 branch reference rows
    data/raw/transactions_raw.csv    150,000 valid transactions
                                     + 750 exact duplicate rows
                                     + 120 malformed rows
                                     = 150,870 raw rows

What is simulated
-----------------
* 6,000 customers, each with a home branch, a typical ticket size, a small
  circle of regular contacts and 1-2 usual remittance recipients.
* Transaction types: CASH_IN, CASH_OUT, TRANSFER, PAYMENT, REMITTANCE.
* Every row carries the sender's balance before/after the transaction and the
  simulation keeps balances consistent (transfers credit the receiver).
* Seasonality:
    - Payday window (25th of month -> 3rd of next month): more traffic and
      far more CASH_OUT.
    - Thursday pre-weekend rush, quieter Friday (Somaliland weekend) with a
      higher share of remittances.
    - Pre-Eid cash-out peaks (Eid al-Fitr ~20 Mar 2026, Eid al-Adha ~27 May 2026).
* Labelled fraud patterns (``is_fraud = 1``, pattern name in ``fraud_pattern``):
    1. ACCOUNT_TAKEOVER  - a single transfer/cash-out draining >85% of the
       victim's balance to a never-seen mule account, mostly at night.
    2. RAPID_CASHOUT_SPLIT - 4-7 cash-outs inside one hour that together empty
       most of the account.
    3. REMITTANCE_SPIKE  - a remittance 4-10x the sender's usual ticket to a
       brand new foreign recipient.
* Realistic overlap and noise (so the fraud model has to work for it):
    - MERCHANT_AGENT segment (~8% of customers): legitimate traders who make
      bursts of 3-7 transactions within an hour, settle suppliers with
      transfers of 80-95% of their balance (some before dawn), and send large
      trade remittances 4-10x their usual ticket to new counterparties.
    - +/-15% random noise on every fraud pattern's timing and amounts, so
      some fraud falls below the textbook thresholds.
    - Unannounced branch liquidity shocks: 12 episodes of 1-3 days where one
      branch sees 1.8-2.6x normal cash-out demand with no calendar signal.
  ``sender_segment`` is written as simulation metadata (like fraud_pattern);
  it is never used as a model feature.
* Data quality defects for the Silver layer to catch: exact duplicate rows,
  null sender/amount, non-positive amounts, broken balance arithmetic, plus
  cosmetic noise (lower-case/padded tx_type, ISO 'T' timestamps).

Everything is driven by a single seed, so row counts and values are identical
on every machine.

Usage
-----
    python src/data_generator.py                # defaults (seed 42, 150k tx)
    python src/data_generator.py --seed 7 --n-transactions 200000
"""

from __future__ import annotations

import argparse
import csv
import heapq
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DEFAULT_SEED = 42
DEFAULT_N_TRANSACTIONS = 150_000
N_DAYS = 180
START_DATE = date(2026, 1, 1)          # 2026-01-01 .. 2026-06-29 inclusive
N_USERS = 6_000

# Fraud incident counts (fixed so the number of fraud rows is deterministic).
N_ACCOUNT_TAKEOVER = 350
N_CASHOUT_SPLIT = 180                  # each incident = 4..7 transactions
N_REMITTANCE_SPIKE = 250

# Realism: legitimate look-alikes, fraud noise, liquidity shocks.
MERCHANT_SHARE = 0.08                  # share of customers in MERCHANT_AGENT segment
MERCHANT_BURSTS = 5.0                  # Poisson mean per merchant: 3-7 tx within an hour
MERCHANT_SETTLEMENTS = 3.0             # Poisson mean: supplier transfer of 80-95% balance
MERCHANT_TRADE_REMITS = 1.5            # Poisson mean: remittance 4-10x usual ticket
FRAUD_NOISE = 0.15                     # +/-15% on fraud timing windows and amounts
N_LIQUIDITY_SHOCKS = 12                # unannounced branch cash-out surges
TRADE_CORRIDORS = ["AE", "ET", "DJ"]
TRADE_CORRIDOR_PROBS = np.array([0.5, 0.25, 0.25])

# Data-quality defects injected into the raw file.
N_DUPLICATES = 750
N_NULL_SENDER = 40
N_NULL_AMOUNT = 30
N_BAD_AMOUNT = 30                      # zero or negative
N_BAD_BALANCE = 20                     # new_balance does not reconcile
TX_TYPE_NOISE_RATE = 0.015             # ' cash_out ' style formatting noise
ISO_T_TIMESTAMP_RATE = 0.02            # '2026-01-01T08:00:00' instead of space

# branch_id, branch_name, region, tier, target_float_usd, traffic share
BRANCHES = [
    ("BR01", "Hargeisa Central", "Maroodi Jeex", "TIER_1",  29_000, 0.24),
    ("BR02", "Jigjiga Yar",      "Maroodi Jeex", "TIER_1",  21_000, 0.17),
    ("BR03", "Burao Hub",        "Togdheer",     "TIER_1",  19_000, 0.15),
    ("BR04", "Berbera Port",     "Saaxil",       "TIER_2",  13_500, 0.12),
    ("BR05", "Borama",           "Awdal",        "TIER_2",  12_500, 0.11),
    ("BR06", "Las Anod",         "Sool",         "TIER_3",   9_500, 0.08),
    ("BR07", "Erigavo",          "Sanaag",       "TIER_3",   7_500, 0.07),
    ("BR08", "Wajaale",          "Gabiley",      "TIER_3",   7_000, 0.06),
]

TX_TYPES = ["CASH_IN", "CASH_OUT", "TRANSFER", "PAYMENT", "REMITTANCE"]
BASE_TYPE_PROBS = np.array([0.24, 0.28, 0.22, 0.18, 0.08])
TYPE_AMOUNT_FACTOR = {"CASH_IN": 0.95, "CASH_OUT": 1.0, "TRANSFER": 0.8,
                      "PAYMENT": 0.35, "REMITTANCE": 1.6}
DEBIT_TYPES = {"CASH_OUT", "TRANSFER", "PAYMENT", "REMITTANCE"}

CORRIDORS = ["ET", "DJ", "KE", "AE", "SO", "GB"]      # outbound destinations
CORRIDOR_PROBS = np.array([0.30, 0.18, 0.12, 0.20, 0.12, 0.08])

# Customer activity by hour of day (two peaks: morning and early evening).
HOUR_WEIGHTS = np.array([1, 0.5, 0.3, 0.3, 0.5, 1.5, 3, 6, 9, 10, 10, 9,
                         7, 6, 7, 8, 9, 10, 9, 7, 5, 3, 2, 1.5], dtype=float)
HOUR_PROBS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
NIGHT_HOURS = np.array([0, 1, 2, 3, 4, 23])

EID_DATES = [date(2026, 3, 20), date(2026, 5, 27)]

RAW_COLUMNS = ["tx_id", "timestamp", "branch_id", "sender_id", "receiver_id",
               "tx_type", "amount_usd", "old_balance", "new_balance",
               "corridor", "is_remittance", "is_fraud", "fraud_pattern",
               "sender_segment"]


# --------------------------------------------------------------------------- #
# Calendar helpers
# --------------------------------------------------------------------------- #
def is_payday_window(d: date) -> bool:
    """Salary window: 25th of the month through the 3rd of the next month."""
    return d.day >= 25 or d.day <= 3


def is_pre_eid(d: date) -> bool:
    return any(0 <= (eid - d).days <= 4 for eid in EID_DATES)


def day_profile(d: date) -> tuple[float, np.ndarray]:
    """Return (traffic multiplier, tx_type probabilities) for a calendar day."""
    mult = 1.0
    probs = BASE_TYPE_PROBS.copy()
    if is_payday_window(d):
        mult *= 1.35
        probs = probs * np.array([0.80, 2.00, 1.0, 1.1, 1.1])
    if d.weekday() == 3:                       # Thursday: pre-weekend rush
        mult *= 1.15
        probs = probs * np.array([1.0, 1.2, 1.0, 1.0, 1.0])
    if d.weekday() == 4:                       # Friday: weekend, remittance day
        mult *= 0.70
        probs = probs * np.array([0.9, 0.9, 1.0, 0.8, 1.8])
    if is_pre_eid(d):
        mult *= 1.5
        probs = probs * np.array([0.8, 1.9, 1.1, 1.3, 1.2])
    return mult, probs / probs.sum()


# --------------------------------------------------------------------------- #
# Population
# --------------------------------------------------------------------------- #
@dataclass
class Population:
    branch_of: np.ndarray          # user index -> branch index
    typical: np.ndarray            # typical ticket size (USD)
    balance: np.ndarray            # running wallet balance (USD)
    activity: np.ndarray           # relative activity weight
    contacts: list                 # user index -> array of contact user indices
    corridor: np.ndarray           # user's usual remittance corridor index
    users_by_branch: list          # branch index -> array of user indices
    probs_by_branch: list          # branch index -> activity probabilities
    is_merchant: np.ndarray        # True for the MERCHANT_AGENT segment


def build_population(rng: np.random.Generator) -> Population:
    shares = np.array([b[5] for b in BRANCHES])
    branch_of = rng.choice(len(BRANCHES), size=N_USERS, p=shares / shares.sum())
    typical = np.round(np.exp(rng.normal(np.log(45), 0.75, N_USERS)), 2)
    typical = np.clip(typical, 3, 2_000)
    balance = np.round(typical * rng.uniform(1.5, 8.0, N_USERS), 2)
    activity = np.exp(rng.normal(0, 0.7, N_USERS))
    corridor = rng.choice(len(CORRIDORS), size=N_USERS, p=CORRIDOR_PROBS)

    # MERCHANT_AGENT segment: bigger tickets, more money on hand, busier.
    is_merchant = rng.random(N_USERS) < MERCHANT_SHARE
    typical = np.where(is_merchant, np.round(typical * 2.5, 2), typical)
    balance = np.where(is_merchant, np.round(typical * rng.uniform(4, 15, N_USERS), 2), balance)
    activity = np.where(is_merchant, activity * 3.0, activity)

    users_by_branch, probs_by_branch = [], []
    for b in range(len(BRANCHES)):
        members = np.flatnonzero(branch_of == b)
        users_by_branch.append(members)
        w = activity[members]
        probs_by_branch.append(w / w.sum())

    contacts = []
    for u in range(N_USERS):
        k = int(rng.integers(3, 9))
        same = users_by_branch[branch_of[u]]
        c = np.where(rng.random(k) < 0.75,
                     rng.choice(same, size=k),
                     rng.integers(0, N_USERS, size=k))
        contacts.append(c[c != u] if np.any(c != u) else np.array([(u + 1) % N_USERS]))
    return Population(branch_of, typical, balance, activity, contacts, corridor,
                      users_by_branch, probs_by_branch, is_merchant)


def user_id(u: int) -> str:
    return f"U{u + 1:06d}"


# --------------------------------------------------------------------------- #
# Event scheduling
# --------------------------------------------------------------------------- #
def random_ts(rng: np.random.Generator, d: date, night: bool = False) -> datetime:
    hour = int(rng.choice(NIGHT_HOURS)) if night else int(rng.choice(24, p=HOUR_PROBS))
    return datetime(d.year, d.month, d.day, hour) + timedelta(seconds=int(rng.integers(0, 3600)))


def schedule_events(rng: np.random.Generator, pop: Population, n_total: int):
    """Build a time-ordered heap of events.

    Each event is (timestamp, seq, kind, payload). ``seq`` keeps ordering
    deterministic when timestamps tie.
    """
    days = [START_DATE + timedelta(days=i) for i in range(N_DAYS)]
    profiles = [day_profile(d) for d in days]
    shares = np.array([b[5] for b in BRANCHES])

    events = []
    seq = 0

    def noise() -> float:
        return float(rng.uniform(1 - FRAUD_NOISE, 1 + FRAUD_NOISE))

    def push(ts, kind, payload):
        nonlocal seq
        events.append((ts, seq, kind, payload))
        seq += 1

    # ---- fraud incidents -------------------------------------------------- #
    n_fraud_rows = 0
    for _ in range(N_ACCOUNT_TAKEOVER):
        d = days[int(rng.integers(0, N_DAYS))]
        drain = float(np.clip(rng.uniform(0.88, 1.0) * noise(), 0.5, 1.0))
        push(random_ts(rng, d, night=rng.random() < 0.6), "ATO",
             {"branch": int(rng.choice(len(BRANCHES), p=shares)), "drain": drain,
              "tx_type": "TRANSFER" if rng.random() < 0.7 else "CASH_OUT"})
        n_fraud_rows += 1

    for i in range(N_CASHOUT_SPLIT):
        d = days[int(rng.integers(0, N_DAYS))]
        start = random_ts(rng, d, night=rng.random() < 0.35)
        if start.hour == 23:                   # keep the whole burst on one day
            start -= timedelta(hours=1)
        k = int(rng.integers(4, 8))
        window = 55 * 60 * noise()                      # can stretch past one hour
        offsets = np.sort(rng.uniform(0, window, k)).astype(int)
        incident = {"branch": int(rng.choice(len(BRANCHES), p=shares)), "k": k,
                    "user": None}
        for j, off in enumerate(offsets):
            push(start + timedelta(seconds=int(off)), "SPLIT",
                 {"incident": incident, "j": j})
        n_fraud_rows += k

    for _ in range(N_REMITTANCE_SPIKE):
        d = days[int(rng.integers(0, N_DAYS))]
        push(random_ts(rng, d, night=rng.random() < 0.3), "REMIT_SPIKE",
             {"branch": int(rng.choice(len(BRANCHES), p=shares)),
              "mult": float(rng.uniform(4.0, 10.0) * noise())})
        n_fraud_rows += 1

    # ---- MERCHANT_AGENT legitimate look-alikes --------------------------- #
    n_merchant_rows = 0
    for u in np.flatnonzero(pop.is_merchant):
        u = int(u)
        for _ in range(rng.poisson(MERCHANT_BURSTS)):          # 3-7 tx in an hour
            d = days[int(rng.integers(0, N_DAYS))]
            start = datetime(d.year, d.month, d.day, int(rng.integers(7, 19)),
                             int(rng.integers(0, 60)))
            k = int(rng.integers(3, 8))
            for off in np.sort(rng.uniform(0, 50 * 60, k)).astype(int):
                tx_type = str(rng.choice(["TRANSFER", "PAYMENT", "CASH_OUT", "CASH_IN"],
                                         p=[0.40, 0.25, 0.25, 0.10]))
                push(start + timedelta(seconds=int(off)), "MERCH_BURST",
                     {"user": u, "tx_type": tx_type})
            n_merchant_rows += k
        for _ in range(rng.poisson(MERCHANT_SETTLEMENTS)):     # supplier settlement
            d = days[int(rng.integers(0, N_DAYS))]
            hour = int(rng.integers(4, 6)) if rng.random() < 0.15 else int(rng.integers(7, 18))
            push(datetime(d.year, d.month, d.day, hour) + timedelta(seconds=int(rng.integers(0, 3600))),
                 "MERCH_SETTLE", {"user": u, "drain": float(rng.uniform(0.80, 0.95))})
            n_merchant_rows += 1
        for _ in range(rng.poisson(MERCHANT_TRADE_REMITS)):    # large trade remittance
            d = days[int(rng.integers(0, N_DAYS))]
            push(random_ts(rng, d), "MERCH_REMIT",
                 {"user": u, "mult": float(rng.uniform(4.0, 10.0))})
            n_merchant_rows += 1

    # ---- unannounced liquidity shocks ------------------------------------ #
    shocks = {}                                                  # (day, branch) -> mult
    for _ in range(N_LIQUIDITY_SHOCKS):
        b = int(rng.choice(len(BRANCHES), p=shares))
        d0 = int(rng.integers(0, N_DAYS))
        mult = float(rng.uniform(1.8, 2.6))
        for di in range(d0, min(d0 + int(rng.integers(1, 4)), N_DAYS)):
            shocks[(di, b)] = mult

    # ---- legitimate traffic ---------------------------------------------- #
    n_legit = n_total - n_fraud_rows - n_merchant_rows
    weights = np.array([[profiles[di][0] * shares[b]
                         * (1 + 0.35 * (shocks.get((di, b), 1.0) - 1))
                         for b in range(len(BRANCHES))]
                        for di in range(N_DAYS)])
    counts = rng.multinomial(n_legit, (weights / weights.sum()).ravel()).reshape(weights.shape)

    for di, d in enumerate(days):
        for b in range(len(BRANCHES)):
            n = int(counts[di, b])
            if n == 0:
                continue
            probs = profiles[di][1]
            if (di, b) in shocks:                                 # cash-out surge
                probs = probs * np.array([0.8, shocks[(di, b)], 1.0, 1.0, 1.0])
                probs = probs / probs.sum()
            users = rng.choice(pop.users_by_branch[b], size=n, p=pop.probs_by_branch[b])
            types = rng.choice(len(TX_TYPES), size=n, p=probs)
            hours = rng.choice(24, size=n, p=HOUR_PROBS)
            secs = rng.integers(0, 3600, size=n)
            base = datetime(d.year, d.month, d.day)
            for u, t, h, s in zip(users, types, hours, secs):
                push(base + timedelta(hours=int(h), seconds=int(s)), "LEGIT",
                     {"user": int(u), "tx_type": TX_TYPES[t]})

    heapq.heapify(events)
    return events, n_fraud_rows, n_legit + n_merchant_rows, n_merchant_rows, shocks


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def pick_funded_user(rng, pop: Population, branch: int, min_balance: float,
                     min_ratio: float = 0.0) -> int:
    """Pick a random customer of ``branch`` who has enough money to be a victim."""
    members = pop.users_by_branch[branch]
    ok = members[(pop.balance[members] >= min_balance) &
                 (pop.balance[members] >= min_ratio * pop.typical[members])]
    if len(ok) == 0:                                # fall back to richest user
        return int(members[np.argmax(pop.balance[members])])
    return int(rng.choice(ok))


def simulate(rng: np.random.Generator, pop: Population, events) -> list[list]:
    rows = []
    mule_counter = 0
    merchants = {b[0]: [f"MRC-{b[0]}-{i:03d}" for i in range(1, 121)] for b in BRANCHES}
    agents = {b[0]: [f"AGT-{b[0]}-{i:02d}" for i in range(1, 16)] for b in BRANCHES}

    def record(ts, u, receiver, tx_type, amount, corridor="", fraud=0, pattern=""):
        old = float(pop.balance[u])
        new = old + amount if tx_type == "CASH_IN" else old - amount
        new = round(new, 2)
        pop.balance[u] = new
        branch_id = BRANCHES[pop.branch_of[u]][0]
        rows.append([None, ts, branch_id, user_id(u), receiver, tx_type,
                     round(amount, 2), round(old, 2), new, corridor,
                     1 if tx_type == "REMITTANCE" else 0, fraud, pattern,
                     "MERCHANT_AGENT" if pop.is_merchant[u] else "RETAIL"])

    def supplier(u: int) -> str:
        b = BRANCHES[pop.branch_of[u]][0]
        return f"SUP-{b}-{int(rng.integers(1, 61)):03d}"

    while events:
        ts, _, kind, p = heapq.heappop(events)

        if kind in ("LEGIT", "MERCH_BURST"):
            u, tx_type = p["user"], p["tx_type"]
            amount = round(float(pop.typical[u] * TYPE_AMOUNT_FACTOR[tx_type]
                                 * np.exp(rng.normal(0, 0.45))), 2)
            amount = max(amount, 0.5)
            bal = float(pop.balance[u])
            if tx_type in DEBIT_TYPES and amount > bal:
                # Not enough money: most customers top up instead, some spend
                # a large share of what is left (gives realistic legit drains).
                if bal < 1.0 or rng.random() < 0.7:
                    tx_type = "CASH_IN"
                else:
                    amount = round(bal * float(rng.uniform(0.3, 0.95)), 2)
            branch_id = BRANCHES[pop.branch_of[u]][0]
            corridor = ""
            if tx_type in ("CASH_IN", "CASH_OUT"):
                receiver = agents[branch_id][int(rng.integers(0, 15))]
            elif tx_type == "PAYMENT":
                receiver = merchants[branch_id][int(rng.integers(0, 120))]
            elif tx_type == "TRANSFER" and kind == "MERCH_BURST":
                receiver = supplier(u)
            elif tx_type == "TRANSFER":
                if rng.random() < 0.88:
                    v = int(rng.choice(pop.contacts[u]))
                else:
                    v = int(rng.integers(0, N_USERS))
                    v = v if v != u else (v + 1) % N_USERS
                receiver = user_id(v)
                pop.balance[v] = round(pop.balance[v] + amount, 2)
            else:  # REMITTANCE to the user's usual family/trade recipients
                corridor = CORRIDORS[pop.corridor[u]] if rng.random() < 0.92 else \
                    CORRIDORS[int(rng.integers(0, len(CORRIDORS)))]
                receiver = f"EXT-{corridor}-{u + 1:06d}-{int(rng.integers(1, 3))}"
            record(ts, u, receiver, tx_type, amount, corridor)

        elif kind == "MERCH_SETTLE":
            u = p["user"]
            amount = round(max(float(pop.balance[u]) * p["drain"], 0.5), 2)
            if amount > float(pop.balance[u]):                  # empty wallet: deposit
                record(ts, u, agents[BRANCHES[pop.branch_of[u]][0]][int(rng.integers(0, 15))],
                       "CASH_IN", round(float(pop.typical[u]) * 3, 2))
            else:
                record(ts, u, supplier(u), "TRANSFER", amount)

        elif kind == "MERCH_REMIT":
            u = p["user"]
            amount = float(pop.typical[u] * TYPE_AMOUNT_FACTOR["REMITTANCE"] * p["mult"])
            amount = round(max(min(amount, float(pop.balance[u]) * 0.95), 0.5), 2)
            if amount > float(pop.balance[u]):
                record(ts, u, agents[BRANCHES[pop.branch_of[u]][0]][int(rng.integers(0, 15))],
                       "CASH_IN", round(float(pop.typical[u]) * 3, 2))
            else:
                corridor = str(rng.choice(TRADE_CORRIDORS, p=TRADE_CORRIDOR_PROBS))
                receiver = f"EXT-{corridor}-TRD-{u + 1:06d}-{int(rng.integers(1, 5))}"
                record(ts, u, receiver, "REMITTANCE", amount, corridor)

        elif kind == "ATO":
            u = pick_funded_user(rng, pop, p["branch"], min_balance=120)
            amount = round(float(pop.balance[u]) * p["drain"], 2)
            mule_counter += 1
            receiver = f"MULE-{mule_counter:05d}"
            if p["tx_type"] == "CASH_OUT":
                receiver = f"AGT-{BRANCHES[p['branch']][0]}-{int(rng.integers(1, 16)):02d}"
            record(ts, u, receiver, p["tx_type"], amount, fraud=1,
                   pattern="ACCOUNT_TAKEOVER")

        elif kind == "SPLIT":
            inc, j = p["incident"], p["j"]
            if inc["user"] is None:
                inc["user"] = pick_funded_user(rng, pop, inc["branch"], min_balance=250)
            u = inc["user"]
            remaining_chunks = inc["k"] - j
            amount = float(pop.balance[u]) * float(rng.uniform(0.80, 0.95)) / remaining_chunks
            amount = round(max(min(amount * float(rng.uniform(1 - FRAUD_NOISE, 1 + FRAUD_NOISE)),
                                   float(pop.balance[u])), 0.5), 2)
            branch_id = BRANCHES[pop.branch_of[u]][0]
            receiver = agents[branch_id][int(rng.integers(0, 15))]
            record(ts, u, receiver, "CASH_OUT", amount, fraud=1,
                   pattern="RAPID_CASHOUT_SPLIT")

        elif kind == "REMIT_SPIKE":
            u = pick_funded_user(rng, pop, p["branch"], min_balance=100, min_ratio=4.5)
            amount = float(pop.typical[u] * TYPE_AMOUNT_FACTOR["REMITTANCE"] * p["mult"])
            amount = round(min(amount, float(pop.balance[u]) * 0.97), 2)
            corridor = CORRIDORS[int(rng.integers(0, len(CORRIDORS)))]
            mule_counter += 1
            receiver = f"EXT-{corridor}-NEW{mule_counter:05d}"
            record(ts, u, receiver, "REMITTANCE", amount, corridor, fraud=1,
                   pattern="REMITTANCE_SPIKE")

    # Rows are already in time order; assign sequential transaction IDs.
    for i, r in enumerate(rows, start=1):
        r[0] = f"TX{i:08d}"
    return rows


# --------------------------------------------------------------------------- #
# Data quality defects
# --------------------------------------------------------------------------- #
def inject_defects(rng: np.random.Generator, rows: list[list]) -> list[list]:
    """Return raw rows = valid rows + duplicates + malformed rows, with noise."""
    n_valid = len(rows)
    raw = [list(r) for r in rows]

    # Malformed rows get fresh IDs after the valid range (upstream rejects).
    next_id = n_valid + 1
    malformed = []
    specs = ([("null_sender", N_NULL_SENDER), ("null_amount", N_NULL_AMOUNT),
              ("bad_amount", N_BAD_AMOUNT), ("bad_balance", N_BAD_BALANCE)])
    for kind, n in specs:
        for idx in rng.choice(n_valid, size=n, replace=False):
            r = list(rows[idx])
            r[0] = f"TX{next_id:08d}"
            next_id += 1
            r[11], r[12] = 0, ""
            if kind == "null_sender":
                r[3] = None
            elif kind == "null_amount":
                r[6] = None
            elif kind == "bad_amount":
                r[6] = -abs(r[6]) if rng.random() < 0.7 else 0.0
            else:
                r[8] = round(r[8] + float(rng.uniform(50, 500)), 2)
            malformed.append(r)

    # Exact duplicates (e.g. message re-delivery from the switch).
    dupes = [list(rows[i]) for i in rng.choice(n_valid, size=N_DUPLICATES, replace=False)]

    raw.extend(malformed)
    raw.extend(dupes)

    # Cosmetic noise that Silver must normalise (applied before ordering, so
    # a duplicate may differ only in formatting from its original).
    for r in raw:
        if rng.random() < TX_TYPE_NOISE_RATE:
            r[5] = f" {r[5].lower()} "
        ts: datetime = r[1]
        sep = "T" if rng.random() < ISO_T_TIMESTAMP_RATE else " "
        r[1] = ts.strftime(f"%Y-%m-%d{sep}%H:%M:%S")

    # Land in roughly arrival order: sort by timestamp text, ties by tx_id.
    raw.sort(key=lambda r: (r[1].replace("T", " "), r[0]))
    return raw


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-transactions", type=int, default=DEFAULT_N_TRANSACTIONS)
    ap.add_argument("--out-dir", type=Path, default=RAW_DIR)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pop = build_population(rng)
    events, n_fraud, n_legit, n_merchant_rows, shocks = schedule_events(
        rng, pop, args.n_transactions)
    rows = simulate(rng, pop, events)
    raw = inject_defects(rng, rows)

    write_csv(args.out_dir / "branches.csv",
              ["branch_id", "branch_name", "region", "tier", "target_float_usd"],
              [b[:5] for b in BRANCHES])
    write_csv(args.out_dir / "transactions_raw.csv", RAW_COLUMNS, raw)

    n_malformed = N_NULL_SENDER + N_NULL_AMOUNT + N_BAD_AMOUNT + N_BAD_BALANCE
    print("SahalFlow Sentinel data generator")
    print(f"  seed                    : {args.seed}")
    print(f"  date range              : {START_DATE} .. {START_DATE + timedelta(days=N_DAYS - 1)}")
    print(f"  customers               : {N_USERS:,}")
    print(f"  valid transactions      : {len(rows):,}  (legit {n_legit:,}, fraud {n_fraud:,}, "
          f"fraud rate {n_fraud / len(rows):.2%})")
    print(f"  merchant-agent senders  : {int(pop.is_merchant.sum()):,} customers, "
          f"{n_merchant_rows:,} burst/settlement/trade transactions")
    print(f"  liquidity shock days    : {len(shocks)} branch-days")
    print(f"  + exact duplicates      : {N_DUPLICATES:,}")
    print(f"  + malformed rows        : {n_malformed:,}")
    print(f"  raw rows written        : {len(raw):,}  -> {args.out_dir / 'transactions_raw.csv'}")
    print(f"  branches written        : {len(BRANCHES)}  -> {args.out_dir / 'branches.csv'}")
    print(f"  elapsed                 : {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
