"""
Bake live v1 SahalFlow Sentinel API responses into frontend/index.html (and root index.html)
so GitHub Pages displays your exact Windows pipeline metrics, calibration curve, branch MAE,
and FP/FN audit cases offline.

Usage (while uvicorn src.api:app --port 8000 is running):
    python src/build_demo_snapshot.py
"""
from __future__ import annotations

import json
import re
import shutil
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
DASH_PATH = ROOT / "frontend" / "index.html"
ROOT_INDEX = ROOT / "index.html"


def fetch_json(path: str, payload: dict | None = None) -> dict:
    url = API + path
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    else:
        req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    if not DASH_PATH.exists():
        raise FileNotFoundError(f"Dashboard not found at {DASH_PATH}")

    print(f"Fetching live snapshot from {API} ...")
    kpis = fetch_json("/api/kpis")
    branches = [b["branch_id"] for b in kpis["branch_summary"]]
    forecast = {}
    rebalance = []
    for bid in branches:
        fc = fetch_json(f"/api/forecast/{bid}")
        rebalance = fc.pop("rebalance_recommendations", rebalance)
        forecast[bid] = fc

    alerts = {
        tier: fetch_json(f"/api/alerts?risk_tier={tier}&limit=50")
        for tier in ("HIGH", "MEDIUM", "LOW")
    }
    preset = fetch_json(
        "/api/simulate-transaction",
        {
            "branch_id": "BR01",
            "tx_type": "CASH_OUT",
            "amount_usd": 950,
            "sender_balance_usd": 1000,
            "user_30d_avg_usd": 120,
            "tx_count_1h": 4,
            "tx_count_24h": 5,
            "is_new_recipient": True,
            "hour_of_day": 3,
        },
    )
    diagnostics_offline = {
        "net_cash_outflow": fetch_json("/api/diagnostics?liquidity_target=net_cash_outflow&error_type=ALL"),
        "total_cash_out": fetch_json("/api/diagnostics?liquidity_target=total_cash_out&error_type=ALL"),
    }

    snapshot = {
        "kpis": kpis,
        "forecast": forecast,
        "alerts": alerts,
        "preset": preset,
        "rebalance": rebalance,
        "diagnostics_offline": diagnostics_offline,
    }
    encoded = json.dumps(snapshot, separators=(",", ":")).replace("</script>", "<\\/script>")

    html = DASH_PATH.read_text(encoding="utf-8")
    pattern = r'(<script type="application/json" id="demo">).*?(</script>)'
    if not re.search(pattern, html, re.S):
        raise RuntimeError('Could not find <script type="application/json" id="demo"> in frontend/index.html')

    updated = re.sub(pattern, lambda m: f"{m.group(1)}{encoded}{m.group(2)}", html, count=1, flags=re.S)
    DASH_PATH.write_text(updated, encoding="utf-8")
    shutil.copyfile(DASH_PATH, ROOT_INDEX)
    print(f"Updated {DASH_PATH} ({DASH_PATH.stat().st_size:,} bytes)")
    print(f"Copied  {ROOT_INDEX} ({ROOT_INDEX.stat().st_size:,} bytes)")
    print(f"Snapshot stats: {kpis['total_transactions']:,} tx | HIGH={alerts['HIGH']['total_matching']} | MEDIUM={alerts['MEDIUM']['total_matching']}")


if __name__ == "__main__":
    main()
