"""Scale check: build a large synthetic portfolio as CSV files and time one weekly run.

    python scripts/scale_test.py --markets 76 --items-per-market 1650      # ~125k items -> ~500k item-weeks
    python scripts/scale_test.py --markets 10 --items-per-market 500       # quick check

Writes into scale_test/ (gitignored): item_level_data.csv, forecast_export.csv, then runs the engine with the SQL
track record and prints how long each step took. Numbers are invented; this only measures speed and memory.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CW = date(2026, 11, 15)
WEEKS = [date(2025, 11, 2) + timedelta(weeks=k) for k in range(62)]
CATS = ["POULTRY", "DAIRY", "PRODUCE", "BAKERY", "FROZEN ENTREES", "DRY GROCERY", "BEVERAGE", "DISPOSABLES"]


def build(out: Path, n_markets: int, per_market: int, seed: int = 1) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    markets = [f"D{1000 + 97 * m:04d}" for m in range(n_markets)]
    n = n_markets * per_market
    mk = np.repeat(markets, per_market)
    item = np.tile(np.arange(1000000, 1000000 + per_market), n_markets).astype(str)
    mu = np.clip(rng.lognormal(2.2, 0.8, n), 1, 250)
    bias = np.exp(rng.normal(0, 0.2, n))
    hist = rng.poisson(mu[:, None], (n, 5)).astype(float)
    lag = np.round(mu[:, None] * bias[:, None] * rng.uniform(0.9, 1.1, (n, 5)), 2)
    items = pd.DataFrame({
        "market": mk, "item": item, "status": 0, "leadtimedays": rng.choice([3, 5, 7, 14], n),
        "shelflife": rng.choice([7, 30, 90, 999], n), "ordercalendar": "ORD_FIXED_4_14",
        "abcclass": rng.choice(list("ABC"), n), "productclass": rng.choice(CATS, n), "replacementitem": "0000000",
        "birthdate": "2022-03-01", "datadate": (CW + timedelta(days=4)).isoformat(), "eventone": "XMAS26",
        "onhand": np.round(mu * rng.uniform(0, 5, n)),
        **{f"sales{w}ago": hist[:, k] for k, w in enumerate(["fiveweeks", "fourweeks", "threeweeks", "twoweeks", "oneweek"])},
        **{f"forecast{w}ago": lag[:, k] for k, w in enumerate(["fiveweeks", "fourweeks", "threeweeks", "twoweeks", "oneweek"])},
    })
    ip = out / "item_level_data.csv"
    items.to_csv(ip, index=False)

    hdr = [f"{w.month}/{w.day}/{w.year % 100:02d}" for w in WEEKS]
    fut = np.array([w >= CW for w in WEEKS])
    base = np.round(mu[:, None] * bias[:, None] * rng.uniform(0.9, 1.1, (n, len(WEEKS))), 2)
    act = rng.poisson(mu[:, None], (n, len(WEEKS))).astype(float)
    total = np.where(fut, base, act)
    ly = rng.poisson(mu[:, None], (n, len(WEEKS))).astype(float)
    loc = np.array([f"{m}-MARKET {m[1:]}/1A" for m in mk])
    unit = np.array([f"{i}-DEMO ITEM {i}" for i in item])
    blocks = []
    for name, vals in (("Total History and Forecast", total), ("Base History and Base Forecast", np.where(fut, base, act)),
                       ("Worksheet Adjustments (7)", np.full_like(total, np.nan)),
                       ("Total Reconciliation (4)", np.zeros_like(total)), ("Last Year Total History", ly)):
        df = pd.DataFrame(vals, columns=hdr)
        df.insert(0, "Time", name)
        df.insert(0, "DmdGroup", "Total")
        df.insert(0, "DmdUnit", unit)
        df.insert(0, "Loc", loc)
        df["_o"] = np.arange(n)
        blocks.append(df)
    by = pd.concat(blocks).sort_values("_o", kind="stable").drop(columns="_o")
    bp = out / "forecast_export.csv"
    by.to_csv(bp, index=False)
    return ip, bp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", type=int, default=10)
    ap.add_argument("--items-per-market", type=int, default=500)
    ap.add_argument("--out", default="scale_test")
    a = ap.parse_args()
    from override_agent.pipeline import run_cycle
    from override_agent.db import TrackDB
    out = Path(a.out)
    t = time.time()
    ip, bp = build(out, a.markets, a.items_per_market)
    print(f"built {a.markets * a.items_per_market:,} items in {a.markets} markets: {time.time() - t:.1f}s")
    t = time.time()
    db = TrackDB(f"sqlite:///{(out / 'track_record.sqlite').resolve().as_posix()}")
    ro = run_cycle(ip, bp, out / "outputs", ledger_path=out / "ledger.csv", snapshot_dir=out / "raw", db=db)
    if ro.weeks_df.empty:
        print("run produced nothing:", "\n".join(ro.issues.as_lines()[:10]))
        return
    print(f"weekly run: {time.time() - t:.1f}s  ->  {len(ro.weeks_df):,} item-weeks, "
          f"{int(ro.weeks_df['changed'].sum()):,} proposals, DB rows {db.counts()}")


if __name__ == "__main__":
    main()
