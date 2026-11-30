"""Append-only ledger of every override the agent proposed and every decision a planner made.

Blue Yonder cannot tell you later whether a Type 7 value came from this agent or from a planner.
The ledger can. Two jobs:
  1. Engine: a non-zero Type 7 is a planner's (left alone) unless the latest planner DECISION on that
     item-week was approve/edit with a non-zero value, i.e. the agent's value is the one sitting there.
     'proposed' rows never change that: a re-proposal next week must not turn our own override into a
     'planner' one.
  2. Outcome tracking: which proposals were approved, edited or rejected, in which cycle.

Columns: run_id, run_date (the CYCLE week the proposal belongs to), key, week, t7_value, status
Statuses: proposed | approved | edited | rejected | withdrawn
"""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

from .util import to_date

COLS = ["run_id", "run_date", "key", "week", "t7_value", "status"]
DECISIONS = {"approved", "edited", "rejected", "withdrawn"}   # withdrawn = a planner took a decision back
LIVE = {"approved", "edited"}


def read(path: str | Path | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_agent_weeks(path: str | Path | None) -> set[tuple[str, date]]:
    """(key, week) pairs where the agent's approved/edited, non-zero value is currently in Blue Yonder."""
    last: dict[tuple[str, date], tuple[str, float]] = {}
    for row in read(path):
        if row["status"] in DECISIONS:
            last[(row["key"], to_date(row["week"]))] = (row["status"], _f(row["t7_value"]))
    return {k for k, (st, v) in last.items() if st in LIVE and abs(v) > 1e-9}


def latest_decisions(path: str | Path | None) -> dict[tuple[date, str, date], tuple[str, float]]:
    """(cycle week, key, week) -> (status, value) for the most recent decision on each proposal."""
    out: dict[tuple[date, str, date], tuple[str, float]] = {}
    for row in read(path):
        if row["status"] in DECISIONS:
            out[(to_date(row["run_date"]), row["key"], to_date(row["week"]))] = (row["status"], _f(row["t7_value"]))
    return out


def append(path: str | Path, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0
