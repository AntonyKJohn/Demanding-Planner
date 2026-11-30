"""RunContext: everything the agents may look at for one weekly cycle (read-only except notes).

Built from the files `propose` writes into outputs/<week>/:
  items.csv  item_weeks.csv  item_inputs.csv  by_long.csv  run_report.json
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ..config import _box
from ..util import to_date


@dataclass
class RunContext:
    run_dir: Path
    items: pd.DataFrame
    weeks: pd.DataFrame
    inputs: pd.DataFrame
    by_long: pd.DataFrame
    report: dict
    kb_dir: Path | None = None
    notes: list[dict] = field(default_factory=list)
    outcomes: dict | None = None
    learning: pd.DataFrame | None = None        # segment factors from the SQL track record (learning.csv)
    track: dict | None = None                   # SQL track record summary (track_record.json)
    db: object = None                           # the user's SQL track record (TrackDB), set by the app for chat

    # ------------------------------------------------------------ construction
    @classmethod
    def from_run_dir(cls, run_dir: str | Path, kb_dir: str | Path | None = None) -> "RunContext":
        d = Path(run_dir)
        need = ["items.csv", "item_weeks.csv", "run_report.json"]
        missing = [f for f in need if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"{d} is missing {missing}: run `override-agent propose` first")
        items = pd.read_csv(d / "items.csv", dtype={"item": str, "market": str}, keep_default_na=True)
        weeks = pd.read_csv(d / "item_weeks.csv", dtype={"item": str, "market": str})
        weeks["week"] = pd.to_datetime(weeks["week"]).dt.date
        inputs = pd.read_csv(d / "item_inputs.csv", dtype={"item": str, "market": str}) \
            if (d / "item_inputs.csv").exists() else pd.DataFrame(columns=["key"])
        by_long = pd.read_csv(d / "by_long.csv") if (d / "by_long.csv").exists() else \
            pd.DataFrame(columns=["key", "week", "measure", "value"])
        if len(by_long):
            by_long["week"] = pd.to_datetime(by_long["week"]).dt.date
        report = json.loads((d / "run_report.json").read_text())
        kb = Path(kb_dir) if kb_dir and Path(kb_dir).exists() else None
        out_file = d.parent / "outcomes" / "outcome_summary.json"
        outcomes = json.loads(out_file.read_text()) if out_file.exists() else None
        learning = pd.read_csv(d / "learning.csv", dtype={"market": str}) if (d / "learning.csv").exists() else None
        track = json.loads((d / "track_record.json").read_text()) if (d / "track_record.json").exists() else None
        return cls(d, items, weeks, inputs, by_long, report, kb, outcomes=outcomes, learning=learning, track=track)

    # ------------------------------------------------------------ helpers
    @property
    def current_week(self) -> date:
        return to_date(self.report["current_week"])

    @property
    def policy(self) -> SimpleNamespace:
        return _box(self.report["policy_snapshot"])

    def has_item(self, key: str) -> bool:
        return bool((self.items["key"] == key).any())

    def resolve_key(self, text: str) -> str | None:
        """Accept 'D3230|1000054', '1000054' or '755124' (zero padding optional)."""
        t = str(text).strip()
        if self.has_item(t):
            return t
        tail = t.split("|")[-1].lstrip("0")
        hit = self.items[self.items["item"].str.lstrip("0") == tail]
        return str(hit["key"].iloc[0]) if len(hit) == 1 else None

    def add_note(self, key: str, severity: str, text: str, week: str | None = None, source: str = "agent") -> dict:
        n = {"key": key, "week": week or "", "severity": severity, "text": text, "source": source}
        self.notes.append(n)
        return n
