"""Logic behind the local web app, kept apart from the Streamlit UI so it can be tested without a browser.

Weekly flow:  upload item level data + Blue Yonder export -> run agent -> review/decide on screen -> final files.

Everything lives in one workspace folder:
  inputs/<timestamp>/        what was uploaded, plus the cleaned item level file
  outputs/<week>/            the run (proposals, Excel workbook, agent notes, decisions.json, final/)
  outputs/outcomes/          the track record
  ledger/overrides_ledger.csv  every proposal and decision (read by next week's run)
  data/raw/<week>/           untouched copy of the two inputs
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import ledger as ledger_mod
from .adapters import load_by_export, load_item_file, prepare_item_file, write_clean_file
from .adapters.item_file import read_table
from .agent.context import RunContext
from .agent.orchestrator import run_agent_cycle
from .config import load_columns, load_policy
from .export_writer import write_full_export
from .outputs import build_upload
from .util import IssueLog, to_date, week_start

CYCLE_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HEAD = PatternFill("solid", start_color="1F3864")
INPUT = PatternFill("solid", start_color="FFF2CC")
FONT = "Arial"
_F10 = Font(name=FONT, size=10)
DECISION_LABELS = {"approve": "Approve", "reject": "Reject", "edit": "Edit"}
LABEL_TO_DECISION = {v: k for k, v in DECISION_LABELS.items()}


class InputError(Exception):
    """The uploaded files cannot be used. `messages` explains why, in plain words."""

    def __init__(self, messages: list[str]):
        super().__init__("; ".join(messages))
        self.messages = messages


# ====================================================================== workspace
@dataclass
class Workspace:
    root: Path

    @property
    def inputs(self) -> Path: return self.root / "inputs"
    @property
    def outputs(self) -> Path: return self.root / "outputs"
    @property
    def ledger(self) -> Path: return self.root / "ledger" / "overrides_ledger.csv"
    @property
    def snapshots(self) -> Path: return self.root / "data" / "raw"

    def db(self):
        """The SQL track record (SQLite file in the workspace, or OVERRIDE_AGENT_DB_URL). None if it cannot be opened;
        the reason is in db_error. The weekly run never fails because of the database."""
        if not hasattr(self, "_db"):
            try:
                from .db import TrackDB
                db, err = TrackDB.for_workspace(self.root), None
            except ImportError as e:
                db, err = None, f"sqlalchemy is not installed ({e}). Run: pip install -r requirements.txt"
            except Exception as e:
                db, err = None, f"could not open the database: {type(e).__name__}: {e}"
            object.__setattr__(self, "_db", db)
            object.__setattr__(self, "db_error", err)
        return self._db


def open_workspace(root: str | Path | None = None) -> Workspace:
    root = Path(root or os.environ.get("OVERRIDE_AGENT_WORKSPACE") or "app_workspace").expanduser().resolve()
    ws = Workspace(root)
    for d in (ws.inputs, ws.outputs, ws.ledger.parent, ws.snapshots):
        d.mkdir(parents=True, exist_ok=True)
    return ws


def list_runs(ws: Workspace) -> list[tuple[date, Path]]:
    runs = [(date.fromisoformat(d.name), d) for d in ws.outputs.iterdir()
            if d.is_dir() and CYCLE_DIR.match(d.name) and (d / "run_report.json").exists()]
    return sorted(runs, reverse=True)


# ====================================================================== the two uploads
@dataclass
class MasterResult:
    clean: pd.DataFrame | None
    issues: IssueLog
    kind: str                        # clean | converted | invalid
    notes: list[str] = field(default_factory=list)


def load_master(path: str | Path | pd.DataFrame, on_hand_column: str | None = None,
                config_dir=None) -> MasterResult:
    """Item level data = the item-level file with the forecast-accuracy columns combined into it.

    Accepts the clean layout (lowercase headers, e.g. `salesthreeweeksago`, `onhand`) as is. If the sheet still has
    the original export headers (`Lead Tm Dys`, `3 Wk Ago Base Hist`, `FORECAST`, ...) it is converted automatically.
    """
    cols = load_columns(config_dir)
    raw = read_table(path) if not isinstance(path, pd.DataFrame) else path.copy()
    need = cols["item_file"]["required"]
    headers = {re.sub(r"\s+", " ", str(h)).strip().lower() for h in raw.columns}
    clean_missing = [c for c, aliases in need.items() if not any(a.lower() in headers for a in aliases)]

    if not clean_missing:
        _, _, iss = load_item_file(raw, cols, on_hand_column=on_hand_column)
        notes = ["Item level data is in the clean layout: used as is."]
        if any("no 'onhand'" in str(i) for i in iss.issues):
            notes.append("There is no 'onhand' column, so spoilage and stock-out risk will be skipped.")
        return MasterResult(raw, iss, "clean", notes)

    clean, iss, info = prepare_item_file(raw, None, cols, on_hand_column)
    if iss.has_errors:
        return MasterResult(None, iss, "invalid",
                            ["Your item level data is missing columns the agent needs: " + "; ".join(
                                str(i).split(": ", 1)[-1] for i in iss.issues if i.level == "ERROR")])
    notes = [f"Item level data had the original export headers: converted to {len(info['kept'])} clean columns "
             f"({len(info['dropped_raw_columns'])} unused columns dropped)."]
    if info["accuracy_columns"]:
        notes.append("Forecast-accuracy columns found in the item level data were kept for the Period FA / Bias view.")
    else:
        notes.append("No forecast-accuracy columns found in the item level data (Period FA / Bias will be blank). "
                     "Everything else works without them.")
    return MasterResult(clean, iss, "converted", notes)


def check_export(path: str | Path, config_dir=None) -> tuple[dict, IssueLog]:
    cols = load_columns(config_dir)
    items, iss = load_by_export(path, cols, load_policy(config_dir).output.dmd_group)
    info = {}
    if items:
        weeks = sorted({w for b in items.values() for w in b.data.index})
        info = {"items": len(items), "first_week": weeks[0], "last_week": weeks[-1]}
    return info, iss


def save_upload(ws: Workspace, name: str, data: bytes, folder: Path | None = None) -> Path:
    folder = folder or (ws.inputs / datetime.now().strftime("%Y%m%d-%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / re.sub(r"[^\w.\- ]", "_", Path(name).name)
    out.write_bytes(data)
    return out


# ====================================================================== decisions
def row_id(key: str, week) -> str:
    return f"{key}|{to_date(week).isoformat()}"


def split_row_id(rid: str) -> tuple[str, date]:
    key, wk = rid.rsplit("|", 1)
    return key, date.fromisoformat(wk)


class DecisionStore:
    """The planner's decisions for one run, saved to decisions.json after every change."""

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "decisions.json"
        self.data: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, rid: str) -> dict | None:
        return self.data.get(rid)

    def set(self, rid: str, decision: str, value: float | None = None) -> None:
        self.data[rid] = {"decision": decision, "value": None if value is None else round(float(value), 2)}

    def clear(self, rid: str) -> None:
        self.data.pop(rid, None)

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, separators=(",", ":")))   # compact: fine for 500k decisions
        tmp.replace(self.path)

    def counts(self) -> dict:
        c = {"approve": 0, "edit": 0, "reject": 0, "edit_missing_value": 0}
        for d in self.data.values():
            c[d["decision"]] += 1
            if d["decision"] == "edit" and d["value"] is None:
                c["edit_missing_value"] += 1
        return c


# ====================================================================== a run, loaded for display
@dataclass
class RunView:
    run_dir: Path
    cycle: date
    items: pd.DataFrame
    weeks: pd.DataFrame
    report: dict
    review: dict
    dq: dict
    explanations: dict
    notes: list[dict]
    briefing: str
    workbook: Path | None
    store: DecisionStore
    outcomes: dict | None
    outcome_brief: str
    source_export: Path | None = None

    @property
    def proposals(self) -> pd.DataFrame:
        return proposals_frame(self)


def load_run(run_dir: str | Path) -> RunView:
    d = Path(run_dir)
    items = pd.read_csv(d / "items.csv", dtype={"item": str, "market": str})
    weeks = pd.read_csv(d / "item_weeks.csv", dtype={"item": str, "market": str})
    weeks["week"] = pd.to_datetime(weeks["week"]).dt.date
    agent = d / "agent"
    rev = json.loads((agent / "agent_review.json").read_text()) if (agent / "agent_review.json").exists() else {}
    notes = pd.read_csv(agent / "agent_notes.csv").fillna("").to_dict("records") if (agent / "agent_notes.csv").exists() else []
    out_dir = d.parent / "outcomes"
    outcomes = json.loads((out_dir / "outcome_summary.json").read_text()) if (out_dir / "outcome_summary.json").exists() else None
    brief = (out_dir / "outcome_brief.md").read_text() if (out_dir / "outcome_brief.md").exists() else ""
    wb = next(d.glob("planner_review_*.xlsx"), None)
    src_json = d / "source" / "source.json"
    source = d / "source" / json.loads(src_json.read_text())["export"] if src_json.exists() else None
    return RunView(
        d, date.fromisoformat(d.name), items, weeks, json.loads((d / "run_report.json").read_text()),
        rev.get("review", {}), rev.get("data_quality", {}), rev.get("explanations", {}), notes,
        (agent / "briefing.md").read_text() if (agent / "briefing.md").exists() else "", wb,
        DecisionStore(d), outcomes, brief, source if source and source.exists() else None)


def proposals_frame(view: RunView) -> pd.DataFrame:
    """One row per item-week to decide: every week the engine wants to change, plus any other forecast week where the
    planner typed a Type 7 of their own (reason MANUAL). Everything a planner needs is on one line."""
    if view.weeks.empty:
        return pd.DataFrame(columns=["row_id"])
    allw = view.weeks.copy()
    allw["row_id"] = [row_id(k, wk) for k, wk in zip(allw["key"], allw["week"])]
    manual = allw["row_id"].isin(set(view.store.data)) & ~allw["changed"].astype(bool)
    w = allw[allw["changed"].astype(bool) | manual].copy()
    if w.empty:
        return pd.DataFrame(columns=["row_id"])
    w["manual"] = manual[w.index].to_numpy()
    w.loc[w["manual"], "reasons"] = "MANUAL"
    it = view.items.set_index("key")
    w["pim_class"] = w["key"].map(it["pim_class"])
    for c in ("spoil_risk", "service_risk", "cover_days", "on_hand", "shelf_life", "abc"):
        w[c] = w["key"].map(it[c]) if c in it.columns else None
    w["explanation"] = w["key"].map(view.explanations).fillna("")
    notes: dict[tuple[str, str], list[str]] = {}
    for n in view.notes:
        notes.setdefault((n["key"], str(n.get("week") or "")), []).append(f"[{n['severity']}] {n['text']}")
    w["agent_flag"] = [" | ".join(notes.get((k, ""), []) + notes.get((k, wk.isoformat()), []))
                       for k, wk in zip(w["key"], w["week"])] if notes else ""
    w["reasons"] = w["reasons"].fillna("")
    w["events"] = w["events"].fillna("")
    order = {"HIGH": 0, "MED": 1, "LOW": 2}
    w["_c"], w["_a"] = w["confidence"].map(order), (w["proposed_t7"] - w["existing_t7"]).abs().groupby(w["key"]).transform("sum")
    w = w.sort_values(["_c", "_a", "key", "week"], ascending=[True, False, True, True]).drop(columns=["_c", "_a"])
    return w.reset_index(drop=True)


def decisions_frame(prop: pd.DataFrame, store: DecisionStore) -> pd.DataFrame:
    """The proposals table with the planner's decision columns filled from the store (vectorised: fine for 500k rows)."""
    df = prop.copy()
    if df.empty:
        for c in ("decision", "edited_t7", "final_t7", "new_total"):
            df[c] = pd.Series(dtype=object if c == "decision" else float)
        return df
    data = store.data
    dec_code = df["row_id"].map(lambda r: (data.get(r) or {}).get("decision", ""))
    val = df["row_id"].map(lambda r: (data.get(r) or {}).get("value"))
    df["decision"] = dec_code.map(lambda d: DECISION_LABELS.get(d, ""))
    df["edited_t7"] = pd.to_numeric(val.where(dec_code == "edit"), errors="coerce")
    prop_t7 = df["proposed_t7"].astype(float)
    df["final_t7"] = prop_t7.where(df["decision"] == "Approve", df["edited_t7"].where(df["decision"] == "Edit"))
    df["new_total"] = df["current_total"] - df["existing_t7"] + df["final_t7"]
    return df


def final_t7(proposed: float, decision: str, edited) -> float:
    if decision == "Approve":
        return float(proposed)
    if decision == "Edit" and edited == edited and edited is not None:
        return float(edited)
    return float("nan")


def apply_editor(store: DecisionStore, shown: pd.DataFrame, edited: pd.DataFrame) -> int:
    """Save whatever changed in the on-screen table. `shown` and `edited` share the row_id index."""
    changed = 0
    for rid in edited.index:
        label = edited.at[rid, "decision"]
        label = "" if (label is None or label != label) else str(label)
        value = edited.at[rid, "edited_t7"]
        value = None if (value is None or value != value) else round(float(value), 2)
        proposed = round(float(shown.at[rid, "proposed_t7"]), 2)
        if value is not None and value != proposed and label in ("", "Approve", "Edit"):
            label = "Edit"                                         # typing a value means "I want this number"
        if label == "Edit" and value is not None and value == proposed:
            label = "Approve"
        new = None if label == "" else {"decision": LABEL_TO_DECISION[label], "value": value if label == "Edit" else None}
        old = store.get(rid)
        old_cmp = None if old is None else {"decision": old["decision"], "value": old["value"] if old["decision"] == "edit" else None}
        if new != old_cmp:
            changed += 1
            store.clear(rid) if new is None else store.set(rid, new["decision"], new["value"])
    if changed:
        store.save()
    return changed


# ---------------------------------------------------------------------- per item-week editing (Approve / Reject + Type 7)
REVIEW_OPTIONS = ["Approve", "Reject"]


def _blank(x) -> bool:
    try:
        return x is None or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def _lab(x) -> str:
    return "" if _blank(x) else str(x)


def cell_state(store: DecisionStore, rid: str, proposed: float) -> tuple[str, float]:
    """What the screen shows for one item-week: (Approve | Reject | '', Type 7 value)."""
    d = store.get(rid)
    if not d:
        return "", round(float(proposed), 2)
    if d["decision"] == "reject":
        return "Reject", round(float(proposed), 2)
    if d["decision"] == "edit" and d["value"] is not None:
        return "Approve", float(d["value"])
    return "Approve", round(float(proposed), 2)


def set_cell(store: DecisionStore, rid: str, label, value, proposed: float, existing: float = 0.0,
             agent_row: bool = True) -> bool:
    """Apply one on-screen change. Rules:
       * Reject                         -> rejected (the Type 7 value is ignored)
       * Approve, value == proposal     -> approved
       * Approve or blank, value typed  -> edited to that value (typing a number means "use my number")
       * blank, value == proposal       -> undecided
    Weeks the agent did not propose (agent_row=False) only get a decision when a different number is typed.
    Returns True when the stored decision changed."""
    label = _lab(label)
    value = None if _blank(value) else round(float(value), 2)
    base = round(float(proposed if agent_row else existing), 2)
    if label == "Reject":
        new = {"decision": "reject", "value": None}
    elif value is not None and abs(value - base) > 0.004:
        new = {"decision": "edit", "value": value}
    elif label == "Approve" and agent_row:
        new = {"decision": "approve", "value": None}
    else:
        new = None
    old = store.get(rid)
    old_cmp = None if old is None else {"decision": old["decision"], "value": old["value"] if old["decision"] == "edit" else None}
    if new == old_cmp:
        return False
    store.clear(rid) if new is None else store.set(rid, new["decision"], new["value"])
    return True


def apply_review_table(store: DecisionStore, shown: pd.DataFrame, edited: pd.DataFrame) -> int:
    """The one-row-per-item-week table. `shown` (row_id index) has proposed_t7/existing_t7; `edited` has decision and type7."""
    n = 0
    for rid in edited.index:
        agent_row = not bool(shown.at[rid, "manual"]) if "manual" in shown.columns and not _blank(shown.at[rid, "manual"]) else True
        n += set_cell(store, rid, edited.at[rid, "decision"], edited.at[rid, "type7"], shown.at[rid, "proposed_t7"],
                      shown.at[rid, "existing_t7"], agent_row)
    if n:
        store.save()
    return n


def week_grid(view: RunView, keys=None) -> tuple[pd.DataFrame, list[int]]:
    """One row per item, the forecast weeks side by side (Week 1 .. Week 4), each with its own Type 7 and decision.

    Columns per week k: wk{k}_date, wk{k}_fcst, wk{k}_prop, wk{k}_t7 (editable), wk{k}_dec (editable), wk{k}_new.
    Every forecast week of the item is there, also weeks the agent left alone (their Type 7 can still be typed in).
    """
    w = view.weeks
    if w.empty:
        return pd.DataFrame(), []
    if keys is not None:
        w = w[w["key"].isin(set(keys))]
    offsets = sorted(int(o) for o in w["offset"].dropna().unique())
    it = view.items.set_index("key")
    rows = []
    for key, g in w.groupby("key", sort=False):
        r = {"key": key, "item": g["item"].iat[0], "desc": g["desc"].iat[0], "market": g["market"].iat[0],
             "category": it.at[key, "pim_class"] if key in it.index else "", "confidence": g["confidence"].iat[0]}
        for rec in g.itertuples(index=False):
            k = int(rec.offset)
            rid = row_id(key, rec.week)
            agent = bool(rec.changed)
            dec, t7 = cell_state(view.store, rid, rec.proposed_t7 if agent else rec.existing_t7)
            stat = ("Approved" if dec == "Approve" else "Rejected" if dec == "Reject" else
                    ("To review" if agent else ""))
            r.update({f"wk{k}_status": stat,
                      f"wk{k}_why": short_reason(rec._asdict()) if agent else
                      ("planner's Type 7" if str(getattr(rec, "skipped", "") or "") == "PLANNER_T7" else "no change"),
                      f"wk{k}_reason": week_reason(rec._asdict()) if agent else "",
                      f"wk{k}_date": rec.week, f"wk{k}_fcst": round(float(rec.current_total), 2),
                      f"wk{k}_prop": round(float(rec.proposed_t7), 2) if agent else None,
                      f"wk{k}_t7": t7, f"wk{k}_dec": dec or None, f"wk{k}_agent": agent,
                      f"wk{k}_exist": round(float(rec.existing_t7), 2),
                      f"wk{k}_new": None if dec == "Reject" or (not agent and not dec) and abs(t7 - rec.existing_t7) < 0.005
                      else round(float(rec.current_total - rec.existing_t7 + t7), 2)})
        rows.append(r)
    out = pd.DataFrame(rows)
    for k in offsets:                                   # decision columns must stay text, even when nothing is decided yet
        if f"wk{k}_dec" in out.columns:
            out[f"wk{k}_dec"] = out[f"wk{k}_dec"].astype("string")
    return out, offsets


def apply_week_grid(store: DecisionStore, before: pd.DataFrame, after: pd.DataFrame, offsets: list[int]) -> int:
    """Save what changed in the item x week grid. Both frames are indexed by key."""
    n = 0
    for key in after.index:
        for k in offsets:
            if f"wk{k}_date" not in before.columns or _blank(before.at[key, f"wk{k}_date"]):
                continue
            d0, v0 = before.at[key, f"wk{k}_dec"], before.at[key, f"wk{k}_t7"]
            d1, v1 = after.at[key, f"wk{k}_dec"], after.at[key, f"wk{k}_t7"]
            same = _lab(d0) == _lab(d1) and ((_blank(v0) and _blank(v1)) or (not _blank(v0) and not _blank(v1) and abs(float(v0) - float(v1)) < 0.005))
            if same:
                continue
            agent = bool(before.at[key, f"wk{k}_agent"])
            proposed = before.at[key, f"wk{k}_prop"] if agent else before.at[key, f"wk{k}_exist"]
            rid = row_id(key, before.at[key, f"wk{k}_date"])
            n += set_cell(store, rid, d1, v1, proposed, before.at[key, f"wk{k}_exist"], agent)
    if n:
        store.save()
    return n


def bulk_set(store: DecisionStore, row_ids, decision: str | None) -> int:
    n = 0
    for rid in row_ids:
        if decision is None:
            if store.get(rid):
                n += 1
            store.clear(rid)
        else:
            store.set(rid, decision)
            n += 1
    store.save()
    return n


def summarize_decisions(df: pd.DataFrame) -> dict:
    loaded = df[df["final_t7"].notna()]
    return {"rows": len(df), "approved": int((df["decision"] == "Approve").sum()),
            "edited": int((df["decision"] == "Edit").sum()), "rejected": int((df["decision"] == "Reject").sum()),
            "undecided": int((df["decision"] == "").sum()),
            "edit_needs_value": int(((df["decision"] == "Edit") & df["edited_t7"].isna()).sum()),
            "to_load": len(loaded), "net_cases": float((loaded["final_t7"] - loaded["existing_t7"]).sum()),
            "net_pct": float((loaded["final_t7"] - loaded["existing_t7"]).sum() / loaded["current_total"].sum())
            if len(loaded) and loaded["current_total"].sum() else 0.0}


# ====================================================================== ledger sync + final files
def sync_ledger(ws: Workspace, view: RunView) -> int:
    """Append only what changed since the last sync. A decision taken back is recorded as 'withdrawn'."""
    sync_path = view.run_dir / "ledger_synced.json"
    synced: dict[str, list] = json.loads(sync_path.read_text()) if sync_path.exists() else {}
    prop = proposals_frame(view).set_index("row_id") if len(view.weeks) else pd.DataFrame()
    want: dict[str, tuple[str, float]] = {}
    for rid, d in view.store.data.items():
        if rid not in prop.index:
            continue
        if d["decision"] == "edit":
            if d["value"] is None:
                continue                                           # not usable until a value is typed
            want[rid] = ("edited", float(d["value"]))
        elif d["decision"] == "approve":
            want[rid] = ("approved", float(prop.at[rid, "proposed_t7"]))
        else:
            want[rid] = ("rejected", float(prop.at[rid, "proposed_t7"]))
    rows = []
    stamp = f"app-{datetime.now():%Y%m%d-%H%M%S}"
    for rid, (st, v) in want.items():
        if synced.get(rid) != [st, v]:
            k, wk = split_row_id(rid)
            rows.append({"run_id": stamp, "run_date": view.cycle.isoformat(), "key": k, "week": wk.isoformat(),
                         "t7_value": v, "status": st})
            synced[rid] = [st, v]
    for rid in [r for r in synced if r not in want]:
        if synced[rid][0] != "withdrawn":
            k, wk = split_row_id(rid)
            rows.append({"run_id": stamp, "run_date": view.cycle.isoformat(), "key": k, "week": wk.isoformat(),
                         "t7_value": 0, "status": "withdrawn"})
            synced[rid] = ["withdrawn", 0.0]
    if rows:
        ledger_mod.append(ws.ledger, rows)
    sync_path.write_text(json.dumps(synced))
    return len(rows)


def decided_rows(view: RunView) -> pd.DataFrame:
    df = decisions_frame(view.proposals, view.store) if len(view.weeks) else pd.DataFrame()
    return df[df["decision"] != ""].copy() if len(df) else df


def upload_rows(view: RunView) -> pd.DataFrame:
    df = decided_rows(view)
    if df.empty:
        return pd.DataFrame(columns=["key", "loc", "dmdunit", "dmdgroup", "week", "t7_value"])
    df = df[df["final_t7"].notna()]
    return pd.DataFrame({"key": df["key"], "loc": df["loc_raw"], "dmdunit": df["dmdunit_raw"], "dmdgroup": df["dmdgroup"],
                         "week": df["week"], "t7_value": df["final_t7"].round(2)}).reset_index(drop=True)


def full_export_name(source: Path) -> str:
    ext = ".xlsx" if source.suffix.lower() in (".xls", ".xlsx", ".xlsm") else source.suffix.lower()
    return f"{source.stem}_with_type7{ext}"


def write_final_files(view: RunView, config_dir=None) -> dict:
    """The final files, rebuilt from the current decisions:
       full_export  : the uploaded forecast export, every item kept, only the Type 7 row changed  (the main file)
       final_excel  : decision log (Decisions / Summary / Upload sheets)
       upload_csv   : compact 'changes only' file (used by the command line)
    """
    pol = load_policy(config_dir).output
    out = view.run_dir / "final"
    out.mkdir(exist_ok=True)
    (out / "STALE").unlink(missing_ok=True)
    up = upload_rows(view)
    csv_path = build_upload(up, out / f"type7_upload_{view.cycle:%Y%m%d}.csv", pol.upload_format, pol.t7_measure_label)
    xlsx_path = out / f"type7_final_{view.cycle:%Y%m%d}.xlsx"
    xlsx_path.write_bytes(final_excel_bytes(view, up, pol.t7_measure_label))
    full, missing = None, []
    if view.source_export is not None:
        for old in out.glob("*_with_type7.*"):
            old.unlink()
        rep = write_full_export(view.source_export, up, out / full_export_name(view.source_export), pol.t7_measure_label,
                                getattr(pol, "total_measure_label", "Total History and Forecast"),
                                bool(getattr(pol, "recalc_total_in_export", True)))
        full, missing = rep.path, rep.missing
    return {"upload_csv": csv_path, "final_excel": xlsx_path, "full_export": full, "full_export_missing": missing}


BIG_LOG_ROWS = 5_000      # above this the decision log is streamed (values, no formulas): a click stays fast


def _final_excel_big(view: RunView, dec: pd.DataFrame, up: pd.DataFrame, measure_label: str) -> bytes:
    """Decision log for very large weeks: streamed, values instead of formulas (same sheets and columns)."""
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("Summary")
    s = summarize_decisions(dec) if len(dec) else {}
    ws.append([f"Type 7 decisions: week of {view.cycle:%Y-%m-%d}"])
    for k, v in (("Rows decided", s.get("rows", 0) - s.get("undecided", 0)), ("Approved", s.get("approved", 0)),
                 ("Edited", s.get("edited", 0)), ("Rejected", s.get("rejected", 0)), ("Rows to load into Blue Yonder", len(up)),
                 ("Net cases added or removed vs. today's forecast", round(s.get("net_cases", 0.0), 2))):
        ws.append([k, v])
    wd = wb.create_sheet("Decisions")
    wd.append(["Item", "Description", "Week (Sun)", "Current total", "Existing T7", "Proposed T7", "Decision", "Edited T7",
               "Final T7", "New total", "Change (cases)", "Confidence", "Reasons", "Key", "Loc", "DmdUnit", "DmdGroup"])
    for r in dec.itertuples(index=False):
        f = None if r.final_t7 != r.final_t7 else round(float(r.final_t7), 2)
        wd.append([r.item, r.desc, r.week, round(r.current_total, 2), round(r.existing_t7, 2), round(r.proposed_t7, 2), r.decision,
                   None if r.edited_t7 != r.edited_t7 else r.edited_t7, f,
                   None if f is None else round(r.current_total - r.existing_t7 + f, 2),
                   None if f is None else round(f - r.existing_t7, 2), r.confidence, r.reasons, r.key, r.loc_raw, r.dmdunit_raw, r.dmdgroup])
    wu = wb.create_sheet("Upload")
    weeks = sorted(up["week"].unique()) if len(up) else []
    wu.append(["Loc", "DmdUnit", "DmdGroup", "Time"] + [f"{d.month}/{d.day}/{d.year % 100:02d}" for d in weeks])
    for (loc, unit, grp), g in (up.groupby(["loc", "dmdunit", "dmdgroup"], sort=False) if len(up) else []):
        vals = dict(zip(g["week"], g["t7_value"]))
        wu.append([loc, unit, grp, measure_label] + [vals.get(w) for w in weeks])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def final_excel_bytes(view: RunView, up: pd.DataFrame, measure_label: str) -> bytes:
    dec_all = decided_rows(view)
    if len(dec_all) > BIG_LOG_ROWS:
        return _final_excel_big(view, dec_all, up, measure_label)
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    dec = decided_rows(view)
    wd = wb.create_sheet("Decisions")
    heads = ["Item", "Description", "Week (Sun)", "Current total", "Existing T7", "Proposed T7", "Decision", "Edited T7",
             "Final T7", "New total", "Change (cases)", "Confidence", "Reasons", "Key", "Loc", "DmdUnit", "DmdGroup"]
    for j, h in enumerate(heads, 1):
        c = wd.cell(row=1, column=j, value=h)
        c.font, c.fill = Font(name=FONT, bold=True, color="FFFFFF", size=10), HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for i, r in enumerate(dec.itertuples(index=False), 2):
        vals = [r.item, r.desc, r.week, round(r.current_total, 2), round(r.existing_t7, 2), round(r.proposed_t7, 2),
                r.decision, None if r.edited_t7 != r.edited_t7 else r.edited_t7]
        for j, v in enumerate(vals, 1):
            wd.cell(row=i, column=j, value=v)
        wd.cell(row=i, column=3).number_format = "mm/dd/yy"
        wd.cell(row=i, column=9, value=f'=IF(G{i}="Approve",F{i},IF(G{i}="Edit",H{i},""))')
        wd.cell(row=i, column=10, value=f'=IF(I{i}="","",D{i}-E{i}+I{i})')
        wd.cell(row=i, column=11, value=f'=IF(I{i}="","",I{i}-E{i})')
        for j, v in enumerate([r.confidence, r.reasons, r.key, r.loc_raw, r.dmdunit_raw, r.dmdgroup], 12):
            wd.cell(row=i, column=j, value=v)
        for j in (4, 5, 6, 8, 9, 10, 11):
            wd.cell(row=i, column=j).number_format = "#,##0.00;-#,##0.00;-"
    for row in wd.iter_rows(min_row=2, max_row=max(2, len(dec) + 1)):
        for c in row:
            c.font = _F10
    for col, w in zip("ABCDEFGHIJKLMNOPQ", [10, 34, 11, 12, 11, 12, 10, 11, 11, 12, 12, 11, 34, 16, 18, 30, 10]):
        wd.column_dimensions[col].width = w
    wd.freeze_panes = "D2"
    last = max(2, len(dec) + 1)

    wu = wb.create_sheet("Upload")
    heads_u = ["Loc", "DmdUnit", "DmdGroup", "Time"]
    weeks = sorted(up["week"].unique()) if len(up) else []
    lab = lambda d: f"{d.month}/{d.day}/{d.year % 100:02d}"
    for j, h in enumerate(heads_u + [lab(w) for w in weeks], 1):
        c = wu.cell(row=1, column=j, value=h)
        c.font, c.fill = Font(name=FONT, bold=True, color="FFFFFF", size=10), HEAD
    if len(up):
        for i, ((loc, unit, grp), g) in enumerate(up.groupby(["loc", "dmdunit", "dmdgroup"], sort=False), 2):
            for j, v in enumerate([loc, unit, grp, measure_label], 1):
                wu.cell(row=i, column=j, value=v).font = _F10
            for rec in g.itertuples(index=False):
                c = wu.cell(row=i, column=5 + weeks.index(rec.week), value=float(rec.t7_value))
                c.font, c.number_format = _F10, "0.00"
    wu.column_dimensions["B"].width, wu.column_dimensions["A"].width = 34, 22

    ws["A1"] = f"Type 7 decisions: week of {view.cycle:%Y-%m-%d}"
    ws["A1"].font = Font(name=FONT, bold=True, size=12)
    rng = lambda col: f"Decisions!${col}$2:${col}${last}"
    rows = [("Rows decided", f"=COUNTA({rng('G')})"), ("Approved", f'=COUNTIF({rng("G")},"Approve")'),
            ("Edited", f'=COUNTIF({rng("G")},"Edit")'), ("Rejected", f'=COUNTIF({rng("G")},"Reject")'),
            ("Rows to load into Blue Yonder", f'=COUNT({rng("I")})'),
            ("Net cases added or removed vs. today's forecast", f'=SUM({rng("K")})')]
    for i, (k, v) in enumerate(rows, 3):
        ws.cell(row=i, column=1, value=k).font = _F10
        c = ws.cell(row=i, column=2, value=v)
        c.font, c.number_format = _F10, "#,##0.0;-#,##0.0;-" if i == 8 else "#,##0"
    ws.cell(row=10, column=1, value="Load the CSV (or the Upload sheet) into Blue Yonder, then run next week: "
                                    "approved values are assumed to be live.").font = Font(name=FONT, italic=True, size=10)
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 52, 14
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def workbook_with_decisions(view: RunView) -> bytes | None:
    """The ready planner Excel file from the run, with the on-screen decisions written into its Decision columns."""
    if view.workbook is None or not Path(view.workbook).exists():
        return None
    wb = load_workbook(view.workbook)
    ws = wb["Proposals"]
    headers = [c.value for c in ws[1]]
    kc, wc = headers.index("Key") + 1, headers.index("Week (Sun)") + 1
    dc, ec = headers.index("Decision") + 1, headers.index("Edited T7") + 1
    for r in range(2, ws.max_row + 1):
        key, wk = ws.cell(row=r, column=kc).value, ws.cell(row=r, column=wc).value
        if key is None:
            continue
        d = view.store.get(row_id(key, wk))
        ws.cell(row=r, column=dc, value=DECISION_LABELS[d["decision"]] if d else None)
        ws.cell(row=r, column=ec, value=d["value"] if d and d["decision"] == "edit" else None)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ====================================================================== running the agent
@dataclass
class RunResult:
    cycle: date
    run_dir: Path
    stopped: bool
    dq: dict
    notes: list[str]
    carried_over: int = 0
    withdrawn: int = 0
    token_usage: dict = field(default_factory=dict)


def run_weekly(master_path: str | Path, export_path: str | Path, ws: Workspace, use_llm: bool = False,
               on_hand_column: str | None = None, run_date: date | None = None, progress: Callable[[str], None] | None = None,
               client="auto", config_dir=None) -> RunResult:
    _p = progress or (lambda m: None)
    _p("Checking the item level data")
    master = load_master(master_path, on_hand_column, config_dir)
    if master.kind == "invalid":
        raise InputError(master.notes)
    _p("Checking the Blue Yonder export")
    info, bissues = check_export(export_path, config_dir)
    if bissues.has_errors or not info:
        raise InputError(["The forecast export could not be read: " + "; ".join(str(i).split(": ", 1)[-1] for i in bissues.issues if i.level == "ERROR")])

    folder = Path(export_path).parent
    clean_path = write_clean_file(master.clean, folder / "item_level_clean.xlsx")
    if run_date is None and "datadate" in master.clean.columns and master.clean["datadate"].notna().any():
        run_date = to_date(pd.to_datetime(master.clean["datadate"]).max())
    cycle = week_start(run_date or date.today())

    # re-running the same week: keep the old run aside, carry over decisions whose proposal did not change
    old_dir = ws.outputs / cycle.isoformat()
    old_decisions, old_props = {}, {}
    if (old_dir / "run_report.json").exists():
        old_view = load_run(old_dir)
        old_decisions = dict(old_view.store.data)
        old_props = {r.row_id: float(r.proposed_t7) for r in old_view.proposals.itertuples()} if len(old_view.proposals) else {}
        shutil.move(str(old_dir), str(ws.outputs / f"{cycle.isoformat()}_prev_{datetime.now():%H%M%S}"))

    cyc = run_agent_cycle(clean_path, export_path, ws.outputs, config_dir, run_date, on_hand_column, ws.ledger,
                          ws.snapshots, client=client, offline=not use_llm, progress=_p, db=ws.db())
    notes = list(master.notes)
    if ws.db() is None:
        notes.append("The SQL track record was not updated: " + str(getattr(ws, "db_error", "")) +
                     " The run itself is fine. Check with: agent-demanding-planner db-check")
    if cyc.stopped:
        return RunResult(cycle, ws.outputs / cycle.isoformat(), True, cyc.dq, notes)

    run_dir = ws.outputs / cyc.run.current_week.isoformat()
    (run_dir / "source").mkdir(exist_ok=True)                    # the final file is a copy of THIS export with Type 7 changed
    shutil.copy(export_path, run_dir / "source" / Path(export_path).name)
    (run_dir / "source" / "source.json").write_text(json.dumps({"export": Path(export_path).name}))
    view = load_run(run_dir)
    carried = withdrawn = 0
    if old_decisions:
        new_props = {r.row_id: float(r.proposed_t7) for r in view.proposals.itertuples()} if len(view.proposals) else {}
        for rid, d in old_decisions.items():
            if rid in new_props and rid in old_props and abs(new_props[rid] - old_props[rid]) <= 0.01:
                view.store.data[rid] = d
                carried += 1
        view.store.save()
        # decisions on proposals that no longer exist must not stay live in the ledger
        sync_path = view.run_dir / "ledger_synced.json"
        sync_path.write_text(json.dumps({rid: _synced_state(d, old_props.get(rid, 0.0)) for rid, d in view.store.data.items()
                                         if _synced_state(d, 0.0)}))
        lost = [rid for rid in old_decisions if rid not in view.store.data]
        rows = [{"run_id": f"app-{datetime.now():%Y%m%d-%H%M%S}", "run_date": cycle.isoformat(), "key": split_row_id(r)[0],
                 "week": split_row_id(r)[1].isoformat(), "t7_value": 0, "status": "withdrawn"} for r in lost]
        if rows:
            ledger_mod.append(ws.ledger, rows)
            withdrawn = len(rows)
        notes.append(f"This week was run before: kept {carried} of your earlier decisions that are unchanged"
                     + (f"; {withdrawn} decisions on proposals that changed were withdrawn." if withdrawn else "."))
    sync_db(ws, view)
    write_final_files(view, config_dir)
    return RunResult(cycle, view.run_dir, False, cyc.dq, notes, carried, withdrawn, cyc.token_usage)


def _synced_state(d: dict, proposed: float) -> list | None:
    if d["decision"] == "edit":
        return None if d["value"] is None else ["edited", float(d["value"])]
    return ["approved" if d["decision"] == "approve" else "rejected", float(proposed)]


LIVE_FILES_MAX_ROWS = 5_000     # above this many decided rows the final files are built on request, not on every click


def final_files_stale(view: RunView) -> bool:
    return (view.run_dir / "final" / "STALE").exists()


def save_and_sync(ws: Workspace, view: RunView, config_dir=None, build_files: bool | None = None) -> dict:
    """Called after any change on screen: ledger and SQL track record are brought up to date at once; the final
    files too, unless the week is very large (then they are marked stale and built when you ask for them)."""
    n = sync_ledger(ws, view)
    db_rows = sync_db(ws, view)
    if build_files is None:
        build_files = len(view.store.data) <= LIVE_FILES_MAX_ROWS
    if build_files:
        files = write_final_files(view, config_dir)
    else:
        (view.run_dir / "final").mkdir(exist_ok=True)
        (view.run_dir / "final" / "STALE").write_text("decisions changed since the files were built")
        files = {"upload_csv": None, "final_excel": None, "full_export": None, "full_export_missing": [], "stale": True}
    return {"ledger_rows": n, "db_decisions": db_rows, **files}


def sync_db(ws: Workspace, view: RunView) -> int | None:
    try:
        return ws.db().sync_decisions(view.cycle, decided_rows(view), view.run_dir / "db_synced.json")
    except Exception:                                          # the database must never block saving a decision
        return None


def api_key_available() -> bool:
    """True when the chosen AI provider is fully configured (kept under this name for older callers)."""
    from .agent.llm import make_client
    from .config import load_agent_config
    return make_client(load_agent_config()) is not None


def item_series(view: RunView, key: str) -> pd.DataFrame:
    """Weekly history and forecast for one item, with the proposed new total, for the chart."""
    path = view.run_dir / "by_long.csv"
    if not path.exists():
        return pd.DataFrame()
    b = pd.read_csv(path)
    b = b[b["key"] == key]
    if b.empty:
        return pd.DataFrame()
    piv = b.pivot_table(index="week", columns="measure", values="value", aggfunc="first").sort_index()
    piv.index = pd.to_datetime(piv.index)
    out = pd.DataFrame(index=piv.index)
    out["Actual sales"] = piv["total"].where(piv.index < pd.Timestamp(view.cycle))
    out["Current forecast"] = piv["total"].where(piv.index >= pd.Timestamp(view.cycle))
    if "ly" in piv:
        out["Last year"] = piv["ly"]
    wk = view.weeks[(view.weeks["key"] == key) & (view.weeks["changed"])]
    if len(wk):
        out["With agent change"] = pd.Series({pd.Timestamp(w): v for w, v in zip(wk["week"], wk["new_total"])})
    return out.dropna(how="all")


# ====================================================================== analytics tab (pie charts)
DIRECTION_ORDER = ["Consistently under", "Consistently over", "Mixed", "Accurate"]


def analytics_frame(view: RunView, source: str = "run", db=None) -> pd.DataFrame:
    """Long frame, one row per item-week with sales and forecast, for the error / volume breakdowns.

    source='run' : this week's item file, the last 5 weeks (sales vs the forecast made for that week)
    source='db'  : every item-week in the SQL track record (forecast in force at each cycle vs the actual that came in)
    Columns: key, market, item, desc, category, abc, status, week, weeks_ago, sales, forecast, error, abs_error
    """
    it = view.items.set_index("key")
    inp_path = view.run_dir / "item_inputs.csv"
    inp = pd.read_csv(inp_path, dtype={"item": str, "market": str}).set_index("key") if inp_path.exists() else pd.DataFrame()
    abc = inp["abc"] if "abc" in inp.columns else pd.Series(dtype=object)
    if source == "db" and db is not None:
        df = db.query("""SELECT f.key, f.market, f.item, f.category, f.week, f.total AS forecast, a.actual AS sales
                         FROM forecasts f JOIN actuals a ON a.key = f.key AND a.week = f.week
                         WHERE f."offset" = 1""")
        if df.empty:
            return df
        df["week"] = pd.to_datetime(df["week"]).dt.date
        df["weeks_ago"] = [(view.cycle - w).days // 7 for w in df["week"]]
    else:
        if inp.empty:
            return pd.DataFrame()
        rows = []
        for k in range(1, 6):
            hc, lc = f"hist_{k}", f"lag_{k}"
            if hc not in inp.columns or lc not in inp.columns:
                continue
            part = pd.DataFrame({"key": inp.index, "sales": inp[hc].to_numpy(), "forecast": inp[lc].to_numpy()})
            part["weeks_ago"], part["week"] = k, view.cycle - pd.Timedelta(weeks=k).to_pytimedelta()
            rows.append(part)
        if not rows:
            return pd.DataFrame()
        df = pd.concat(rows, ignore_index=True)
        df["market"] = df["key"].map(inp["market"]) if "market" in inp.columns else df["key"].str.split("|").str[0]
        df["item"] = df["key"].str.split("|").str[-1]
        df["category"] = df["key"].map(it["pim_class"]) if "pim_class" in it.columns else ""
    df["desc"] = df["key"].map(it["desc"]) if "desc" in it.columns else ""
    df["category"] = df["category"].fillna("").replace("", "(none)")
    df["abc"] = df["key"].map(abc).fillna("") if len(abc) else ""
    df["status"] = df["key"].map(it["status"]).fillna("") if "status" in it.columns else ""
    df = df.dropna(subset=["sales", "forecast"])
    df["error"] = df["forecast"] - df["sales"]             # positive = over-forecast
    df["abs_error"] = df["error"].abs()
    return df.reset_index(drop=True)


def classify_direction(df: pd.DataFrame, min_share: float = 0.6, accurate_wape: float = 0.10) -> pd.DataFrame:
    """Per item over the weeks in `df`: consistently under / over (the same sign in at least `min_share` of its weeks),
    accurate (total |error| within `accurate_wape` of sales), else mixed."""
    if df.empty:
        return pd.DataFrame(columns=["key", "direction", "weeks", "over_weeks", "under_weeks", "wape", "net_error", "sales"])
    g = df.groupby("key")
    out = pd.DataFrame({"weeks": g.size(), "over_weeks": g["error"].apply(lambda e: int((e > 0).sum())),
                        "under_weeks": g["error"].apply(lambda e: int((e < 0).sum())),
                        "abs_error": g["abs_error"].sum(), "net_error": g["error"].sum(), "sales": g["sales"].sum()})
    out["wape"] = out["abs_error"] / out["sales"].where(out["sales"] > 0)
    need = (out["weeks"] * min_share).apply(lambda x: max(1, -(-x // 1)))
    acc = out["wape"].fillna(9) <= accurate_wape
    over = (out["over_weeks"] >= need) & ~acc
    under = (out["under_weeks"] >= need) & ~acc & ~over
    out["direction"] = "Mixed"
    out.loc[acc, "direction"] = "Accurate"
    out.loc[over, "direction"] = "Consistently over"
    out.loc[under, "direction"] = "Consistently under"
    return out.reset_index()


def pie_frame(df: pd.DataFrame, by: str, value: str | None = None, top_n: int = 7) -> pd.DataFrame:
    """label / value / share for a pie: the top `top_n` slices, the rest folded into 'Other'. value=None counts rows."""
    if df.empty:
        return pd.DataFrame(columns=["label", "value", "share"])
    s = df.groupby(by).size() if value is None else df.groupby(by)[value].sum()
    s = s[s > 0].sort_values(ascending=False)
    if len(s) > top_n:
        s = pd.concat([s.iloc[:top_n], pd.Series({"Other": s.iloc[top_n:].sum()})])
    out = s.rename("value").rename_axis("label").reset_index()
    out["label"] = out["label"].astype(str)
    out["share"] = out["value"] / out["value"].sum() if out["value"].sum() else 0.0
    return out


# ====================================================================== why this Type 7, status colours, what to look at first
REASON_TEXT = {
    "LEVEL_UP": "recent sales ran above the forecast",
    "LEVEL_DOWN": "recent sales ran below the forecast",
    "HOLIDAY_BLEND": "holiday / event week: pulled toward last year's pattern",
    "SEASONAL_BLEND": "last year this week was unusually high or low: pulled toward that",
    "RISK_SHAPED_HOLIDAY": "event change sized for stock risk",
    "SPOIL_BOOST": "cut harder because of spoilage risk",
    "SPOIL_DAMPED": "raise held back because of spoilage risk",
    "SVC_BOOST": "raised more because of stock-out risk",
    "SVC_DAMPED": "cut held back because of stock-out risk",
    "INSIDE_LEAD_TIME": "week starts inside the lead time (orders may already be placed)",
    "CLEAR_PRIOR": "removes the agent's own earlier Type 7",
    "CAPPED": "limited by the guardrail cap",
    "MANUAL": "typed by the planner",
}

STATUS_COLORS = {"Approved": ("#1e8e3e", "#e6f4ea"), "Rejected": ("#c5221f", "#fce8e6"), "To review": ("#b06000", "#fef0d9")}


def week_reason(row) -> str:
    """Plain-English reason for one proposed week: the change, why, and the numbers behind it."""
    g = (lambda k, d=None: row.get(k, d)) if isinstance(row, dict) else (lambda k, d=None: getattr(row, k, d))
    cur, ex, pr = float(g("current_total", 0) or 0), float(g("existing_t7", 0) or 0), float(g("proposed_t7", 0) or 0)
    move = pr - ex
    pct = move / cur if cur else 0.0
    parts = [f"Type 7 {pr:+.2f} moves the forecast {cur:.1f} -> {cur + move:.1f} ({pct:+.0%})."]
    codes = [c.strip() for c in str(g("reasons", "") or "").split(",") if c.strip()]
    why = []
    for c in codes:
        base, _, arg = c.partition(":")
        if base == "LEARNED":
            why.append(f"scaled {arg.lstrip('x')}x by the learning loop (how planners treated similar items)")
        elif base in REASON_TEXT:
            why.append(REASON_TEXT[base])
    if bool(g("capped", False)) and "CAPPED" not in codes:
        why.append(REASON_TEXT["CAPPED"])
    if why:
        parts.append("Why: " + "; ".join(dict.fromkeys(why)) + ".")
    ly, idx = g("ly_value"), g("seasonal_index")
    if ly is not None and ly == ly:
        parts.append(f"Last year this week sold {float(ly):.1f}" + (f" (index {float(idx):.2f}x)." if idx is not None and idx == idx else "."))
    ev = g("events")
    if ev and ev == ev:
        parts.append(f"Event: {ev}.")
    return " ".join(parts)


def short_reason(row) -> str:
    """A few words for the grid's 'why' column."""
    g = (lambda k, d=None: row.get(k, d)) if isinstance(row, dict) else (lambda k, d=None: getattr(row, k, d))
    short = {"LEVEL_UP": "sales above fcst", "LEVEL_DOWN": "sales below fcst", "HOLIDAY_BLEND": "holiday",
             "SEASONAL_BLEND": "seasonal", "SPOIL_BOOST": "spoilage risk", "SPOIL_DAMPED": "spoilage risk",
             "SVC_BOOST": "stock-out risk", "SVC_DAMPED": "stock-out risk", "INSIDE_LEAD_TIME": "in lead time",
             "MANUAL": "planner"}
    codes = [c.split(":")[0].strip() for c in str(g("reasons", "") or "").split(",") if c.strip()]
    words = list(dict.fromkeys(short[c] for c in codes if c in short))
    if any(c.startswith("LEARNED") for c in codes):
        words.append("learned")
    return ", ".join(words[:3])


def row_status(decision: str) -> str:
    return {"Approve": "Approved", "Edit": "Approved", "Reject": "Rejected"}.get(decision or "", "To review")


def item_status(df: pd.DataFrame) -> pd.Series:
    """Per item key: 'To review' while any of its proposed weeks is undecided, else 'Approved' if any week was
    approved or edited, else 'Rejected'."""
    if df.empty:
        return pd.Series(dtype=object)
    st_ = df["decision"].map(row_status)
    g = st_.groupby(df["key"])
    return g.apply(lambda s: "To review" if (s == "To review").any() else ("Approved" if (s == "Approved").any() else "Rejected"))


def priority_items(view: RunView, top: int = 30) -> pd.DataFrame:
    """The items to look at first, with the reasons. Scored from: the reviewer's own list, spoilage / stock-out risk,
    the size of the change, low confidence, reviewer and agent flags, event weeks, planner conflicts, guardrail caps."""
    prop = view.proposals
    if prop.empty:
        return pd.DataFrame(columns=["key", "item", "desc", "why", "score", "status"])
    df = decisions_frame(prop, view.store)
    it = view.items.set_index("key")
    agg = df.groupby("key").agg(item=("item", "first"), desc=("desc", "first"), market=("market", "first"),
                                weeks=("week", "nunique"), conf=("confidence", "first"),
                                move=("proposed_t7", "sum"), exist=("existing_t7", "sum"), fc=("current_total", "sum"),
                                events=("events", lambda s: ", ".join(sorted({x for x in s if x}))),
                                capped=("capped", "any") if "capped" in df.columns else ("week", lambda s: False))
    agg["move"] = agg["move"] - agg["exist"]
    agg["pct"] = agg["move"] / agg["fc"].where(agg["fc"] > 0)
    firsts = view.review.get("items_to_check_first", []) or []
    flagged = {n["key"] for n in view.notes if n.get("severity") in ("warn", "critical")}
    rows = []
    for key, r in agg.iterrows():
        score, why = 0.0, []
        sp = it.at[key, "spoil_risk"] if key in it.index else None
        sv = it.at[key, "service_risk"] if key in it.index else None
        if sp is not None and sp == sp and sp >= 0.5:
            score += 3 * float(sp)
            why.append(f"spoilage risk {float(sp):.2f}: stock outlasts shelf life")
        if sv is not None and sv == sv and sv >= 0.5:
            score += 3 * float(sv)
            why.append(f"stock-out risk {float(sv):.2f}: may run out before delivery")
        if r["pct"] == r["pct"] and abs(r["pct"]) >= 0.2:
            score += min(4, abs(float(r["pct"])) * 6)
            why.append(f"big change {r['move']:+.1f} cases ({r['fc']:.0f} -> {r['fc'] + r['move']:.0f}, {float(r['pct']):+.0%})")
        if r["conf"] == "LOW":
            score += 2
            why.append("low confidence")
        if key in flagged:
            score += 2.5
            why.append("flagged by the agent reviewer")
        if r["events"]:
            score += 1
            why.append(f"event week {r['events'].split('+')[0]}")
        flags = str(it.at[key, "flag_codes"]) if key in it.index and "flag_codes" in it.columns else ""
        if "PLANNER_T7_CONFLICT" in flags:
            score += 1.5
            why.append("planner Type 7 in some weeks")
        if bool(r["capped"]):
            score += 1
            why.append("hit the guardrail cap")
        if key in firsts:
            score += 5
            why.append("on the reviewer's check-first list")
        if not why:
            why.append(f"{r['move']:+.1f} cases over {int(r['weeks'])} week(s)")
        rows.append({"key": key, "item": r["item"], "desc": r["desc"], "market": r["market"], "confidence": r["conf"],
                     "change": round(float(r["move"]), 2), "why": "; ".join(why), "score": round(score, 2)})
    out = pd.DataFrame(rows)
    out["status"] = out["key"].map(item_status(df)).fillna("To review")
    return out.sort_values(["score", "key"], ascending=[False, True]).head(top).reset_index(drop=True)
