"""One weekly cycle: ingest -> validate -> join -> propose -> review -> write outputs -> ledger."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .adapters import check_decomposition, load_by_export, load_item_file
from .config import load_columns, load_events, load_policy, to_plain
from .engine import ItemResult, propose_item
from .ledger import append as ledger_append
from .ledger import load_agent_weeks
from .outputs import results_to_frames, write_planner_workbook
from .review import Finding, has_failures, review_results
from .util import IssueLog, add_weeks


@dataclass
class RunOutput:
    run_id: str
    current_week: date
    results: list[ItemResult]
    items_df: pd.DataFrame
    weeks_df: pd.DataFrame
    issues: IssueLog
    findings: list[Finding]
    out_dir: Path
    workbook: Path | None = None
    blocked: bool = False
    files: dict = field(default_factory=dict)
    policy: object = None
    input_paths: tuple = (None, None)
    fa: pd.DataFrame | None = None
    by_items: dict = field(default_factory=dict)
    items_in: pd.DataFrame | None = None
    db: object = None                       # TrackDB (SQL track record) or None
    learnings: pd.DataFrame | None = None   # the segment factors the learning loop applied this week


def run_cycle(item_path, by_path, out_dir="outputs", config_dir=None, policy_overrides=None,
              run_date: date | None = None, on_hand_column: str | None = None, ledger_path=None,
              snapshot_dir="data/raw", write: bool = True, db=None) -> RunOutput:
    """Two inputs: the combined clean item-level file and the Blue Yonder export."""
    policy = load_policy(config_dir, policy_overrides)
    columns = load_columns(config_dir)
    events = load_events(config_dir)
    issues = IssueLog()

    items, cw, iss = load_item_file(item_path, columns, run_date, on_hand_column)
    issues.extend(iss)
    by_items, iss = load_by_export(by_path, columns, policy.output.dmd_group)
    issues.extend(iss)
    fa = _period_accuracy(items)

    run_id = f"{cw:%Y%m%d}-{datetime.now():%H%M%S}"
    out = Path(out_dir) / f"{cw:%Y-%m-%d}"
    if items.empty or not by_items:
        return RunOutput(run_id, cw, [], pd.DataFrame(), pd.DataFrame(), issues, [], out, blocked=True)

    # ---- join coverage
    only_item = sorted(set(items["key"]) - set(by_items))
    only_by = sorted(set(by_items) - set(items["key"]))
    if only_item:
        issues.add("WARN", "join", f"items in the item file but not in the Blue Yonder export (skipped: NO_BY_EXPORT), e.g. {only_item[:3]}", len(only_item))
    if only_by:
        issues.add("INFO", "join", "items in the Blue Yonder export but not in the item file (ignored)", len(only_by))
    mk_item, mk_by = set(items["market"]), {b.market for b in by_items.values()}
    if mk_item - mk_by:
        issues.add("WARN", "market_match", f"markets in the item file with no matching Loc in the Blue Yonder export: "
                                           f"{sorted(mk_item - mk_by)[:10]}", len(mk_item - mk_by))
    if mk_by - mk_item:
        issues.add("INFO", "market_match", f"markets in the Blue Yonder export that are not in the item file: "
                                           f"{sorted(mk_by - mk_item)[:10]}", len(mk_by - mk_item))
    bad_decomp = [k for k, b in by_items.items() if check_decomposition(b, cw)]
    if bad_decomp:
        issues.add("WARN", "by_export", "Total != Base+T4+T5+T6+T7 on forecast weeks; check the export", len(bad_decomp))

    # ---- propose
    agent_weeks = load_agent_weeks(ledger_path)
    results = propose_all(items, by_items, cw, policy, events, agent_weeks)
    db = _open_db(db)
    learn_df = _learn(db, results, cw, policy, issues)
    findings = review_results(results, policy, cw)
    items_df, weeks_df = results_to_frames(results)
    ro = RunOutput(run_id, cw, results, items_df, weeks_df, issues, findings, out,
                   blocked=has_failures(findings), policy=policy, input_paths=(item_path, by_path),
                   fa=fa, by_items=by_items, items_in=items, db=db, learnings=learn_df)
    if write:
        write_run(ro, ledger_path, snapshot_dir)
    return ro


def track_summary(db) -> dict:
    """Compact track record for the agents and the briefing: overall, by cycle, by market, by category."""
    def recs(df, cols):
        if df is None or df.empty:
            return []
        keep = [c for c in cols if c in df.columns]
        return df[keep].round(4).to_dict("records")
    m = ["item_weeks", "items", "loaded", "wape_system", "wape_agent", "wape_final", "bias_system", "bias_agent",
         "bias_final", "gain_pts_agent", "gain_pts_final"]
    pats = ["proposed", "decided", "approved", "edited", "rejected", "approval_rate", "kept_share"]
    return {"counts": db.counts(),
            "overall": recs(db.track_record(), m),
            "by_cycle": recs(db.track_record(["cycle_week"]), ["cycle_week"] + m),
            "by_market": recs(db.track_record(["market"]), ["market"] + m),
            "by_category": recs(db.track_record(["category"]), ["category"] + m),
            "decisions_by_market": recs(db.decision_patterns(["market"]), ["market"] + pats),
            "decisions_by_category": recs(db.decision_patterns(["category"]), ["category"] + pats),
            "system_bias_by_category": recs(db.system_bias(["category"]), ["category", "item_weeks", "bias", "wape",
                                                                           "over_weeks", "under_weeks"])}


def _open_db(db):
    if db is None or db is False:
        return None
    if isinstance(db, (str, Path)):
        from .db import TrackDB
        s = str(db)
        return TrackDB(s if "://" in s else f"sqlite:///{Path(s).resolve().as_posix()}")
    return db


SEG_ATTR = {"market": "market", "category": "pim_class"}


def _learn(db, results, cw: date, policy, issues: IssueLog) -> pd.DataFrame | None:
    """Weekly learning loop: scale this week's proposals by what planners and actuals said about each segment."""
    cfg = getattr(policy, "learning", None)
    if db is None or cfg is None or not getattr(cfg, "enabled", False):
        return None
    from .db import apply_learnings, compute_learnings, learnings_frame
    seg = [c for c in getattr(cfg, "segment", ["market", "category"]) if c in SEG_ATTR]
    cfg.segment = seg
    try:
        learnings = compute_learnings(db, cw, cfg)
    except Exception as e:                                   # the track record must never block a weekly run
        issues.add("WARN", "learning", f"could not read the track record: {type(e).__name__}: {e}")
        return None
    seg_of = lambda r: tuple(getattr(r, SEG_ATTR[c]) or "" for c in seg)
    n = apply_learnings(results, learnings, cfg, policy, seg_of)
    active = [l for l in learnings.values() if l.scale < 0.999 or l.downgrade]
    if active:
        issues.add("INFO", "learning", f"history adjusted {n} proposed item-weeks in {len(active)} segment(s) "
                                       f"({', '.join('/'.join(map(str, l.segment)) + f' x{l.scale:.2f}' for l in active[:4])})")
    return learnings_frame(learnings, seg)


def _propose_chunk(args) -> list[ItemResult]:
    rows, by_items, cw, policy, events, agent_weeks = args
    return [propose_item(row, by_items.get(row["key"]), cw, policy, events, agent_weeks) for row in rows]


def propose_all(items: pd.DataFrame, by_items: dict, cw: date, policy, events, agent_weeks) -> list[ItemResult]:
    """Run the engine for every item. Large portfolios (performance.parallel_min_items, default 5,000) are split by
    market across worker processes; results come back in the original order either way."""
    perf = getattr(policy, "performance", None)
    min_items = int(getattr(perf, "parallel_min_items", 5000) or 5000)
    workers = int(getattr(perf, "workers", 0) or 0) or max(1, (os.cpu_count() or 2) - 1)
    rows = [row for _, row in items.iterrows()]
    if len(rows) < min_items or workers <= 1:
        return [propose_item(r, by_items.get(r["key"]), cw, policy, events, agent_weeks) for r in rows]
    n_chunks = workers * 4
    size = max(1, -(-len(rows) // n_chunks))
    chunks = [rows[i:i + size] for i in range(0, len(rows), size)]
    jobs = [(c, {r["key"]: by_items.get(r["key"]) for r in c}, cw, policy, events,
             {kw for kw in agent_weeks if kw[0] in {r["key"] for r in c}}) for c in chunks]
    try:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_propose_chunk, jobs))
    except Exception:                                          # no multiprocessing here (some sandboxes): run in one process
        parts = [_propose_chunk(j) for j in jobs]
    return [r for part in parts for r in part]


def write_run(ro: RunOutput, ledger_path=None, snapshot_dir="data/raw") -> RunOutput:
    """Write the planner workbook, CSVs, run report and input snapshot for a computed run."""
    out, cw = ro.out_dir, ro.current_week
    out.mkdir(parents=True, exist_ok=True)
    _snapshot(*ro.input_paths, Path(snapshot_dir) / f"{cw:%Y-%m-%d}")
    if not ro.blocked:
        ro.workbook = write_planner_workbook(out / f"planner_review_{cw:%Y%m%d}.xlsx", ro.results, ro.items_df,
                                             ro.weeks_df, ro.findings, ro.issues, cw, ro.run_id, ro.fa,
                                             getattr(getattr(ro.policy, "performance", None), "workbook_max_rows", None))
        ro.files["workbook"] = ro.workbook
    ro.items_df.to_csv(out / "items.csv", index=False)
    ro.weeks_df.to_csv(out / "item_weeks.csv", index=False)
    _write_agent_context(out, ro.items_in, ro.by_items, ro.items_df, cw)
    _write_snapshot(out, ro.by_items, cw)
    (out / "run_report.json").write_text(json.dumps(_report(ro, ro.policy), indent=2, default=str))
    ro.files["report"] = out / "run_report.json"
    if ro.learnings is not None:
        ro.learnings.to_csv(out / "learning.csv", index=False)
    if ro.db is not None and not ro.blocked:
        try:
            cats = dict(zip(ro.items_df["key"], ro.items_df["pim_class"].fillna(""))) if len(ro.items_df) else {}
            abc = dict(zip(ro.items_in["key"], ro.items_in["abc"].fillna(""))) if ro.items_in is not None and "abc" in ro.items_in else {}
            ro.files["db"] = ro.db.record_run(cw, ro.run_id, ro.items_df, ro.weeks_df, ro.by_items, cats, abc)
            (out / "track_record.json").write_text(json.dumps(track_summary(ro.db), indent=1, default=str))
        except Exception as e:
            ro.issues.add("WARN", "track_record", f"could not write to the SQL track record: {type(e).__name__}: {e}")
    if ledger_path and not ro.blocked:
        ledger_append(ledger_path, [
            {"run_id": ro.run_id, "run_date": cw.isoformat(), "key": r.key, "week": w.week.isoformat(),
             "t7_value": w.proposed_t7, "status": "proposed"}
            for r in ro.results for w in r.changed_weeks])
    return ro


def _snapshot(item_path, by_path, dest: Path) -> None:
    """Keep an untouched copy of every input. Without weekly snapshots you cannot backtest later."""
    dest.mkdir(parents=True, exist_ok=True)
    for p in (item_path, by_path):
        if p is not None and not isinstance(p, pd.DataFrame) and Path(p).exists():
            target = dest / Path(p).name
            if not target.exists():
                shutil.copy2(p, target)


def _report(ro: RunOutput, policy) -> dict:
    df = ro.items_df
    return {
        "run_id": ro.run_id,
        "current_week": ro.current_week.isoformat(),
        "blocked_by_reviewer": ro.blocked,
        "counts": df["status"].value_counts().to_dict() if len(df) else {},
        "skip_reasons": df[df["status"] == "SKIPPED"]["skip_reason"].value_counts().to_dict() if len(df) else {},
        "findings": [vars(f) for f in ro.findings],
        "data_checks": ro.issues.as_lines(),
        "policy_snapshot": to_plain(policy),
    }


INPUT_COLS = ["key", "market", "item", "pim_class", "shelf_life", "lead_time_days",
              "order_cal", "abc", "event_1", "event_2", "event_3", "event_4", "school_code", "k12_flag",
              "on_hand", "on_order",
              "hist_5", "hist_4", "hist_3", "hist_2", "hist_1", "lag_5", "lag_4", "lag_3", "lag_2", "lag_1",
              ]


def _write_agent_context(out: Path, items: pd.DataFrame, by_items: dict, items_df: pd.DataFrame, cw: date,
                         back: int = 12, ahead: int = 8) -> None:
    """Flat files the agent layer and the web app read: item inputs, and the Blue Yonder series in long form
    (12 weeks of history + 8 of forecast, enough for charts and what-ifs; keeps the file small for big portfolios)."""
    items[[c for c in INPUT_COLS if c in items.columns]].to_csv(out / "item_inputs.csv", index=False)
    keep = set(items_df.loc[items_df["status"] != "SKIPPED", "key"]) if len(items_df) else set()
    lo, hi = add_weeks(cw, -back), add_weeks(cw, ahead)
    meas = ["total", "base", "t7", "t6", "t5", "t4", "ly"]
    wide = _stack(by_items, sorted(keep), meas, lo, hi)
    if len(wide):
        long = wide.melt(id_vars=["key", "week"], var_name="measure", value_name="value").dropna(subset=["value"])
        long = long.sort_values(["key", "week"], kind="stable")
        long.to_csv(out / "by_long.csv", index=False)
    else:
        pd.DataFrame(columns=["key", "week", "measure", "value"]).to_csv(out / "by_long.csv", index=False)


def _stack(by_items: dict, keys, cols: list[str], lo: date, hi: date) -> pd.DataFrame:
    """Wide frame (key, week, *cols) for many items at once, built from numpy blocks (fast for 100k+ items)."""
    blocks, kk, ww = [], [], []
    for key in keys:
        b = by_items.get(key)
        if b is None:
            continue
        d = b.data
        idx = np.array(d.index, dtype=object)
        m = np.array([(w >= lo) and (w <= hi) for w in idx]) if len(idx) else np.zeros(0, bool)
        if not m.any():
            continue
        pos = [d.columns.get_loc(c) for c in cols]
        blocks.append(d.to_numpy(dtype=float)[m][:, pos])
        kk.extend([key] * int(m.sum()))
        ww.extend(idx[m])
    if not blocks:
        return pd.DataFrame(columns=["key", "week", *cols])
    out = pd.DataFrame(np.vstack(blocks), columns=cols)
    out.insert(0, "week", ww)
    out.insert(0, "key", kk)
    return out


def _write_snapshot(out: Path, by_items: dict, cw: date, back: int = 8, ahead: int = 8) -> None:
    """Compact forecast snapshot for ALL items: Total / Base / Type 7 for the weeks around this cycle.

    The outcome tracker reads these. History weeks (< cycle week) give actuals; forecast weeks give what
    was in force. A later cycle's snapshot is where this cycle's forecast weeks first show up as actuals.
    """
    lo, hi = add_weeks(cw, -back), add_weeks(cw, ahead)
    snap = _stack(by_items, list(by_items), ["total", "base", "t7"], lo, hi)
    snap = snap[snap[["total", "base", "t7"]].notna().any(axis=1)]
    snap.to_csv(out / "by_snapshot.csv", index=False)


def _period_accuracy(items: pd.DataFrame) -> pd.DataFrame | None:
    """Period FA and bias for the planner view, derived from the three accuracy columns in the item file."""
    need = {"period_forecast", "period_sales", "period_abs_error"}
    if items.empty or not need <= set(items.columns):
        return None
    sales = items["period_sales"].where(items["period_sales"] > 0)
    return pd.DataFrame({"key": items["key"], "fa": 1 - items["period_abs_error"] / sales,
                         "bias": (items["period_forecast"] - items["period_sales"]) / sales}).dropna()
