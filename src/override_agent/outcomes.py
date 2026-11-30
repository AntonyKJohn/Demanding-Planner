"""Weekly outcome tracking: did the overrides help?

Every cycle saves a snapshot of the Blue Yonder forecast. A week after a forecast week W has passed, a
later cycle's snapshot contains W's actual demand. This job joins the two and scores each actor against the
SAME counterfactual, the system forecast with no Type 7 (Type 7 is additive, so it is exactly Total - T7):

  system           Total - existing Type 7, as of the cycle that made the proposal
  agent_proposed   system + the agent's proposed Type 7          (valid in shadow mode: never loaded)
  agent_applied    system + the value a planner approved/edited  (what was actually loaded)
  planner          Total in force at week W, on weeks planners set a Type 7 themselves (ledger-excluded)

Each actor is scored on the rows where it ACTED. Agent and planner rows rarely overlap by design (the engine
leaves planner Type 7 weeks alone), so compare each one's gain over `system`, not the two against each other.

Headline: WAPE gain in percentage points = (sum|system err| - sum|arm err|) / sum(actual) x 100, with a
bootstrap 95% interval resampling ITEMS (a few items with many weeks must not look like many independent wins).

Proxies: shortfall = cases under-forecast (service); perishable excess = cases over-forecast on short-life
items (spoilage). Real fill rate and write-off data would be better: this file has neither.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .config import load_outcome_config
from .ledger import latest_decisions
from .util import to_date

FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="1F3864")
PASS_FILL = PatternFill("solid", start_color="E2EFDA")
FAIL_FILL = PatternFill("solid", start_color="FCE4D6")
WAIT_FILL = PatternFill("solid", start_color="FFF2CC")


@dataclass
class OutcomeResult:
    summary: dict
    agent_rows: pd.DataFrame
    planner_rows: pd.DataFrame
    brief: str
    files: dict = field(default_factory=dict)


# ====================================================================== loading
def discover_cycles(outputs_dir: str | Path) -> tuple[list[tuple[date, Path]], list[str]]:
    cycles, notes = [], []
    for d in sorted(Path(outputs_dir).iterdir()):
        if not (d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name)):
            continue
        if (d / "item_weeks.csv").exists() and (d / "by_snapshot.csv").exists():
            cycles.append((date.fromisoformat(d.name), d))
        elif (d / "item_weeks.csv").exists():
            notes.append(f"{d.name}: no by_snapshot.csv (run was made before outcome tracking existed); skipped")
    return cycles, notes


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date


def _load_snapshots(cycles: list[tuple[date, Path]]) -> pd.DataFrame:
    frames = []
    for c, d in cycles:
        s = pd.read_csv(d / "by_snapshot.csv")
        if len(s):
            s["week"] = _dates(s["week"])
            s["cycle"] = c
            frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["key", "week", "total", "base", "t7", "cycle"])


def _actuals_and_final(snaps: pd.DataFrame, measure: str) -> tuple[pd.Series, pd.DataFrame]:
    """actual[(key, week)] = first value reported once the week was history;
    final[(key, week)] = the forecast (and Type 7) in force in the last snapshot that still had it as forecast."""
    if snaps.empty:
        return pd.Series(dtype=float), pd.DataFrame(columns=["total", "base", "t7"])
    is_hist = snaps["week"] < snaps["cycle"]
    hist = snaps[is_hist & snaps[measure].notna()].sort_values("cycle").drop_duplicates(["key", "week"], keep="first")
    actual = hist.set_index(["key", "week"])[measure]
    fc = snaps[~is_hist].sort_values("cycle").drop_duplicates(["key", "week"], keep="last")
    final = fc.set_index(["key", "week"])[["total", "base", "t7"]]
    return actual, final


def _latest_item_info(cycles: list[tuple[date, Path]]) -> pd.DataFrame:
    info = {}
    for _, d in cycles:                               # later cycles overwrite earlier ones
        it = pd.read_csv(d / "items.csv", dtype={"item": str, "market": str})
        for r in it[["key", "pim_class", "shelf_life"]].itertuples(index=False):
            info[r.key] = (r.pim_class, r.shelf_life)
    return pd.DataFrame([(k, *v) for k, v in info.items()], columns=["key", "pim_class", "shelf_life"])


# ====================================================================== row tables
def build_agent_rows(cycles, ledger_path, actual: pd.Series, band_days: float) -> pd.DataFrame:
    frames = []
    for c, d in cycles:
        w = pd.read_csv(d / "item_weeks.csv", dtype={"item": str, "market": str})
        w["week"] = _dates(w["week"])
        w["cycle"] = c
        it = pd.read_csv(d / "items.csv", dtype={"item": str, "market": str})[["key", "pim_class", "shelf_life"]]
        frames.append(w.merge(it, on="key", how="left"))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[df["skipped"].isna()].copy()                              # planner-Type-7 weeks are not the agent's rows
    df["changed"] = df["changed"].astype(bool)

    dec = latest_decisions(ledger_path)
    drows = [{"cycle": c, "key": k, "week": w, "decision": st, "decision_value": v}
             for (c, k, w), (st, v) in dec.items() if st != "withdrawn"]       # a withdrawn decision counts as undecided
    ddf = pd.DataFrame(drows, columns=["cycle", "key", "week", "decision", "decision_value"])
    df = df.merge(ddf, on=["cycle", "key", "week"], how="left")
    df["decision"] = df["decision"].where(df["changed"])              # decisions only matter on changed rows

    df["f_system"] = df["current_total"] - df["existing_t7"]
    df["f_agent_proposed"] = df["f_system"] + df["proposed_t7"]
    applied = df["decision_value"].where(df["decision"].isin(["approved", "edited"]))
    df["agent_applied_t7"] = applied
    df["f_agent_applied"] = df["f_system"] + applied
    df["direction"] = np.where(df["proposed_t7"] - df["existing_t7"] >= 0, "up", "down")
    df["is_event"] = df["events"].notna() | df["reasons"].fillna("").str.contains("HOLIDAY|SEASONAL")
    df["perishable"] = df["shelf_life"] <= band_days
    df["lead_weeks"] = df["offset"]
    df = df.merge(actual.rename("actual").reset_index(), on=["key", "week"], how="left")
    return df


def build_planner_rows(final: pd.DataFrame, actual: pd.Series, ledger_path, item_info: pd.DataFrame) -> pd.DataFrame:
    """Weeks where a planner's Type 7 was in force (and the week was not an agent-applied one)."""
    if final.empty:
        return pd.DataFrame()
    live_any = {(k, w) for (c, k, w), (st, v) in latest_decisions(ledger_path).items()
                if st in ("approved", "edited")}
    f = final.reset_index()
    f = f[f["t7"].fillna(0).abs() > 1e-9]
    f = f[[(k, w) not in live_any for k, w in zip(f["key"], f["week"])]].copy()
    f["f_system"] = f["total"] - f["t7"]
    f["f_planner"] = f["total"]
    f = f.merge(actual.rename("actual").reset_index(), on=["key", "week"], how="inner")
    return f.merge(item_info, on="key", how="left")


# ====================================================================== metrics
def _bootstrap_gain(abs_s, abs_a, act, draws: int, seed: int) -> tuple[float, float]:
    n = len(act)
    rng = np.random.default_rng(seed)
    draws = draws if n <= 20000 else max(100, draws // 3)
    lo = hi = math.nan
    gains = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        a = act[idx].sum()
        gains[i] = (abs_s[idx].sum() - abs_a[idx].sum()) / a * 100 if a > 0 else math.nan
    gains = gains[~np.isnan(gains)]
    if len(gains):
        lo, hi = float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))
    return lo, hi


def arm_metrics(df: pd.DataFrame, f_arm: str, cfg: SimpleNamespace, ci: bool = True, perishable_col="perishable") -> dict | None:
    d = df.dropna(subset=["actual", "f_system", f_arm])
    if d.empty:
        return None
    a = d["actual"].to_numpy(float)
    es, ea = d["f_system"].to_numpy(float) - a, d[f_arm].to_numpy(float) - a
    act = float(a.sum())
    if act <= 0:
        return None
    abs_s, abs_a = np.abs(es), np.abs(ea)
    diff = abs_s - abs_a
    moved = diff != 0
    per = d[perishable_col].fillna(False).to_numpy(bool) if perishable_col in d else np.zeros(len(d), bool)
    m = {
        "rows": int(len(d)), "items": int(d["key"].nunique()), "actual_cases": act,
        "wape_system": float(abs_s.sum() / act), "wape_arm": float(abs_a.sum() / act),
        "wape_gain_pts": float(diff.sum() / act * 100),
        "bias_system": float(es.sum() / act), "bias_arm": float(ea.sum() / act),
        "abs_error_removed_cases": float(diff.sum()),
        "improved_share": float((diff[moved] > 0).mean()) if moved.any() else None,
        "worsened_share": float((diff[moved] < 0).mean()) if moved.any() else None,
        "shortfall_system": float(np.clip(-es, 0, None).sum()), "shortfall_arm": float(np.clip(-ea, 0, None).sum()),
        "perishable_rows": int(per.sum()),
        "excess_perishable_system": float(np.clip(es[per], 0, None).sum()),
        "excess_perishable_arm": float(np.clip(ea[per], 0, None).sum()),
        "ci_lo": None, "ci_hi": None,
    }
    if ci and m["items"] >= cfg.measure.min_items_for_ci:
        g = pd.DataFrame({"k": d["key"].to_numpy(), "s": abs_s, "a": abs_a, "x": a}).groupby("k").sum()
        lo, hi = _bootstrap_gain(g["s"].to_numpy(), g["a"].to_numpy(), g["x"].to_numpy(),
                                 cfg.measure.bootstrap_draws, cfg.measure.seed)
        m["ci_lo"], m["ci_hi"] = lo, hi
    return m


def _slim(m: dict | None) -> dict | None:
    if m is None:
        return None
    keep = ["rows", "items", "wape_gain_pts", "bias_system", "bias_arm", "improved_share", "ci_lo", "ci_hi"]
    return {k: m.get(k) for k in keep}


def breakdown(df: pd.DataFrame, col: str, f_arm: str, cfg: SimpleNamespace, ci: bool = False) -> list[dict]:
    out = []
    for g, part in df.groupby(col, dropna=False):
        m = arm_metrics(part, f_arm, cfg, ci=ci)
        if m:
            out.append({"group": None if (isinstance(g, float) and math.isnan(g)) else (g.item() if hasattr(g, "item") else g),
                        **_slim(m)})
    return out


def _reason_rows(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["reason"] = d["reasons"].fillna("").map(lambda s: sorted({re.sub(r":.*", "", t.strip()) for t in s.split(",") if t.strip()}) or ["(none)"])
    return d.explode("reason")


def segment_analysis(acted: pd.DataFrame, cfg: SimpleNamespace) -> tuple[list[dict], list[dict], list[dict]]:
    seg_cols = ["confidence", "direction", "is_event", "perishable"]
    segs = []
    for keys, part in acted.groupby(seg_cols, dropna=False):
        m = arm_metrics(part, "f_agent_proposed", cfg, ci=True)
        if not m:
            continue
        label = f"{keys[0]} | {keys[1]} | {'event' if keys[2] else 'non-event'} | {'perishable' if keys[3] else 'durable'}"
        segs.append({"segment": label, "is_event": bool(keys[2]), **_slim(m),
                     "bias_ok": abs(m["bias_arm"]) <= abs(m["bias_system"]) + 0.02})
    n_min = cfg.segments.min_items
    candidates = [s for s in segs if s["items"] >= n_min and s["ci_lo"] is not None and s["ci_lo"] > 0 and s["bias_ok"]
                  and not (cfg.segments.exclude_event_from_auto and s["is_event"])]
    tighten = [s for s in segs if s["items"] >= n_min and s["ci_hi"] is not None and s["ci_hi"] < 0]
    return segs, candidates, tighten


def acceptance(df: pd.DataFrame) -> dict:
    ch = df[df["changed"]]
    if ch.empty:
        return {"proposed_rows": 0, "decided_rows": 0, "note": "no proposals yet"}
    decided = ch[ch["decision"].notna()]
    out = {"proposed_rows": int(len(ch)), "decided_rows": int(len(decided)),
           "approved": int((decided["decision"] == "approved").sum()),
           "edited": int((decided["decision"] == "edited").sum()),
           "rejected": int((decided["decision"] == "rejected").sum()),
           "undecided": int(len(ch) - len(decided))}
    if out["decided_rows"] == 0:
        out["approval_rate"] = None
        out["note"] = "no planner decisions recorded (shadow mode, or build-upload not run)"
        return out
    out["approval_rate"] = (out["approved"] + out["edited"]) / out["decided_rows"]
    ed = decided[decided["decision"] == "edited"]
    if len(ed):
        pct = ((ed["decision_value"] - ed["proposed_t7"]).abs() / ed["proposed_t7"].abs().clip(lower=1e-9))
        out["median_edit_pct"] = float(pct.median())
    else:
        out["median_edit_pct"] = 0.0
    rows = []
    for col in ("confidence",):
        for g, p in decided.groupby(col):
            rows.append({"by": col, "group": g, "decided": int(len(p)),
                         "approval_rate": float(p["decision"].isin(["approved", "edited"]).mean())})
    rr = _reason_rows(decided)
    for g, p in rr.groupby("reason"):
        rows.append({"by": "reason", "group": g, "decided": int(len(p)),
                     "approval_rate": float(p["decision"].isin(["approved", "edited"]).mean())})
    out["breakdown"] = rows
    return out


# ====================================================================== readiness
STAGE_LABEL = {"shadow_to_approve": "shadow -> approve by exception", "approve_to_auto": "approve -> auto-apply low-risk"}


def _crit(name, status, value, threshold, detail=""):
    return {"criterion": name, "status": status, "value": value, "threshold": threshold, "detail": detail}


def readiness(summary: dict, cfg: SimpleNamespace) -> dict:
    out = {}
    for stage, spec in vars(cfg.readiness).items():
        arm = spec.arm
        m = (summary["arms"].get(arm) or {}).get("acted")
        cycles = len([c for c in summary["by_cycle"] if c["arm"] == arm and c["rows"] > 0])
        crit = []
        crit.append(_crit("cycles with actuals", "PASS" if cycles >= spec.min_cycles_with_actuals else "INSUFFICIENT",
                          cycles, spec.min_cycles_with_actuals))
        items = m["items"] if m else 0
        crit.append(_crit("items acted on", "PASS" if items >= spec.min_acted_items else "INSUFFICIENT",
                          items, spec.min_acted_items))
        if m and m["ci_lo"] is not None:
            if m["ci_lo"] > spec.require_gain_ci_lower_gt:
                st = "PASS"
            elif m["ci_hi"] < 0:
                st = "FAIL"
            else:
                st = "INSUFFICIENT"
            crit.append(_crit("WAPE gain, 95% interval lower bound (pts)", st, m["ci_lo"], spec.require_gain_ci_lower_gt,
                              f"gain {m['wape_gain_pts']:+.2f} pts, interval [{m['ci_lo']:+.2f}, {m['ci_hi']:+.2f}]"
                              + (" (cannot rule out zero)" if st == "INSUFFICIENT" else "")))
            crit.append(_crit("bias not worse", "PASS" if abs(m["bias_arm"]) <= abs(m["bias_system"]) + spec.max_bias_worsening else "FAIL",
                              abs(m["bias_arm"]), abs(m["bias_system"]) + spec.max_bias_worsening,
                              f"bias {m['bias_system']:+.1%} -> {m['bias_arm']:+.1%}"))
            sh_lim = m["shortfall_system"] * (1 + spec.max_shortfall_increase_pct)
            crit.append(_crit("shortfall (service proxy) not worse", "PASS" if m["shortfall_arm"] <= sh_lim + 1e-9 else "FAIL",
                              m["shortfall_arm"], sh_lim, f"{m['shortfall_system']:.0f} -> {m['shortfall_arm']:.0f} cases"))
            ex_lim = m["excess_perishable_system"] * (1 + spec.max_perishable_excess_increase_pct)
            crit.append(_crit("perishable excess (spoilage proxy) not worse",
                              "PASS" if m["excess_perishable_arm"] <= ex_lim + 1e-9 else "FAIL",
                              m["excess_perishable_arm"], ex_lim,
                              f"{m['excess_perishable_system']:.0f} -> {m['excess_perishable_arm']:.0f} cases"))
        else:
            crit.append(_crit("WAPE gain interval", "INSUFFICIENT", None, spec.require_gain_ci_lower_gt,
                              "not enough items with actuals for an interval"))
        if hasattr(spec, "min_approval_rate"):
            acc = summary["acceptance"]
            if acc.get("approval_rate") is None:
                crit.append(_crit("approval rate", "INSUFFICIENT", None, spec.min_approval_rate, "no planner decisions recorded"))
            else:
                crit.append(_crit("approval rate", "PASS" if acc["approval_rate"] >= spec.min_approval_rate else "FAIL",
                                  acc["approval_rate"], spec.min_approval_rate))
                crit.append(_crit("median edit size", "PASS" if acc["median_edit_pct"] <= spec.max_median_edit_pct else "FAIL",
                                  acc["median_edit_pct"], spec.max_median_edit_pct))
        statuses = {c["status"] for c in crit}
        out[stage] = {"arm": arm, "status": "NOT_READY" if "FAIL" in statuses else
                      "NOT_ENOUGH_DATA" if "INSUFFICIENT" in statuses else "READY", "criteria": crit}
    return out


# ====================================================================== main
def track_outcomes(outputs_dir: str | Path, ledger_path: str | Path | None = None, out_dir: str | Path | None = None,
                   config_dir=None, write: bool = True) -> OutcomeResult:
    cfg = load_outcome_config(config_dir)
    outputs_dir = Path(outputs_dir)
    out_dir = Path(out_dir) if out_dir else outputs_dir / "outcomes"
    cycles, notes = discover_cycles(outputs_dir)
    warnings = list(notes)
    summary: dict = {"cycles": [c.isoformat() for c, _ in cycles], "warnings": warnings, "arms": {}, "by_cycle": [],
                     "acceptance": {}, "segments": [], "auto_apply_candidates": [], "segments_to_tighten": [],
                     "readiness": {}, "breakdowns": {}, "planner_vs_system": None}
    if len(cycles) < 2:
        warnings.append("No outcomes yet: a forecast week's actual demand first appears in the NEXT cycle's export, "
                        "so at least 2 cycles are needed. Keep running weekly.")
        return _finish(summary, pd.DataFrame(), pd.DataFrame(), out_dir, write, cfg)

    snaps = _load_snapshots(cycles)
    measure = cfg.measure.actuals
    actual, final = _actuals_and_final(snaps, measure)
    summary["asof_cycle"] = cycles[-1][0].isoformat()
    agent = build_agent_rows(cycles, ledger_path, actual, cfg.measure.perishable_days)
    summary["acceptance"] = acceptance(agent) if len(agent) else {}
    scored = agent.dropna(subset=["actual"]) if len(agent) else agent
    pending = int(agent["actual"].isna().sum()) if len(agent) else 0
    summary["pending_rows_without_actuals"] = pending

    if len(scored):
        acted = scored[scored["changed"]]
        applied = scored[scored["agent_applied_t7"].notna() & scored["changed"]]
        summary["arms"]["agent_proposed"] = {
            "acted": arm_metrics(acted, "f_agent_proposed", cfg),
            "all_window_rows": arm_metrics(scored, "f_agent_proposed", cfg, ci=False)}
        summary["arms"]["agent_applied"] = {"acted": arm_metrics(applied, "f_agent_applied", cfg)}
        for arm, frame, col in (("agent_proposed", acted, "f_agent_proposed"), ("agent_applied", applied, "f_agent_applied")):
            for c, part in frame.groupby("cycle"):
                m = arm_metrics(part, col, cfg, ci=False)
                if m:
                    summary["by_cycle"].append({"arm": arm, "cycle": c.isoformat(), **_slim(m)})
        if len(acted):
            summary["breakdowns"] = {
                "by_lead_weeks": breakdown(acted, "lead_weeks", "f_agent_proposed", cfg),
                "by_confidence": breakdown(acted, "confidence", "f_agent_proposed", cfg),
                "by_direction": breakdown(acted, "direction", "f_agent_proposed", cfg),
                "by_event_week": breakdown(acted, "is_event", "f_agent_proposed", cfg),
                "by_perishable": breakdown(acted, "perishable", "f_agent_proposed", cfg),
                "by_reason": breakdown(_reason_rows(acted), "reason", "f_agent_proposed", cfg),
                "by_class": sorted(breakdown(acted, "pim_class", "f_agent_proposed", cfg), key=lambda r: -r["rows"])[:15]}
            summary["segments"], summary["auto_apply_candidates"], summary["segments_to_tighten"] = segment_analysis(acted, cfg)
        if len(applied):
            warnings.append("Some overrides were loaded into Blue Yonder, so they changed what was ordered. If an item ran short, "
                            "its recorded sales were capped by supply. Read the agent_applied results with that in mind.")
    else:
        warnings.append("Proposals exist but none has actual demand yet.")

    item_info = _latest_item_info(cycles)
    planner = build_planner_rows(final, actual, ledger_path, item_info)
    if len(planner):
        planner["perishable"] = planner["shelf_life"] <= cfg.measure.perishable_days
        summary["planner_vs_system"] = arm_metrics(planner, "f_planner", cfg)
    summary["readiness"] = readiness(summary, cfg)
    if len(cycles) < 4:
        warnings.append(f"Only {len(cycles)} cycles tracked. Treat every number as a first look.")
    warnings.append("Agent and planner are each scored against the system forecast on the rows where they acted; the engine skips "
                    "planner-Type-7 weeks, so the two sets are different rows. Do not subtract one gain from the other.")
    return _finish(summary, agent, planner, out_dir, write, cfg)


# ====================================================================== output
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _finish(summary, agent, planner, out_dir: Path, write: bool, cfg) -> OutcomeResult:
    summary = _clean(summary)
    brief = make_brief(summary)
    res = OutcomeResult(summary, agent, planner, brief)
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "outcome_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        (out_dir / "outcome_brief.md").write_text(brief)
        res.files = {"summary": out_dir / "outcome_summary.json", "brief": out_dir / "outcome_brief.md"}
        if len(agent):
            agent.to_csv(out_dir / "outcomes_agent_rows.csv", index=False)
            res.files["agent_rows"] = out_dir / "outcomes_agent_rows.csv"
        if len(planner):
            planner.to_csv(out_dir / "outcomes_planner_rows.csv", index=False)
        res.files["workbook"] = write_report(out_dir / "outcome_report.xlsx", summary)
    return res


def make_brief(s: dict) -> str:
    L = ["**Outcome tracking**" + (f" (through cycle {s['asof_cycle']})" if s.get("asof_cycle") else "")]
    am = (s["arms"].get("agent_proposed") or {}).get("acted")
    if not am:
        L += [""] + [f"- {w}" for w in s["warnings"][:3]]
        return "\n".join(L)

    def fmt(m, label):
        ci = f" (95% interval {m['ci_lo']:+.2f} to {m['ci_hi']:+.2f})" if m["ci_lo"] is not None else " (too few items for an interval)"
        return [f"- **{label}**: {m['rows']} item-weeks, {m['items']} items. WAPE {m['wape_system']:.1%} -> {m['wape_arm']:.1%}, "
                f"gain {m['wape_gain_pts']:+.2f} pts{ci}. Bias {m['bias_system']:+.1%} -> {m['bias_arm']:+.1%}. "
                f"Absolute error removed: {m['abs_error_removed_cases']:+,.0f} cases."]
    L += [""] + fmt(am, "Agent proposals, no override vs with override")
    ap = (s["arms"].get("agent_applied") or {}).get("acted")
    if ap:
        L += fmt(ap, "Agent overrides actually loaded")
    if s.get("planner_vs_system"):
        L += fmt(s["planner_vs_system"], "Planner Type 7s (different rows)")
    L += ["", f"- Service proxy (cases under-forecast): {am['shortfall_system']:,.0f} -> {am['shortfall_arm']:,.0f}. "
              f"Spoilage proxy (cases over-forecast, short-life items): {am['excess_perishable_system']:,.0f} -> {am['excess_perishable_arm']:,.0f}."]
    acc = s.get("acceptance") or {}
    if acc.get("approval_rate") is not None:
        L.append(f"- Planners approved or edited {acc['approval_rate']:.0%} of {acc['decided_rows']} decided proposals "
                 f"({acc['rejected']} rejected); median edit {acc['median_edit_pct']:.0%}.")
    elif acc.get("proposed_rows"):
        L.append(f"- {acc['proposed_rows']} proposals so far, no planner decisions recorded (shadow mode).")
    for stage, r in s["readiness"].items():
        fails = [c["criterion"] for c in r["criteria"] if c["status"] == "FAIL"]
        waits = [c["criterion"] for c in r["criteria"] if c["status"] == "INSUFFICIENT"]
        txt = r["status"].replace("_", " ").lower()
        extra = (f" Failing: {', '.join(fails)}." if fails else "") + (f" Still needed: {', '.join(waits[:3])}." if waits and not fails else "")
        L.append(f"- Readiness, {STAGE_LABEL.get(stage, stage)}: **{txt}**.{extra}")
    if s["auto_apply_candidates"]:
        L.append("- Auto-apply candidates: " + "; ".join(c["segment"] for c in s["auto_apply_candidates"][:4]))
    if s["segments_to_tighten"]:
        L.append("- Segments that made forecasts worse (tighten settings): " + "; ".join(c["segment"] for c in s["segments_to_tighten"][:4]))
    L += [""] + [f"- Note: {w}" for w in s["warnings"][:3]]
    return "\n".join(L)


def write_report(path: Path, s: dict) -> Path:
    wb = Workbook()

    def sheet(title, headers, rows, widths=None, fmts=None, first=False):
        ws = wb.active if first else wb.create_sheet(title)
        ws.title = title
        for j, h in enumerate(headers, 1):
            c = ws.cell(row=1, column=j, value=h)
            c.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
            c.fill = HEAD_FILL
            c.alignment = Alignment(wrap_text=True, vertical="center")
        for i, r in enumerate(rows, 2):
            for j, v in enumerate(r, 1):
                c = ws.cell(row=i, column=j, value=v)
                c.font = Font(name=FONT, size=10)
                if fmts and fmts.get(j):
                    c.number_format = fmts[j]
        for j, w in enumerate(widths or [], 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.freeze_panes = "A2"
        return ws

    arms = [("Agent proposed (acted rows)", (s["arms"].get("agent_proposed") or {}).get("acted")),
            ("Agent loaded (acted rows)", (s["arms"].get("agent_applied") or {}).get("acted")),
            ("Planner Type 7 rows", s.get("planner_vs_system"))]
    rows = []
    for name, m in arms:
        if m:
            rows.append([name, m["rows"], m["items"], m["wape_system"], m["wape_arm"], m["wape_gain_pts"], m["ci_lo"], m["ci_hi"],
                         m["bias_system"], m["bias_arm"], m["improved_share"], m["abs_error_removed_cases"],
                         m["shortfall_system"], m["shortfall_arm"], m["excess_perishable_system"], m["excess_perishable_arm"]])
    sheet("Summary", ["Arm", "Rows", "Items", "WAPE system", "WAPE with override", "WAPE gain (pts)", "CI low", "CI high",
                      "Bias system", "Bias with override", "Share improved", "Abs error removed (cs)",
                      "Shortfall system (cs)", "Shortfall with (cs)", "Perishable excess system (cs)", "Perishable excess with (cs)"],
          rows, [30, 8, 8, 11, 11, 11, 9, 9, 10, 10, 10, 14, 13, 13, 15, 15],
          {4: "0.0%", 5: "0.0%", 6: "0.00", 7: "0.00", 8: "0.00", 9: "0.0%", 10: "0.0%", 11: "0%", 12: "#,##0", 13: "#,##0",
           14: "#,##0", 15: "#,##0", 16: "#,##0"}, first=True)
    ws = wb["Summary"]
    r0 = len(rows) + 3
    ws.cell(row=r0, column=1, value="Notes").font = Font(name=FONT, bold=True, size=10)
    for k, w in enumerate(s["warnings"], r0 + 1):
        ws.cell(row=k, column=1, value=w).font = Font(name=FONT, size=10)

    trend = [[c["arm"], c["cycle"], c["rows"], c["items"], c["wape_gain_pts"], c["bias_system"], c["bias_arm"]]
             for c in s["by_cycle"]]
    wt = sheet("Trend", ["Arm", "Cycle", "Rows", "Items", "WAPE gain (pts)", "Bias system", "Bias with"], trend,
               [18, 12, 8, 8, 14, 11, 11], {5: "0.00", 6: "0.0%", 7: "0.0%"})
    prop = [i for i, t in enumerate(trend, 2) if t[0] == "agent_proposed"]
    if len(prop) >= 2:
        ch = LineChart()
        ch.title, ch.y_axis.title, ch.x_axis.title = "Agent proposals: WAPE gain by cycle", "points", "cycle"
        ch.add_data(Reference(wt, min_col=5, min_row=prop[0] - 1, max_row=prop[-1]), titles_from_data=True)
        ch.set_categories(Reference(wt, min_col=2, min_row=prop[0], max_row=prop[-1]))
        ch.height, ch.width = 8, 16
        wt.add_chart(ch, "I2")

    seg = [[x["segment"], x["rows"], x["items"], x["wape_gain_pts"], x["ci_lo"], x["ci_hi"], x["bias_system"], x["bias_arm"]]
           for x in s["segments"]]
    sheet("Segments", ["Segment", "Rows", "Items", "WAPE gain (pts)", "CI low", "CI high", "Bias system", "Bias with"], seg,
          [52, 8, 8, 14, 9, 9, 11, 11], {4: "0.00", 5: "0.00", 6: "0.00", 7: "0.0%", 8: "0.0%"})

    bd = []
    for name, lst in s["breakdowns"].items():
        for x in lst:
            bd.append([name, str(x["group"]), x["rows"], x["items"], x["wape_gain_pts"], x["bias_system"], x["bias_arm"], x["improved_share"]])
    sheet("Breakdowns", ["Cut", "Group", "Rows", "Items", "WAPE gain (pts)", "Bias system", "Bias with", "Share improved"], bd,
          [20, 34, 8, 8, 14, 11, 11, 12], {5: "0.00", 6: "0.0%", 7: "0.0%", 8: "0%"})

    acc = s.get("acceptance") or {}
    arows = [[k, v] for k, v in acc.items() if k != "breakdown" and not isinstance(v, (dict, list))]
    for b in acc.get("breakdown", []):
        arows.append([f"approval rate: {b['by']} = {b['group']} (n={b['decided']})", b["approval_rate"]])
    sheet("Acceptance", ["Measure", "Value"], arows, [60, 14], {2: "0.0%"})

    rd = []
    for stage, r in s["readiness"].items():
        rd.append([f"{STAGE_LABEL.get(stage, stage)}  [{r['arm']}]", r["status"], None, None, None])
        for c in r["criteria"]:
            rd.append(["    " + c["criterion"], c["status"], c["value"], c["threshold"], c["detail"]])
    wr = sheet("Readiness", ["Stage / criterion", "Status", "Value", "Threshold", "Detail"], rd, [52, 18, 12, 12, 70])
    for row in wr.iter_rows(min_row=2):
        st = row[1].value
        fill = PASS_FILL if st in ("PASS", "READY") else FAIL_FILL if st in ("FAIL", "NOT_READY") else WAIT_FILL if st else None
        if fill:
            row[1].fill = fill
    for name, lst in (("Auto-apply candidates", s["auto_apply_candidates"]), ("Tighten", s["segments_to_tighten"])):
        sheet(name, ["Segment", "Rows", "Items", "WAPE gain (pts)", "CI low", "CI high"],
              [[x["segment"], x["rows"], x["items"], x["wape_gain_pts"], x["ci_lo"], x["ci_hi"]] for x in lst],
              [52, 8, 8, 14, 9, 9], {4: "0.00", 5: "0.00", 6: "0.00"})
    wb.save(path)
    return path
