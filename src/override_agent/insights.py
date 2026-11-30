"""Questions about ALL uploaded data: which items forecast badly, which trend, where the agent's Type 7 did worse
than the plain Blue Yonder forecast, and the accuracy / bias / spoilage / stock-out reports.

Deterministic (pandas + SQL). The web app shows these as tables, and the chat agent reads them through tools, so every
number it quotes comes from here.

Sources, combined so the answers work from the very first upload:
  * this week's files: the last 5 weeks of sales vs the forecast made for them, and 12 weeks of history
  * the SQL track record: every earlier week's forecast, every actual that arrived since, every agent proposal
"""
from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd

from . import app_core as core


# ====================================================================== building blocks
def sales_history(view: core.RunView, db=None) -> pd.DataFrame:
    """Weekly actual sales per item: key, market, item, week, actual (DB actuals + this week's export history)."""
    parts = []
    bl = view.run_dir / "by_long.csv"
    if bl.exists():
        d = pd.read_csv(bl, dtype={"key": str})
        d = d[d["measure"] == "total"].copy()
        d["week"] = pd.to_datetime(d["week"]).dt.date
        d = d[d["week"] < view.cycle].rename(columns={"value": "actual"})[["key", "week", "actual"]]
        parts.append(d)
    if db is not None:
        try:
            a = db.query("SELECT key, week, actual FROM actuals")
            a["week"] = pd.to_datetime(a["week"]).dt.date
            parts.append(a)
        except Exception:
            pass
    if not parts:
        return pd.DataFrame(columns=["key", "market", "item", "week", "actual"])
    h = pd.concat(parts, ignore_index=True).drop_duplicates(["key", "week"], keep="last")
    h["market"] = h["key"].str.split("|").str[0]
    h["item"] = h["key"].str.split("|").str[-1]
    return h.sort_values(["key", "week"]).reset_index(drop=True)


def forecast_vs_actual(view: core.RunView, db=None) -> pd.DataFrame:
    """One row per item-week with the forecast made for it and what sold (this week's file + the track record)."""
    parts = [core.analytics_frame(view, "run")]
    if db is not None:
        try:
            parts.append(core.analytics_frame(view, "db", db))
        except Exception:
            pass
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["week"] = pd.to_datetime(df["week"]).dt.date
    return df.drop_duplicates(["key", "week"], keep="last").reset_index(drop=True)


def _names(view: core.RunView) -> pd.DataFrame:
    it = view.items[["key", "item", "desc", "market", "pim_class"]].rename(columns={"pim_class": "category"})
    return it.drop_duplicates("key")


# ====================================================================== item performance
def item_performance(view: core.RunView, db=None, min_weeks: int = 3) -> pd.DataFrame:
    """Per item over every week with sales and a forecast: weeks, sales, forecast, WAPE, bias, how often over / under,
    the dominant direction, and how volatile sales are (coefficient of variation)."""
    fa = forecast_vs_actual(view, db)
    if fa.empty:
        return pd.DataFrame()
    g = fa.groupby("key")
    out = pd.DataFrame({
        "weeks": g.size(), "first_week": g["week"].min(), "last_week": g["week"].max(),
        "sales": g["sales"].sum(), "forecast": g["forecast"].sum(),
        "abs_error": g["abs_error"].sum(), "net_error": g["error"].sum(),
        "over_weeks": g["error"].apply(lambda e: int((e > 0).sum())),
        "under_weeks": g["error"].apply(lambda e: int((e < 0).sum())),
        "sales_cv": g["sales"].apply(lambda s: float(s.std(ddof=0) / s.mean()) if s.mean() > 0 else np.nan),
    }).reset_index()
    out = out[out["weeks"] >= min_weeks]
    s = out["sales"].where(out["sales"] > 0)
    out["wape"], out["bias"] = out["abs_error"] / s, out["net_error"] / s
    out["accuracy"] = (1 - out["wape"]).clip(lower=0)
    cls = core.classify_direction(fa[fa["key"].isin(out["key"])], 0.7, 0.10)[["key", "direction"]]
    out = out.merge(cls, on="key", how="left").merge(_names(view), on="key", how="left")
    cols = ["market", "item", "desc", "category", "weeks", "first_week", "last_week", "sales", "forecast", "abs_error",
            "net_error", "wape", "accuracy", "bias", "over_weeks", "under_weeks", "direction", "sales_cv", "key"]
    return out[[c for c in cols if c in out.columns]].sort_values("abs_error", ascending=False).reset_index(drop=True)


def hard_to_forecast(view: core.RunView, db=None, top: int = 25) -> pd.DataFrame:
    """Items whose forecast misses most AND whose sales are erratic: high WAPE x high volatility."""
    p = item_performance(view, db)
    if p.empty:
        return p
    p = p[p["sales"] > 0].copy()
    p["difficulty"] = p["wape"].fillna(0) * (1 + p["sales_cv"].fillna(0))
    return p.sort_values("difficulty", ascending=False).head(top).reset_index(drop=True)


def trend_changes(view: core.RunView, db=None, recent: int = 4, prior: int = 8, min_change: float = 0.25,
                  min_volume: float = 2.0) -> pd.DataFrame:
    """Items whose sales level moved: average of the last `recent` weeks vs the `prior` weeks before them.
    Gives from -> to and the % change; only moves of at least `min_change` (25%) are listed."""
    h = sales_history(view, db)
    if h.empty:
        return pd.DataFrame()
    rows = []
    for key, g in h.groupby("key"):
        g = g.sort_values("week")
        if len(g) < recent + 2:
            continue
        r, p = g.tail(recent)["actual"], g.iloc[:-recent].tail(prior)["actual"]
        if p.mean() < min_volume and r.mean() < min_volume:
            continue
        frm, to = float(p.mean()), float(r.mean())
        chg = (to - frm) / frm if frm > 0 else np.inf
        if abs(chg) >= min_change:
            rows.append({"key": key, "from_weekly_avg": round(frm, 2), "to_weekly_avg": round(to, 2), "change": chg,
                         "direction": "rising" if to > frm else "falling", "weeks_compared": f"{len(p)} vs last {len(r)}",
                         "last_week": g["week"].max()})
    if not rows:
        return pd.DataFrame(columns=["market", "item", "desc", "category", "from_weekly_avg", "to_weekly_avg", "change"])
    out = pd.DataFrame(rows).merge(_names(view), on="key", how="left")
    out["_a"] = out["change"].abs().replace(np.inf, 1e9)
    out = out.sort_values("_a", ascending=False).drop(columns="_a")
    cols = ["market", "item", "desc", "category", "from_weekly_avg", "to_weekly_avg", "change", "direction",
            "weeks_compared", "last_week", "key"]
    return out[[c for c in cols if c in out.columns]].reset_index(drop=True)


def agent_vs_system(view: core.RunView, db) -> pd.DataFrame:
    """Per item, every agent Type 7 that has an actual by now: was the agent's number closer than the plain Blue
    Yonder forecast? Negative gain = the agent's Type 7 made the forecast worse ('Type 7 errors')."""
    if db is None:
        return pd.DataFrame()
    tr = db.track_record(["key"])
    if tr.empty:
        return tr
    wins = db.query("""
        SELECT p.key,
               SUM(CASE WHEN ABS(p.current_total - COALESCE(p.existing_t7,0) + p.proposed_t7 - a.actual)
                             < ABS(p.current_total - a.actual) THEN 1 ELSE 0 END) AS agent_closer_weeks,
               SUM(CASE WHEN ABS(p.current_total - COALESCE(p.existing_t7,0) + p.proposed_t7 - a.actual)
                             > ABS(p.current_total - a.actual) THEN 1 ELSE 0 END) AS system_closer_weeks
        FROM proposals p JOIN actuals a ON a.key = p.key AND a.week = p.week GROUP BY p.key""")
    out = tr.merge(wins, on="key", how="left").merge(_names(view), on="key", how="left")
    out["verdict"] = np.where(out["gain_pts_agent"] > 0.5, "agent better",
                              np.where(out["gain_pts_agent"] < -0.5, "system better (agent Type 7 hurt)", "about the same"))
    out["accuracy_system"], out["accuracy_agent"] = (1 - out["wape_system"]).clip(lower=0), (1 - out["wape_agent"]).clip(lower=0)
    cols = ["market", "item", "desc", "category", "item_weeks", "actual", "accuracy_system", "accuracy_agent", "wape_system",
            "wape_agent", "wape_final", "gain_pts_agent", "bias_system", "bias_agent", "agent_closer_weeks",
            "system_closer_weeks", "verdict", "key"]
    return out[[c for c in cols if c in out.columns]].sort_values("gain_pts_agent").reset_index(drop=True)


def item_track(view: core.RunView, db, key: str) -> pd.DataFrame:
    """One item's history in the track record: each proposed week with system / agent / loaded forecast and the actual."""
    if db is None:
        return pd.DataFrame()
    df = db.query(db._SCORED.format(where="WHERE p.key = :key"), key=key)
    if df.empty:
        return df
    df["week"] = pd.to_datetime(df["week"]).dt.date
    df["cycle_week"] = pd.to_datetime(df["cycle_week"]).dt.date
    for arm in ("system", "agent", "final"):
        df[f"err_{arm}"] = df[f"{arm}_fc"] - df["actual"]
    df["agent_closer"] = df["err_agent"].abs() < df["err_system"].abs()
    return df.sort_values(["week", "cycle_week"]).reset_index(drop=True)


def risk_tables(view: core.RunView, threshold: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """This week's spoilage and stock-out risks from on hand, cover days, shelf life and lead time."""
    it = view.items.copy()
    for c in ("spoil_risk", "service_risk", "cover_days", "on_hand", "shelf_life", "lead_time_days"):
        if c not in it.columns:
            it[c] = np.nan
    w = view.weeks.groupby("key").agg(next_4wk_forecast=("current_total", "sum"),
                                      proposed_change=("proposed_t7", "sum"), existing=("existing_t7", "sum")) \
        if len(view.weeks) else pd.DataFrame()
    if len(w):
        w["proposed_change"] = w["proposed_change"] - w["existing"]
        it = it.merge(w.drop(columns="existing").reset_index(), on="key", how="left")
    base = ["market", "item", "desc", "pim_class", "on_hand", "cover_days", "shelf_life", "lead_time_days",
            "next_4wk_forecast", "proposed_change", "confidence", "key"]
    base = [c for c in base if c in it.columns]
    sp = it[it["spoil_risk"] >= threshold].sort_values("spoil_risk", ascending=False)[base + ["spoil_risk"]]
    so = it[it["service_risk"] >= threshold].sort_values("service_risk", ascending=False)[base + ["service_risk"]]
    return sp.rename(columns={"pim_class": "category"}).reset_index(drop=True), \
        so.rename(columns={"pim_class": "category"}).reset_index(drop=True)


def bias_by(perf: pd.DataFrame, by: str = "category") -> pd.DataFrame:
    if perf.empty or by not in perf.columns:
        return pd.DataFrame()
    g = perf.groupby(by).agg(items=("key", "nunique"), sales=("sales", "sum"), forecast=("forecast", "sum"),
                             abs_error=("abs_error", "sum"), net_error=("net_error", "sum")).reset_index()
    s = g["sales"].where(g["sales"] > 0)
    g["wape"], g["bias"] = g["abs_error"] / s, g["net_error"] / s
    g["accuracy"] = (1 - g["wape"]).clip(lower=0)
    return g.sort_values("abs_error", ascending=False).reset_index(drop=True)


# ====================================================================== the report
def build_report(view: core.RunView, db=None) -> tuple[bytes, dict]:
    """Excel report: Summary, Accuracy by item, Bias by category and market, Agent vs system, Trend changes,
    Spoilage risk, Stock-out risk, Hard to forecast. Returns (xlsx bytes, summary dict)."""
    perf = item_performance(view, db, min_weeks=1)
    avs = agent_vs_system(view, db) if db is not None else pd.DataFrame()
    tr = trend_changes(view, db)
    sp, so = risk_tables(view)
    hard = hard_to_forecast(view, db)
    tot_s = float(perf["sales"].sum()) if len(perf) else 0.0
    summary = {
        "week": view.cycle.isoformat(), "items_scored": int(len(perf)),
        "item_weeks_scored": int(perf["weeks"].sum()) if len(perf) else 0,
        "forecast_accuracy": round(1 - float(perf["abs_error"].sum()) / tot_s, 4) if tot_s else None,
        "forecast_bias": round(float(perf["net_error"].sum()) / tot_s, 4) if tot_s else None,
        "consistently_over": int((perf["direction"] == "Consistently over").sum()) if len(perf) else 0,
        "consistently_under": int((perf["direction"] == "Consistently under").sum()) if len(perf) else 0,
        "spoilage_risk_items": int(len(sp)), "stockout_risk_items": int(len(so)),
        "trend_changes": int(len(tr)),
        "agent_items_scored": int(len(avs)),
        "agent_worse_items": int((avs["verdict"].str.startswith("system")).sum()) if len(avs) else 0,
        "agent_better_items": int((avs["verdict"] == "agent better").sum()) if len(avs) else 0,
    }
    if db is not None:
        o = db.track_record()
        if len(o):
            summary.update({"agent_accuracy": round(1 - float(o["wape_agent"].iloc[0]), 4),
                            "system_accuracy_on_agent_weeks": round(1 - float(o["wape_system"].iloc[0]), 4),
                            "agent_gain_pts": round(float(o["gain_pts_agent"].iloc[0]), 2)})
    labels = {"week": "Week of", "items_scored": "Items with sales vs forecast", "item_weeks_scored": "Item-weeks scored",
              "forecast_accuracy": "Forecast accuracy (1 - WAPE)", "forecast_bias": "Forecast bias (+ = over-forecast)",
              "consistently_over": "Items consistently over-forecast", "consistently_under": "Items consistently under-forecast",
              "spoilage_risk_items": "Items at spoilage risk", "stockout_risk_items": "Items at stock-out risk",
              "trend_changes": "Items with a sales trend change (>= 25%)", "agent_items_scored": "Items where the agent can be scored",
              "agent_worse_items": "Items where the agent's Type 7 did worse than the system",
              "agent_better_items": "Items where the agent's Type 7 did better",
              "agent_accuracy": "Agent accuracy on its proposed weeks", "system_accuracy_on_agent_weeks": "System accuracy on the same weeks",
              "agent_gain_pts": "Agent gain (accuracy points)"}
    sheets = {
        "Summary": pd.DataFrame([{"Measure": labels.get(k, k), "Value": v} for k, v in summary.items()]),
        "Accuracy by item": perf.drop(columns=["key"], errors="ignore"),
        "Bias by category": bias_by(perf, "category"),
        "Bias by market": bias_by(perf, "market"),
        "Agent vs system": avs.drop(columns=["key"], errors="ignore"),
        "Trend changes": tr.drop(columns=["key"], errors="ignore"),
        "Spoilage risk": sp.drop(columns=["key"], errors="ignore"),
        "Stock-out risk": so.drop(columns=["key"], errors="ignore"),
        "Hard to forecast": hard.drop(columns=["key"], errors="ignore"),
    }
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            (df if len(df) else pd.DataFrame({"note": ["no data yet"]})).to_excel(xw, sheet_name=name, index=False)
        from openpyxl.styles import Font
        for ws in xw.book.worksheets:
            for c in ws[1]:
                c.font = Font(name="Arial", bold=True, size=10)
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(48, max(9, width + 2))
            ws.freeze_panes = "A2"
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    h = str(ws.cell(row=1, column=c.column).value or "")
                    if isinstance(c.value, float) and h in ("wape", "bias", "accuracy", "change", "accuracy_system", "accuracy_agent",
                                                           "wape_system", "wape_agent", "wape_final", "bias_system", "bias_agent"):
                        c.number_format = "0.0%"
    return buf.getvalue(), summary


def report_markdown(summary: dict) -> str:
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    lines = [f"**Accuracy & risk report, week of {summary['week']}**", "",
             f"- Forecast accuracy {pct(summary['forecast_accuracy'])}, bias {pct(summary['forecast_bias'])} "
             f"over {summary['item_weeks_scored']} item-weeks ({summary['items_scored']} items).",
             f"- Consistently over-forecast: {summary['consistently_over']} items · under-forecast: {summary['consistently_under']}.",
             f"- Spoilage risk: {summary['spoilage_risk_items']} items · stock-out risk: {summary['stockout_risk_items']}.",
             f"- Sales trend changes of 25% or more: {summary['trend_changes']} items."]
    if summary.get("agent_items_scored"):
        lines.append(f"- Agent Type 7 scored on {summary['agent_items_scored']} items: better on {summary['agent_better_items']}, "
                     f"worse on {summary['agent_worse_items']}.")
    if summary.get("agent_accuracy") is not None:
        lines.append(f"- On its proposed weeks the agent reached {pct(summary['agent_accuracy'])} accuracy vs "
                     f"{pct(summary['system_accuracy_on_agent_weeks'])} for the system "
                     f"({summary['agent_gain_pts']:+.1f} points).")
    return "\n".join(lines)
