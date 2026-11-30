"""Tools the agents can call. All READ-ONLY except `record_note`, which only appends an advisory note.

There is deliberately no tool that changes an override, approves a row, or touches Blue Yonder.
Every tool returns plain JSON-able data; the grounding check compares the agent's numbers to these.
"""
from __future__ import annotations

import json
import math
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..util import to_date
from .context import RunContext

MAX_ROWS = 25


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(float(obj), 2)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (date, pd.Timestamp)):
        return to_date(obj).isoformat()
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


# ------------------------------------------------------------------ specs
def _spec(name, description, props=None, required=None):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": props or {}, "required": required or []}}


TOOL_SPECS: dict[str, dict] = {s["name"]: s for s in [
    _spec("get_run_overview",
          "Counts of proposed/no-change/skipped items, reviewer findings from the deterministic checks, data-check "
          "messages, and the net cases the proposals would add or remove. Call this first."),
    _spec("list_proposals",
          f"List items that have proposed overrides (max {MAX_ROWS} rows). Use filters to focus the review.",
          {"limit": {"type": "integer", "description": f"rows to return, 1-{MAX_ROWS} (default 15)"},
           "sort_by": {"type": "string", "enum": ["abs_delta", "spoil_risk", "service_risk", "confidence"]},
           "confidence": {"type": "string", "enum": ["HIGH", "MED", "LOW"]},
           "pim_class": {"type": "string", "description": "exact PIM class text"},
           "flag": {"type": "string", "description": "e.g. RISK_SPOILAGE, RISK_STOCKOUT, PLANNER_T7_CONFLICT"},
           "direction": {"type": "string", "enum": ["up", "down"]}}),
    _spec("get_item",
          "Full detail for one item: attributes, recent sales vs forecast statistics, on-hand cover and risks, gains, "
          "flags, the engine's rationale, and every proposed week. key may be 'D3230|1000054' or just the item number.",
          {"key": {"type": "string"}}, ["key"]),
    _spec("get_item_series",
          "Weekly Blue Yonder series for one item: Total, Base, Reconciliation(4), Overrides(6), Promotions(5), "
          "Type 7, and last year's Total, for recent history and the forecast horizon.",
          {"key": {"type": "string"},
           "history_weeks": {"type": "integer", "description": "weeks of history to include (default 8)"}}, ["key"]),
    _spec("simulate_override",
          "What-if for ONE item-week with a Type 7 value of your choice. Returns the new Total, % change, whether it "
          "breaks the caps or goes below zero, and the days of cover at the new rate. Does not change anything.",
          {"key": {"type": "string"}, "week": {"type": "string", "description": "Sunday date YYYY-MM-DD"},
           "t7_value": {"type": "number"}}, ["key", "week", "t7_value"]),
    _spec("get_rule_checks",
          "Rule-based QA findings the code found: proposals that contradict spoilage/stock-out logic, event-week "
          "totals far from last year, capped overrides, low-confidence large changes. Returns counts per code and "
          "the top findings (max 30). Start your review here.",
          {"severity": {"type": "string", "enum": ["critical", "warn", "info"]},
           "limit": {"type": "integer"}}),
    _spec("get_outcomes",
          "The agent's track record from weekly outcome tracking: accuracy gain versus the system forecast with 95% "
          "intervals, bias, service/spoilage proxies, planner approval rates, rollout readiness, and the segments "
          "that helped or hurt. Use it to judge how much to trust this week's proposals."),
    _spec("get_learnings",
          "What the SQL track record says about past weeks, per market and category: planner approval rates, how much "
          "of the proposed change planners kept, whether the agent beat the plain forecast once actuals came in, the "
          "plain forecast's bias, and the scale factor the weekly learning loop applied to this week's proposals. "
          "Also the overall WAPE/bias trend by cycle week.",
          {"market": {"type": "string", "description": "optional, e.g. D3230"},
           "category": {"type": "string", "description": "optional product class"}}),
    _spec("get_item_performance",
          "Across ALL uploaded weeks (this week's file + the track record): per item, how many weeks, sales, forecast, "
          "WAPE, accuracy (1 - WAPE), bias (+ = over-forecast), weeks over / under, direction (Consistently over / under, "
          "Mixed, Accurate) and sales volatility. Sort by abs_error (most error), wape, bias, accuracy or sales_cv.",
          {"sort_by": {"type": "string", "enum": ["abs_error", "wape", "bias", "accuracy", "sales_cv"]},
           "ascending": {"type": "boolean"}, "top": {"type": "integer"},
           "direction": {"type": "string", "enum": ["Consistently over", "Consistently under", "Mixed", "Accurate"]},
           "category": {"type": "string"}, "item": {"type": "string", "description": "item number or name, optional"}}),
    _spec("get_trend_changes",
          "Items whose weekly sales level changed: average of the last 4 weeks vs the 8 weeks before, with from -> to "
          "values and the % change (25% or more by default). Rising and falling.",
          {"min_change": {"type": "number", "description": "e.g. 0.25 for 25%"}, "direction": {"type": "string", "enum": ["rising", "falling"]},
           "top": {"type": "integer"}}),
    _spec("get_hard_to_forecast",
          "Items the forecast cannot follow: high WAPE combined with erratic sales (difficulty = WAPE x (1 + volatility)).",
          {"top": {"type": "integer"}}),
    _spec("get_agent_vs_system",
          "Per item, every agent Type 7 whose actual has arrived: accuracy of the plain Blue Yonder forecast vs the agent's "
          "forecast, gain in points, weeks the agent was closer vs the system was closer, verdict. Sort ascending to find "
          "items where the agent's Type 7 did WORSE than the system.",
          {"verdict": {"type": "string", "enum": ["agent better", "system better (agent Type 7 hurt)", "about the same"]},
           "top": {"type": "integer"}, "item": {"type": "string"}}),
    _spec("get_risk_report",
          "This week's spoilage-risk or stock-out-risk items with on hand, days of cover, shelf life, lead time and the "
          "proposed change.", {"kind": {"type": "string", "enum": ["spoilage", "stockout"]}, "top": {"type": "integer"}},
          ["kind"]),
    _spec("get_accuracy_report",
          "Headline accuracy, bias, risk and agent-vs-system counts across everything uploaded, plus bias by category and market.",
          {}),
    _spec("get_class_summary",
          "Per PIM class: items proposed, net cases changed, share moving up vs down."),
    _spec("get_policy",
          "The engine's current settings (lookback, deadband, credibility K, gains, caps, holiday blend)."),
    _spec("search_knowledge",
          "Keyword search over the team's knowledge base notes (category behaviour, customer rules, event notes).",
          {"query": {"type": "string"}}, ["query"]),
    _spec("record_note",
          "Attach an advisory note to an item (and optionally a week) for the planner to see in the workbook. "
          "This never changes a number.",
          {"key": {"type": "string"}, "severity": {"type": "string", "enum": ["info", "warn", "critical"]},
           "text": {"type": "string", "description": "max ~300 characters, factual, cite numbers from tools"},
           "week": {"type": "string", "description": "optional Sunday date YYYY-MM-DD"}},
          ["key", "severity", "text"]),
]}


def specs_for(names: list[str]) -> list[dict]:
    return [TOOL_SPECS[n] for n in names]


# ------------------------------------------------------------------ toolbox
class ToolBox:
    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.outputs: list[str] = []        # JSON of every tool result, for grounding
        self.calls: list[dict] = []
        self._rules: list[dict] | None = None

    def call(self, name: str, args: dict | None) -> dict:
        args = args or {}
        fn = getattr(self, f"_t_{name}", None)
        try:
            if fn is None:
                raise ValueError(f"unknown tool '{name}'")
            out = _clean(fn(**args))
        except TypeError as e:
            out = {"error": f"bad arguments for {name}: {e}"}
        except Exception as e:                                  # surfaced to the model, which can retry
            out = {"error": str(e)}
        self.calls.append({"name": name, "args": args, "error": "error" in out})
        self.outputs.append(json.dumps(out, default=str))
        return out

    # ---------------------------------------------------------------- tools
    def _t_get_run_overview(self):
        c, rep = self.ctx, self.ctx.report
        ch = c.weeks[c.weeks["changed"]] if len(c.weeks) else c.weeks
        tot = float(ch["current_total"].sum()) if len(ch) else 0.0
        net = float((ch["proposed_t7"] - ch["existing_t7"]).sum()) if len(ch) else 0.0
        return {
            "current_week": c.current_week, "counts": rep.get("counts", {}), "skip_reasons": rep.get("skip_reasons", {}),
            "blocked_by_reviewer": rep.get("blocked_by_reviewer", False),
            "deterministic_findings": [{"level": f["level"], "code": f["code"], "message": f["message"]}
                                       for f in rep.get("findings", [])],
            "data_checks": rep.get("data_checks", []),
            "proposed_item_weeks": len(ch), "net_t7_cases": net, "total_cases_in_proposed_weeks": tot,
            "net_pct_of_total": (net / tot) if tot else 0.0,
        }

    def _t_list_proposals(self, limit=15, sort_by="abs_delta", confidence=None, pim_class=None,
                          flag=None, direction=None):
        df = self.ctx.items[self.ctx.items["status"] == "PROPOSED"].copy()
        if confidence:
            df = df[df["confidence"] == confidence]
        if pim_class:
            df = df[df["pim_class"] == pim_class]
        if flag:
            df = df[df["flag_codes"].fillna("").str.contains(re.escape(flag))]
        if direction == "up":
            df = df[df["net_delta"] > 0]
        elif direction == "down":
            df = df[df["net_delta"] < 0]
        df["abs_delta"] = df["net_delta"].abs()
        order = {"HIGH": 0, "MED": 1, "LOW": 2}
        if sort_by == "confidence":
            df = df.sort_values(by="confidence", key=lambda s: s.map(order))
        else:
            df = df.sort_values(sort_by if sort_by in df.columns else "abs_delta", ascending=False)
        limit = max(1, min(int(limit), MAX_ROWS))
        cols = ["key", "desc", "pim_class", "confidence", "changed_weeks", "net_delta", "spoil_risk",
                "service_risk", "cover_days", "shelf_life", "flag_codes"]
        return {"matching": len(df), "returned": min(limit, len(df)),
                "items": df.head(limit)[cols].to_dict("records")}

    def _item(self, key: str) -> tuple[str, pd.Series]:
        k = self.ctx.resolve_key(key)
        if k is None:
            raise ValueError(f"no unique item matches '{key}'")
        return k, self.ctx.items[self.ctx.items["key"] == k].iloc[0]

    def _t_get_item(self, key):
        k, row = self._item(key)
        inp = self.ctx.inputs[self.ctx.inputs["key"] == k]
        attrs = inp.iloc[0].to_dict() if len(inp) else {}
        wk = self.ctx.weeks[self.ctx.weeks["key"] == k]
        return {
            "key": k, "desc": row["desc"], "status": row["status"], "skip_reason": row["skip_reason"],
            "confidence": row["confidence"], "pim_class": row["pim_class"],
            "attributes": {a: attrs.get(a) for a in ["shelf_life", "lead_time_days", "order_cal", "abc",
                                                      "event_1", "event_2", "event_3", "event_4", "school_code",
                                                      "k12_flag"]},
            "stock": {"on_hand": row["on_hand"], "on_order": attrs.get("on_order"), "cover_days": row["cover_days"],
                      "spoil_risk": row["spoil_risk"], "service_risk": row["service_risk"]},
            "recent_sales": {f"{k_}_wk_ago": attrs.get(f"hist_{k_}") for k_ in (3, 2, 1)},
            "recent_forecast": {f"{k_}_wk_ago": attrs.get(f"lag_{k_}") for k_ in (3, 2, 1)},
            "level": {"sales_to_forecast_ratio": row["r_raw"], "credibility": row["z"], "shrunk_ratio": row["r"],
                      "applied": bool(row["level_acted"]), "why": row["level_why"],
                      "up_gain": row["up_gain"], "down_gain": row["down_gain"]},
            "flags": row["flag_codes"] if isinstance(row["flag_codes"], str) else "",
            "engine_rationale": row["rationale"] if isinstance(row["rationale"], str) else "",
            "weeks": wk[[c for c in ["week", "offset", "current_total", "existing_t7", "proposed_t7", "new_total", "changed",
                                 "skipped", "events", "reasons", "ly_value", "seasonal_index", "seasonal_forecast",
                                 "seasonal_weight"] if c in wk.columns]].to_dict("records"),
        }

    def _t_get_item_series(self, key, history_weeks=8):
        k, _ = self._item(key)
        b = self.ctx.by_long[self.ctx.by_long["key"] == k]
        if b.empty:
            raise ValueError("no Blue Yonder series stored for this item (it was skipped)")
        piv = b.pivot_table(index="week", columns="measure", values="value", aggfunc="first").sort_index()
        cw = self.ctx.current_week
        hist = piv[piv.index < cw].tail(int(history_weeks))
        fut = piv[piv.index >= cw]
        out = []
        for part, tag in ((hist, "history"), (fut, "forecast")):
            for w, r in part.iterrows():
                out.append({"week": w, "kind": tag, **{m: r.get(m) for m in ["total", "base", "t4", "t5", "t6", "t7", "ly"]}})
        return {"key": k, "current_week": cw, "weeks": out}

    def _t_simulate_override(self, key, week, t7_value):
        k, row = self._item(key)
        w = to_date(week)
        b = self.ctx.by_long[(self.ctx.by_long["key"] == k) & (self.ctx.by_long["week"] == w)]
        if b.empty:
            raise ValueError(f"no Blue Yonder data for {k} in week {w}")
        m = dict(zip(b["measure"], b["value"]))
        total, t7_old = float(m.get("total", math.nan)), float(m.get("t7", 0.0) or 0.0)
        base = total - t7_old
        new_total = base + float(t7_value)
        pol = self.ctx.policy
        wk = self.ctx.weeks[(self.ctx.weeks["key"] == k) & (self.ctx.weeks["week"] == w)]
        event = bool(len(wk) and isinstance(wk.iloc[0]["events"], str) and wk.iloc[0]["events"])
        pct = pol.guardrails.max_pct_change_event if event else pol.guardrails.max_pct_change
        cap = min(pol.guardrails.max_abs_cases, pct * max(base, 1.0))
        cover = None
        if row["on_hand"] == row["on_hand"] and new_total > 0:
            cover = float(row["on_hand"]) / (new_total / 7.0)
        return {"key": k, "week": w, "current_total": total, "existing_t7": t7_old,
                "total_without_t7": base, "t7_value": float(t7_value), "new_total": new_total,
                "pct_change_vs_current": (new_total - total) / total if total else None,
                "cap_cases": cap, "within_cap": abs(float(t7_value)) <= cap + 1e-9,
                "below_zero": new_total < 0, "is_event_week": event,
                "cover_days_at_new_rate": cover,
                "planner_t7_present": abs(t7_old) > 1e-9}

    def _t_get_rule_checks(self, severity=None, limit=30):
        from .rules import rule_checks
        if self._rules is None:
            self._rules = rule_checks(self.ctx)
        found = [f for f in self._rules if not severity or f["severity"] == severity]
        counts: dict[str, int] = {}
        for f in self._rules:
            counts[f["code"]] = counts.get(f["code"], 0) + 1
        return {"total_findings": len(self._rules), "counts_by_code": counts,
                "findings": found[: max(1, min(int(limit), 30))]}

    def _t_get_outcomes(self):
        o = self.ctx.outcomes
        if not o or not o.get("arms"):
            return {"available": False, "note": "no outcome tracking results yet (needs at least 2 weekly cycles)"}
        slim = lambda m: None if not m else {k: m.get(k) for k in (
            "rows", "items", "wape_system", "wape_arm", "wape_gain_pts", "ci_lo", "ci_hi", "bias_system", "bias_arm",
            "shortfall_system", "shortfall_arm", "excess_perishable_system", "excess_perishable_arm")}
        return {
            "available": True, "through_cycle": o.get("asof_cycle"), "cycles_tracked": len(o.get("cycles", [])),
            "agent_proposed": slim((o["arms"].get("agent_proposed") or {}).get("acted")),
            "agent_applied": slim((o["arms"].get("agent_applied") or {}).get("acted")),
            "planner_rows": slim(o.get("planner_vs_system")),
            "acceptance": {k: v for k, v in (o.get("acceptance") or {}).items() if k != "breakdown"},
            "readiness": {k: {"status": v["status"], "failing": [c["criterion"] for c in v["criteria"] if c["status"] == "FAIL"],
                              "waiting_on": [c["criterion"] for c in v["criteria"] if c["status"] == "INSUFFICIENT"]}
                          for k, v in o.get("readiness", {}).items()},
            "segments_that_hurt": [{k: x[k] for k in ("segment", "rows", "items", "wape_gain_pts", "ci_lo", "ci_hi")}
                                   for x in o.get("segments_to_tighten", [])][:6],
            "auto_apply_candidates": [{k: x[k] for k in ("segment", "rows", "items", "wape_gain_pts", "ci_lo", "ci_hi")}
                                      for x in o.get("auto_apply_candidates", [])][:6],
            "warnings": o.get("warnings", [])[:4],
        }

    def _t_get_learnings(self, market=None, category=None):
        lr, tr = self.ctx.learning, self.ctx.track or {}
        if (lr is None or lr.empty) and not tr:
            return {"available": False, "note": "no SQL track record yet: it fills in from the second weekly run"}
        rows = []
        if lr is not None and len(lr):
            df = lr
            if market and "market" in df:
                df = df[df["market"].astype(str) == str(market)]
            if category and "category" in df:
                df = df[df["category"].astype(str).str.upper() == str(category).upper()]
            df = df.assign(_a=(1 - df["scale"]).abs()).sort_values(["_a", "decided"], ascending=False).drop(columns="_a")
            rows = df.head(20).to_dict("records")
        return {"available": True, "segments": rows,
                "segments_scaled_down": int((lr["scale"] < 0.999).sum()) if lr is not None and len(lr) else 0,
                "overall": (tr.get("overall") or [None])[0], "by_cycle": tr.get("by_cycle", [])[-8:],
                "counts": tr.get("counts")}

    # ------------------------------------------------ questions across all uploaded data (insights.py)
    def _view(self):
        if getattr(self, "_v", None) is None:
            from .. import app_core as core
            self._v = core.load_run(self.ctx.run_dir)
        return self._v

    @staticmethod
    def _records(df, top=20, cols=None):
        if df is None or len(df) == 0:
            return []
        d = df.drop(columns=["key"], errors="ignore")
        if cols:
            d = d[[c for c in cols if c in d.columns]]
        return d.head(max(1, min(int(top or 20), 100))).round(4).to_dict("records")

    def _t_get_item_performance(self, sort_by="abs_error", ascending=False, top=20, direction=None, category=None, item=None):
        from .. import insights
        p = insights.item_performance(self._view(), self.ctx.db)
        if p.empty:
            return {"available": False, "note": "no weeks with both sales and a forecast yet"}
        if direction:
            p = p[p["direction"] == direction]
        if category:
            p = p[p["category"].astype(str).str.upper() == str(category).upper()]
        if item:
            q = str(item).upper()
            p = p[p["item"].astype(str).str.contains(q) | p["desc"].astype(str).str.upper().str.contains(q)]
        p = p.sort_values(sort_by if sort_by in p.columns else "abs_error", ascending=bool(ascending))
        return {"items_total": int(len(p)), "weeks_range": [str(p["first_week"].min()), str(p["last_week"].max())] if len(p) else [],
                "items": self._records(p, top)}

    def _t_get_trend_changes(self, min_change=0.25, direction=None, top=20):
        from .. import insights
        t = insights.trend_changes(self._view(), self.ctx.db, min_change=float(min_change or 0.25))
        if direction and len(t):
            t = t[t["direction"] == direction]
        return {"items_total": int(len(t)), "items": self._records(t, top)}

    def _t_get_hard_to_forecast(self, top=20):
        from .. import insights
        return {"items": self._records(insights.hard_to_forecast(self._view(), self.ctx.db, int(top or 20)), top)}

    def _t_get_agent_vs_system(self, verdict=None, top=20, item=None):
        from .. import insights
        if self.ctx.db is None:
            return {"available": False, "note": "no SQL track record connected"}
        a = insights.agent_vs_system(self._view(), self.ctx.db)
        if a.empty:
            return {"available": False, "note": "no agent proposal has an actual yet: this fills in from the second weekly upload"}
        if verdict:
            a = a[a["verdict"] == verdict]
        if item:
            q = str(item).upper()
            a = a[a["item"].astype(str).str.contains(q) | a["desc"].astype(str).str.upper().str.contains(q)]
        return {"items_total": int(len(a)), "counts": a["verdict"].value_counts().to_dict(), "items": self._records(a, top)}

    def _t_get_risk_report(self, kind="spoilage", top=20):
        from .. import insights
        sp, so = insights.risk_tables(self._view())
        d = sp if kind == "spoilage" else so
        return {"kind": kind, "items_total": int(len(d)), "items": self._records(d, top)}

    def _t_get_accuracy_report(self):
        from .. import insights
        _, summary = insights.build_report(self._view(), self.ctx.db)
        perf = insights.item_performance(self._view(), self.ctx.db, min_weeks=1)
        return {"summary": summary, "bias_by_category": self._records(insights.bias_by(perf, "category"), 30),
                "bias_by_market": self._records(insights.bias_by(perf, "market"), 30)}

    def _t_get_class_summary(self):
        df = self.ctx.items[self.ctx.items["status"] == "PROPOSED"]
        out = []
        for cls, g in df.groupby(df["pim_class"].fillna("?")):
            out.append({"pim_class": cls, "items_proposed": len(g), "net_cases": g["net_delta"].sum(),
                        "share_up": float((g["net_delta"] > 0).mean()), "share_down": float((g["net_delta"] < 0).mean())})
        return {"classes": sorted(out, key=lambda r: -abs(r["net_cases"]))}

    def _t_get_policy(self):
        p = self.ctx.report["policy_snapshot"]
        return {"run": p["run"], "window": p["window"], "level": p["level"], "risk": p["risk"],
                "holiday": p["holiday"], "guardrails": p["guardrails"]}

    def _t_search_knowledge(self, query):
        kb = self.ctx.kb_dir
        if kb is None:
            return {"results": [], "note": "no knowledge base folder configured"}
        words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2]
        hits = []
        for f in Path(kb).rglob("*.md"):
            for para in re.split(r"\n\s*\n", f.read_text(encoding="utf-8", errors="ignore")):
                score = sum(para.lower().count(w) for w in words)
                if score:
                    hits.append((score, f.name, para.strip()[:600]))
        hits.sort(reverse=True)
        return {"results": [{"file": f, "text": t} for _, f, t in hits[:3]]}

    def _t_record_note(self, key, severity, text, week=None):
        k, _ = self._item(key)
        if severity not in ("info", "warn", "critical"):
            raise ValueError("severity must be info, warn or critical")
        self.ctx.add_note(k, severity, str(text)[:300], to_date(week).isoformat() if week else None)
        return {"ok": True, "notes_recorded": len(self.ctx.notes)}
