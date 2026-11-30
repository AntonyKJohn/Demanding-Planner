"""Deterministic stand-ins for each agent. Used with --offline, when no API key is set, or when an LLM call fails.

They produce the same output shapes as the LLM agents, so everything downstream (workbook, briefing,
verdict file) works unchanged. The text is plainer, but every number is straight from the engine.
"""
from __future__ import annotations

from ..util import IssueLog
from .rules import rule_checks
from .context import RunContext


def dq_offline(issues: IssueLog, blocked: bool) -> dict:
    errors = [i for i in issues.issues if i.level == "ERROR"]
    warns = [i for i in issues.issues if i.level == "WARN"]
    if errors or blocked:
        verdict = "stop"
    elif warns:
        verdict = "proceed_with_caution"
    else:
        verdict = "proceed"
    reasons = [str(i) for i in (errors + warns)][:8]
    msg = {"stop": "Fix the errors above and re-run before using any proposals.",
           "proceed_with_caution": "Proposals were generated, but read the warnings first.",
           "proceed": "Inputs look clean."}[verdict]
    return {"verdict": verdict, "reasons": reasons, "planner_message": msg}


def review_offline(ctx: RunContext) -> dict:
    found = rule_checks(ctx)
    crit = [f for f in found if f["severity"] == "critical"]
    warn = [f for f in found if f["severity"] == "warn"]
    det_fail = any(f["level"] == "FAIL" for f in ctx.report.get("findings", []))
    verdict = "fail" if (crit or det_fail) else "revise" if warn else "pass"
    sev_rank = {"critical": 0, "warn": 1, "info": 2}
    delta = ctx.items.set_index("key")["net_delta"].abs().to_dict()
    keyed = sorted((f for f in found if f["key"]),
                   key=lambda f: (sev_rank[f["severity"]], -delta.get(f["key"], 0.0)))
    top = keyed[:15]
    firsts = list(dict.fromkeys(f["key"] for f in keyed))[:10]
    return {"verdict": verdict,
            "summary": f"Rule-based review only (no LLM): {len(warn)} warning(s), {len(crit)} critical, "
                       f"{len(found) - len(warn) - len(crit)} info.",
            "findings": [{"severity": f["severity"], "key": f["key"], "week": f["week"],
                          "issue": f["issue"], "evidence": f["evidence"]} for f in top],
            "items_to_check_first": firsts}


def explain_offline(ctx: RunContext, keys: list[str]) -> dict:
    notes = []
    for k in keys:
        row = ctx.items[ctx.items["key"] == k]
        wk = ctx.weeks[(ctx.weeks["key"] == k) & (ctx.weeks["changed"])]
        if row.empty or wk.empty:
            continue
        net = float(wk["proposed_t7"].sum() - wk["existing_t7"].sum())
        weeks = ", ".join(f"{w:%m/%d}" for w in wk["week"])
        why = row.iloc[0]["rationale"] if isinstance(row.iloc[0]["rationale"], str) else ""
        notes.append({"key": k, "note": f"{net:+.1f} cases over week(s) {weeks}. {why}"[:300]})
    return {"notes": notes}


def briefing_offline(ctx: RunContext, dq: dict, review: dict) -> str:
    rep = ctx.report
    counts = rep.get("counts", {})
    ch = ctx.weeks[ctx.weeks["changed"]] if len(ctx.weeks) else ctx.weeks
    net = float((ch["proposed_t7"] - ch["existing_t7"]).sum()) if len(ch) else 0.0
    tot = float(ch["current_total"].sum()) if len(ch) else 0.0
    lines = [
        f"**This week at a glance** (week of {ctx.current_week})",
        f"- {counts.get('PROPOSED', 0)} items proposed, {counts.get('NO_CHANGE', 0)} unchanged, "
        f"{counts.get('SKIPPED', 0)} skipped. Net {net:+,.0f} cases ({(net / tot if tot else 0):+.1%} of the proposed weeks).",
        "",
        "**Look at first**",
    ]
    for k in review.get("items_to_check_first", [])[:5]:
        r = ctx.items[ctx.items["key"] == k]
        if len(r):
            lines.append(f"- {k} {r.iloc[0]['desc']}: net {float(r.iloc[0]['net_delta']):+.1f} cases")
    if len(lines) == 4:
        lines.append("- Nothing specific flagged by the rule checks.")
    o = ctx.outcomes
    am = ((o or {}).get("arms", {}).get("agent_proposed") or {}).get("acted") if o else None
    if am:
        ci = f" (interval {am['ci_lo']:+.2f} to {am['ci_hi']:+.2f})" if am.get("ci_lo") is not None else ""
        lines += ["", "**Track record**",
                  f"- Through cycle {o['asof_cycle']}: proposals cut error by {am['wape_gain_pts']:+.2f} points of WAPE{ci} "
                  f"on {am['items']} items. See outcomes/outcome_brief.md."]
    lr = ctx.learning
    if lr is not None and len(lr) and (lr["scale"] < 0.999).any():
        sc = lr[lr["scale"] < 0.999].sort_values("scale")
        seg_cols = [c for c in ("market", "category") if c in sc.columns]
        segs = ", ".join("/".join(str(r[c]) for c in seg_cols) + f" x{r['scale']:.2f}" for _, r in sc.head(4).iterrows())
        lines += ["", "**Learning from past weeks**",
                  f"- {len(sc)} market/category segment(s) scaled down from planner decisions and actuals: {segs}."]
    lines += ["", "**Cautions**", f"- Data: {dq['verdict']}. {dq['planner_message']}",
              f"- Review verdict: {review['verdict']}. {review['summary']}",
              "- These are proposals awaiting your approval, not final overrides."]
    return "\n".join(lines)
