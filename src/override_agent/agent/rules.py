"""Rule-based QA over a finished run. Code finds the suspicious rows; the reviewer agent investigates them.

These look for proposals that contradict the engine's own logic or last year's shape. They are
heuristics, not proofs: each finding is a question for a person, never an automatic rejection.
"""
from __future__ import annotations

import math

from .context import RunContext

SEV_ORDER = {"critical": 0, "warn": 1, "info": 2}


def rule_checks(ctx: RunContext) -> list[dict]:
    pol = ctx.policy
    spoil_at, svc_at = pol.risk.flag_spoil_risk_at, pol.risk.flag_service_risk_at
    out: list[dict] = []
    items = ctx.items[ctx.items["status"] == "PROPOSED"]

    for r in items.itertuples():
        d = float(r.net_delta)
        if d > 0 and r.spoil_risk == r.spoil_risk and r.spoil_risk >= spoil_at:
            out.append(_f("warn", "UP_ON_SPOILAGE_RISK", r.key, None,
                          f"forecast raised by {d:.1f} cases although spoilage risk is {r.spoil_risk:.2f}",
                          f"cover {r.cover_days:.1f} days, shelf life {r.shelf_life:.0f} days"))
        if d < 0 and r.service_risk == r.service_risk and r.service_risk >= svc_at:
            out.append(_f("warn", "DOWN_ON_STOCKOUT_RISK", r.key, None,
                          f"forecast cut by {abs(d):.1f} cases although stock-out risk is {r.service_risk:.2f}",
                          f"cover {r.cover_days:.1f} days vs lead time {r.lead_time_days:.0f} days"))
        if r.confidence == "LOW" and abs(d) >= 5:
            out.append(_f("warn", "LOW_CONFIDENCE_LARGE_CHANGE", r.key, None,
                          f"low-confidence proposal moves {d:+.1f} cases", f"credibility {r.z:.2f}"))

    ch = ctx.weeks[ctx.weeks["changed"]] if len(ctx.weeks) else ctx.weeks
    for r in ch.itertuples():
        seasonal = (isinstance(r.events, str) and r.events != "") or (isinstance(r.reasons, str) and ("HOLIDAY" in r.reasons or "SEASONAL" in r.reasons))
        lyv = getattr(r, "ly_value", math.nan)
        if seasonal and lyv == lyv and lyv >= 5:
            ratio = r.new_total / lyv if lyv else math.nan
            if ratio > 1.6 or ratio < 0.4:
                out.append(_f("warn", "EVENT_WEEK_FAR_FROM_LAST_YEAR", r.key, r.week.isoformat(),
                              f"new total {r.new_total:.1f} is {ratio:.1f}x last year's {lyv:.1f} in a seasonal week",
                              f"events {r.events}; reasons {r.reasons}"))
        if bool(r.capped) and abs(r.proposed_t7) >= 5:
            out.append(_f("info", "CAP_BOUND", r.key, r.week.isoformat(),
                          f"engine wanted more than the cap allows; proposed {r.proposed_t7:+.1f}",
                          f"reasons {r.reasons}"))

    lr = getattr(ctx, "learning", None)
    if lr is not None and len(lr) and "agent_gain_pts" in lr.columns:
        seg_cols = [c for c in ("market", "category") if c in lr.columns]
        hurt = lr[(lr["agent_gain_pts"] < 0) & (lr["scored_item_weeks"] >= 10)]
        if len(hurt) and seg_cols:
            cat = ctx.items.set_index("key")["pim_class"].fillna("") if "pim_class" in ctx.items else None
            bad = {tuple(str(r[c]) for c in seg_cols): r for _, r in hurt.iterrows()}
            for r in items.itertuples():
                seg = tuple(str(v) for v in ([r.market] if "market" in seg_cols else []) +
                            ([cat.get(r.key, "")] if "category" in seg_cols and cat is not None else []))
                h = bad.get(seg)
                if h is not None:
                    out.append(_f("warn", "SEGMENT_HURT_BEFORE", r.key, None,
                                  f"in past weeks the agent's changes in {'/'.join(seg)} were worse than the plain forecast",
                                  f"{h['agent_gain_pts']:+.1f} WAPE points over {int(h['scored_item_weeks'])} item-weeks; "
                                  f"scale applied x{h['scale']:.2f}"))
    if len(items):
        share = float((items["on_hand"].isna()).mean())
        if share > 0.2:
            out.append(_f("warn", "ONHAND_MISSING_SHARE", "", None,
                          f"{share:.0%} of proposed items have no on-hand value, so risk shaping was skipped for them", ""))
    out.sort(key=lambda f: (SEV_ORDER[f["severity"]], f["code"]))
    return out


def _f(sev, code, key, week, issue, evidence) -> dict:
    return {"severity": sev, "code": code, "key": key, "week": week, "issue": issue, "evidence": evidence}
