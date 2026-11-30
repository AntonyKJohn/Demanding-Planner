"""Deterministic reviewer: hard checks run on every proposal set BEFORE a person sees it.

The LLM reviewer agent (later phase) reads these findings and looks for the softer problems
(odd clusters, explanations that do not match the numbers). Checks that code can do, code does.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from types import SimpleNamespace

from .engine import ItemResult


@dataclass
class Finding:
    level: str                 # "FAIL" blocks the output; "WARN" is shown to the planner
    code: str
    message: str
    keys: list[str] = field(default_factory=list)


def review_results(results: list[ItemResult], policy: SimpleNamespace, current_week: date) -> list[Finding]:
    g = policy.guardrails
    out: list[Finding] = []
    seen: set[tuple[str, date]] = set()
    dup, neg, skipped_with_props, over_cap, no_ids, outside = [], [], [], [], [], []

    for r in results:
        for w in r.changed_weeks:
            k = (r.key, w.week)
            if k in seen:
                dup.append(r.key)
            seen.add(k)
            if w.new_total < -1e-9:
                neg.append(r.key)
            if r.status == "SKIPPED":
                skipped_with_props.append(r.key)
            if abs(w.proposed_t7) > g.max_abs_cases + 1e-9:
                over_cap.append(r.key)
            if not r.loc_raw or not r.dmdunit_raw:
                no_ids.append(r.key)
            if w.offset < 0 or w.offset > policy.window.max_offset_weeks:
                outside.append(r.key)

    for code, keys, msg in [
        ("DUPLICATE_WEEK", dup, "item/week proposed twice"),
        ("NEGATIVE_TOTAL", neg, "proposal drives the new Total below zero"),
        ("SKIPPED_BUT_PROPOSED", skipped_with_props, "skipped item has proposals"),
        ("ABS_CAP_BREACH", over_cap, "proposal exceeds the absolute cap"),
        ("MISSING_UPLOAD_KEYS", no_ids, "no Loc/DmdUnit to build the upload row"),
        ("OUTSIDE_WINDOW", outside, "week outside the allowed horizon"),
    ]:
        if keys:
            out.append(Finding("FAIL", code, f"{len(set(keys))} item(s): {msg}", sorted(set(keys))[:20]))

    # Portfolio-level sanity: net change vs. current total across all proposed weeks.
    tot = sum(w.current_total for r in results for w in r.changed_weeks)
    net = sum(w.proposed_t7 - w.existing_t7 for r in results for w in r.changed_weeks)
    if tot > 0 and abs(net) / tot > g.portfolio_warn_pct:
        out.append(Finding("WARN", "PORTFOLIO_SHIFT",
                           f"net change {net:+,.0f} cases is {net / tot:+.1%} of the proposed weeks' total "
                           f"(warn level {g.portfolio_warn_pct:.0%})"))

    # Class concentration: a whole class moving the same way usually means a data or calendar issue.
    by_class: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r.status == "PROPOSED":
            by_class[r.pim_class or "?"].append(sum(w.proposed_t7 - w.existing_t7 for w in r.changed_weeks))
    for cls, deltas in by_class.items():
        if len(deltas) >= 10:
            share = max(sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)) / len(deltas)
            if share >= 0.8:
                out.append(Finding("WARN", "CLASS_CONCENTRATION",
                                   f"{cls}: {share:.0%} of {len(deltas)} proposed items move the same direction; "
                                   f"check for a data/calendar cause"))

    cnt = Counter(r.status for r in results)
    out.append(Finding("INFO", "COUNTS", f"proposed={cnt['PROPOSED']} no_change={cnt['NO_CHANGE']} skipped={cnt['SKIPPED']}"))
    return out


def has_failures(findings: list[Finding]) -> bool:
    return any(f.level == "FAIL" for f in findings)
