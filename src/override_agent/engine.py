"""The override engine. Pure code, no LLM: given one item's data it proposes Type 7 values.

Per item:
  1. eligibility        (active, not new, no replacement, enough volume)
  2. level correction   (last N weeks of sales vs forecast, shrunk by credibility)
  3. on-hand risk       (spoilage / stock-out risk -> asymmetric gains on the correction)
  4. window             (the next N weeks of forecast, 4 by default, labelled when inside the lead time)
  5. holiday blend      (event weeks: mix in last year's shape)
  6. guardrails         (caps, planner T7 respected, no negative totals, min size)

Type 7 is additive. For each week:
    base_wo7   = Total - existing_T7
    new_T7     = desired_total - base_wo7          (idempotent: re-running gives the same answer)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .adapters.by_export import ByItem, check_decomposition
from .holiday import HolidayInfo, build_holiday_info
from .level import LevelResult, apply_gain, level_ratio
from .risk import RiskResult, compute_risk, effective_gains, parse_cycle_days
from .util import add_weeks


# ------------------------------------------------------------------ result types
@dataclass
class WeekProposal:
    week: date
    offset: int
    current_total: float
    existing_t7: float
    base_wo7: float
    desired_total: float
    proposed_t7: float
    new_total: float
    event_codes: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    skipped: str = ""
    capped: bool = False
    # last-year context, shown beside every proposal (NaN when last year's history is missing or too thin)
    ly_value: float = math.nan            # last year's Total for this week
    seasonal_index: float = math.nan      # that week vs last year's normal level (>1 peak, <1 dip)
    seasonal_forecast: float = math.nan   # recent level x index: what last year's pattern points to
    seasonal_weight: float = 0.0          # share of the pull toward it that was applied (0 = not blended)
    # weekly learning loop (db.apply_learnings): the engine's own value and the factor history applied to its move
    engine_t7: float = math.nan
    learn_scale: float = 1.0

    @property
    def changed(self) -> bool:
        return (not self.skipped) and abs(self.proposed_t7 - self.existing_t7) > 1e-9


@dataclass
class ItemResult:
    key: str
    market: str
    item: str
    desc: str
    pim_class: str = ""
    loc_raw: str = ""
    dmdunit_raw: str = ""
    dmdgroup: str = ""
    shelf_life: float = math.nan
    lead_time_days: float = math.nan
    on_hand: float = math.nan
    status: str = "SKIPPED"            # PROPOSED | NO_CHANGE | SKIPPED
    skip_reason: str = ""
    level: LevelResult = field(default_factory=LevelResult)
    risk: RiskResult | None = None
    up_gain: float = math.nan
    down_gain: float = math.nan
    weeks: list[WeekProposal] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    confidence: str = "LOW"
    rationale: str = ""

    @property
    def changed_weeks(self) -> list[WeekProposal]:
        return [w for w in self.weeks if w.changed]


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def _s(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x).strip()


# ------------------------------------------------------------------ eligibility
def check_eligibility(row: pd.Series, current_week: date, policy: SimpleNamespace) -> str:
    """Return a skip reason or '' if the item may be overridden."""
    e = policy.eligibility
    status = _f(row.get("status"))
    if status == status and status not in [float(v) for v in e.active_status_values]:
        return "INACTIVE"
    bd = row.get("birthdate")
    if bd is not None and not pd.isna(bd):
        if (current_week - pd.Timestamp(bd).date()).days < e.new_item_days:
            return "NEW_ITEM"
    if e.skip_if_replacement:
        rep = _s(row.get("replacement_item"))
        if rep not in set(str(v) for v in e.no_replacement_values):
            return "REPLACEMENT"
    return ""


# ------------------------------------------------------------------ main entry
def propose_item(row: pd.Series, by: ByItem | None, current_week: date, policy: SimpleNamespace,
                 events_cfg: dict, agent_weeks: set[tuple[str, date]] | None = None) -> ItemResult:
    agent_weeks = agent_weeks or set()
    res = ItemResult(
        key=row["key"], market=row["market"], item=row["item"], desc=_s(row.get("desc")),
        pim_class=_s(row.get("pim_class")),
        shelf_life=_f(row.get("shelf_life")), lead_time_days=_f(row.get("lead_time_days")),
        on_hand=_f(row.get("on_hand")),
    )
    if by is not None:
        res.loc_raw, res.dmdunit_raw, res.dmdgroup = by.loc_raw, by.dmdunit_raw, by.dmdgroup
        res.desc = res.desc or by.desc                  # the description lives in Blue Yonder's DmdUnit, not the item file

    skip = check_eligibility(row, current_week, policy)
    if skip:
        res.skip_reason = skip
        return res
    if by is None:
        res.skip_reason = "NO_BY_EXPORT"
        return res

    N = int(policy.run.lookback_weeks)
    A = [_f(row.get(f"hist_{k}")) for k in range(N, 0, -1)]
    F = [_f(row.get(f"lag_{k}")) for k in range(N, 0, -1)]
    lvl = level_ratio(A, F, policy.level)
    res.level = lvl

    # System forecast WITHOUT any Type 7 for this week + 3. Excluding Type 7 keeps the risk maths independent of
    # earlier overrides (ours included), so re-running after a load gives the same answer.
    fc_near = []
    for k in range(0, 4):
        w_ = add_weeks(current_week, k)
        tot_, t7_ = _f(by.data["total"].get(w_, math.nan)), _f(by.data["t7"].get(w_, math.nan))
        fc_near.append(tot_ - (0.0 if t7_ != t7_ else t7_) if tot_ == tot_ else math.nan)
    vol_parts = [v for v in ([lvl.mean_actual, lvl.mean_forecast] if lvl.n >= 2 else fc_near) if v == v]
    volume = float(np.mean(vol_parts)) if vol_parts else 0.0
    if volume < policy.eligibility.min_weekly_volume:
        res.skip_reason = "LOW_VOLUME"
        return res

    # ---- risk from on-hand
    cycle = parse_cycle_days(_s(row.get("order_cal")), policy.window.default_cycle_days)
    demand_parts = [v for v in ([lvl.mean_actual] + fc_near[:2]) if v == v]
    weekly_demand = float(np.mean(demand_parts)) if demand_parts else volume
    risk = compute_risk(res.on_hand, _f(row.get("on_order")), weekly_demand, res.shelf_life,
                        res.lead_time_days, cycle, _s(row.get("abc")), policy.risk)
    res.risk = risk
    res.up_gain, res.down_gain = effective_gains(risk.spoil, risk.service, policy.risk)
    r_eff = apply_gain(lvl, res.up_gain, res.down_gain)

    if not risk.available:
        res.flags.append("NO_ONHAND")
    if risk.available and risk.spoil >= policy.risk.flag_spoil_risk_at:
        res.flags.append("RISK_SPOILAGE")
    if risk.available and risk.service >= policy.risk.flag_service_risk_at:
        res.flags.append("RISK_STOCKOUT")

    # ---- window: the next N weeks of forecast
    k0 = int(policy.window.first_week_offset)
    k1 = min(k0 + int(policy.window.weeks) - 1, policy.window.max_offset_weeks)
    lead = 0.0 if res.lead_time_days != res.lead_time_days else res.lead_time_days

    # ---- holiday info
    window_weeks = [add_weeks(current_week, o) for o in range(k0, k1 + 1)]
    hol: HolidayInfo = build_holiday_info(row, by, current_week, N, window_weeks, events_cfg, policy)
    for code in hol.unmapped_codes:
        res.flags.append(f"UNMAPPED_EVENT:{code}")

    problems = check_decomposition(by, current_week)
    if problems:
        res.flags.append("DECOMP_MISMATCH")

    g = policy.guardrails
    for offset in range(k0, k1 + 1):
        w = add_weeks(current_week, offset)
        if w not in by.data.index:
            continue
        total = _f(by.data.at[w, "total"])
        if total != total:
            continue
        t7 = _f(by.data.at[w, "t7"])
        t7 = 0.0 if t7 != t7 else t7
        base = total - t7
        agent_made = (res.key, w) in agent_weeks
        codes = hol.event_weeks.get(w, [])

        if abs(t7) > 1e-9 and g.respect_planner_t7 and not agent_made:
            res.weeks.append(WeekProposal(w, offset, total, t7, base, total, t7, total, codes,
                                          [], skipped="PLANNER_T7", **_season_fields(hol, w)))
            if "PLANNER_T7_CONFLICT" not in res.flags:
                res.flags.append("PLANNER_T7_CONFLICT")
            continue

        reasons: list[str] = []
        desired = base * r_eff
        if lvl.acted and r_eff != 1.0:
            reasons.append("LEVEL_UP" if r_eff > 1 else "LEVEL_DOWN")
            if risk.available:
                if r_eff > 1:
                    if risk.service >= 0.3: reasons.append("SVC_BOOST")
                    if risk.spoil >= 0.3: reasons.append("SPOIL_DAMPED")
                else:
                    if risk.spoil >= 0.3: reasons.append("SPOIL_BOOST")
                    if risk.service >= 0.3: reasons.append("SVC_DAMPED")

        hw = hol.weeks.get(w)
        if hw is not None and hw.zh > 0:
            # Pull toward what last year's pattern points to (recent level x that week's index) by Zs, but shape
            # that move with the same on-hand risk gains as the level correction: a perishable item that is already
            # overstocked rises cautiously, an item about to run out rises eagerly (and vice versa for cuts).
            move = hw.zh * (hw.challenger - desired)
            ref_gain = policy.risk.up_gain_base if move > 0 else policy.risk.down_gain_base
            eff_gain = res.up_gain if move > 0 else res.down_gain
            f = min(1.5, max(0.0, eff_gain / ref_gain)) if ref_gain else 1.0
            desired = desired + f * move
            if hw.kind == "event":
                reasons.append("HOLIDAY_BLEND:" + "+".join(hw.codes))
            else:
                reasons.append("SEASONAL_BLEND:" + ("PEAK" if hw.shape >= 1 else "DIP"))
            if abs(f - 1.0) >= 0.15:
                reasons.append("RISK_SHAPED_HOLIDAY")

        proposed = desired - base
        pct = g.max_pct_change_event if (codes or hw is not None) else g.max_pct_change   # a seasonal week may move further
        cap = min(g.max_abs_cases, pct * max(base, 1.0))
        capped = abs(proposed) > cap
        proposed = max(-cap, min(cap, proposed))
        proposed = max(proposed, -base)                  # new Total can never go below zero
        if capped:
            reasons.append("CAPPED")

        if abs(proposed) < g.min_abs_t7:
            proposed = 0.0
            if agent_made and abs(t7) > 1e-9:
                reasons.append("CLEAR_PRIOR")            # our earlier override no longer applies
            else:
                reasons = []                             # nothing to propose, nothing to explain
        proposed = round(proposed, g.round_decimals)
        if proposed != 0 and (w - current_week).days < lead:
            reasons.append("INSIDE_LEAD_TIME")           # may already be on order: informational, number unchanged
        res.weeks.append(WeekProposal(w, offset, total, t7, base, base + proposed, proposed,
                                      base + proposed, codes, reasons, capped=capped, **_season_fields(hol, w)))

    res.status = "PROPOSED" if res.changed_weeks else "NO_CHANGE"
    res.confidence = _confidence(res, by, hol)
    res.rationale = _rationale(res, hol, r_eff)
    return res


def _season_fields(hol: HolidayInfo, w: date) -> dict:
    ctx = hol.context.get(w)
    if ctx is None:
        return {}
    hw = hol.weeks.get(w)
    return {"ly_value": ctx[0], "seasonal_index": ctx[1],
            "seasonal_forecast": hw.challenger if hw else hol.ly_base * hol.growth * ctx[1],
            "seasonal_weight": hw.zh if hw else 0.0}


# ------------------------------------------------------------------ confidence + text
def _confidence(res: ItemResult, by: ByItem, hol: HolidayInfo) -> str:
    """HIGH / MED / LOW from evidence quality (not from how big the override is).

    Holiday/seasonal-driven or capped proposals are never HIGH: one prior year of shape is thin evidence,
    and a binding cap means the engine wanted to go further than the guardrails allow.
    """
    lvl, score = res.level, 0
    score += lvl.z >= 0.5
    score += lvl.n >= 3 and lvl.same_dir == lvl.n
    score += bool(res.risk and res.risk.available)
    score += lvl.tier in ("mid", "high")
    score -= "DECOMP_MISMATCH" in res.flags
    label = "HIGH" if score >= 4 else "MED" if score >= 3 else "LOW"
    holiday_or_capped = any(r.startswith(("HOLIDAY", "SEASONAL")) or r == "CAPPED" for w in res.weeks for r in w.reasons)
    if holiday_or_capped and label == "HIGH":
        label = "MED"
    return label


def _rationale(res: ItemResult, hol: HolidayInfo, r_eff: float) -> str:
    parts = []
    L = res.level
    if L.n >= 2:
        parts.append(f"Last {L.n} wks sales avg {L.mean_actual:.1f} vs forecast {L.mean_forecast:.1f} "
                     f"({L.r_raw - 1:+.0%}); credibility {L.z:.2f} gives {L.r - 1:+.0%}")
        if L.acted:
            parts.append(f"applied {r_eff - 1:+.1%} after risk gain")
        else:
            parts.append(f"no level change ({L.why})")
    if res.risk is not None:
        parts.append(res.risk.describe())
    blended = [w for w in res.weeks if any(r.startswith(("HOLIDAY", "SEASONAL")) for r in w.reasons)]
    if blended:
        w0 = max(blended, key=lambda w: abs(w.seasonal_index - 1))          # the week where last year's pattern matters most
        hw = hol.weeks[w0.week]
        what = "+".join(hw.codes) if hw.codes else "no event code"
        parts.append(f"Last year, week of {w0.week:%m/%d} was {hw.ly_value:.0f} vs about {hol.ly_base:.1f}/wk in the comparable recent weeks "
                     f"(index {hw.shape:.1f}x, {what}); with recent sales at {hol.l_recent:.1f}/wk that points to {hw.challenger:.1f}; "
                     f"blended {hw.zh:.0%} ({len(blended)} of {len(res.weeks)} weeks)")
    skipped = [w for w in res.weeks if w.skipped]
    if skipped:
        parts.append(f"{len(skipped)} wk(s) left alone: planner Type 7 present")
    return "; ".join(parts)
