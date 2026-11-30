"""Seasonal shape from LAST YEAR's history (the "Last Year Total History" row of the Blue Yonder export).

For the item, over the same N weeks as the recent sales ("lookback", 5 by default):

    L_recent  = mean of this year's Total history over those weeks        (the current level)
    LYbase    = mean of last year's values over the same calendar weeks   (last year's "normal")
    growth    = clip(L_recent / LYbase)                                    (year-on-year drift)

For each week w that will be adjusted:

    index[w]    = clip(LY[w] / LYbase)      > 1 a peak week last year (holiday, event), < 1 a dip
    expected[w] = LYbase * growth * index[w]   = recent level x index
    desired[w]  = (1 - Zs) * BlueYonder_without_T7[w] * r  +  Zs * expected[w]

Zs = blend_max * V * R:  V = LYbase / (LYbase + k) rewards volume; R = d^2 / (d^2 + z^2 * noise) with d = |index - 1| and
noise = (index + 1/N) / LYbase (Poisson noise of one week and of the N-week base), so a swing must beat chance to count.
Which weeks count?
  * a week named by one of the item's event codes (config/events.yaml), or a school break for K12 items: always;
  * ANY other week whose index is at least `min_deviation` away from 1: found from last year's data alone,
    with a smaller weight (`detected_blend_factor`). This is how a peak the event list does not mention still gets noticed.

Caveats: the last-year row is Total history, so a promotion that ran that week last year inflates that week's
index. The blend, the index clip and the guardrail caps limit the damage; the planner sees last year's number
and the index beside every proposal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from types import SimpleNamespace

import pandas as pd

from .adapters.by_export import ByItem
from .util import add_weeks, to_date


@dataclass
class HolidayWeek:
    week: date
    codes: list[str]            # event codes; empty when the week was found from last year's data only
    shape: float                # the index (clipped)
    challenger: float           # expected = recent level x index
    zh: float                   # blend weight
    reliability: float          # 0..1: how far the index stands out from last year's week-to-week noise
    ly_value: float
    kind: str                   # "event" | "seasonal"


@dataclass
class HolidayInfo:
    weeks: dict[date, HolidayWeek] = field(default_factory=dict)        # weeks that get blended
    context: dict[date, tuple[float, float]] = field(default_factory=dict)   # week -> (last year value, index), shown to planners
    event_weeks: dict[date, list[str]] = field(default_factory=dict)
    unmapped_codes: list[str] = field(default_factory=list)
    l_recent: float = math.nan
    ly_base: float = math.nan
    growth: float = math.nan


def item_event_weeks(row: pd.Series, events_cfg: dict, policy: SimpleNamespace) -> tuple[dict[date, list[str]], list[str]]:
    """week -> event codes that apply to the item; plus codes we have no dates for."""
    mapped: dict[date, list[str]] = {}
    unmapped: list[str] = []
    table, breaks = _parsed_calendar(events_cfg)
    for col in ("event_1", "event_2", "event_3", "event_4"):
        code = str(row.get(col, "") or "").strip()
        if not code:
            continue
        if code in table:
            for d in table[code]:
                mapped.setdefault(d, []).append(code)
        else:
            unmapped.append(code)

    if policy.holiday.use_school_breaks_for_k12 and str(row.get("k12_flag", "") or "").strip():
        sc = str(row.get("school_code", "") or "").strip()
        for d in breaks.get(sc, []):
            mapped.setdefault(d, []).append(f"SCHOOL_BREAK[{sc}]")
    return mapped, unmapped


_CAL_CACHE: dict[int, tuple] = {}


def _parsed_calendar(events_cfg: dict) -> tuple[dict, dict]:
    """Event and school-break dates parsed once per calendar (not once per item: matters at 100k+ items)."""
    hit = _CAL_CACHE.get(id(events_cfg))
    if hit is not None and hit[0] is events_cfg:
        return hit[1], hit[2]
    table = {str(k): [to_date(d) for d in (v or [])] for k, v in (events_cfg.get("events", {}) or {}).items()}
    breaks = {str(k): [to_date(d) for d in (v or [])] for k, v in (events_cfg.get("school_breaks", {}) or {}).items()}
    _CAL_CACHE[id(events_cfg)] = (events_cfg, table, breaks)
    return table, breaks


def _ly_value(by: ByItem, w: date) -> float:
    v = by.data["ly"].get(w, math.nan)
    if v == v:
        return float(v)
    prior = add_weeks(w, -52)           # fallback: this export's own history 52 weeks back
    v2 = by.data["total"].get(prior, math.nan)
    return float(v2) if v2 == v2 else math.nan


def build_holiday_info(row: pd.Series, by: ByItem, current_week: date, lookback: int, window_weeks: list[date],
                       events_cfg: dict, policy: SimpleNamespace) -> HolidayInfo:
    h = policy.holiday
    info = HolidayInfo()
    info.event_weeks, info.unmapped_codes = item_event_weeks(row, events_cfg, policy)
    if not h.enabled:
        return info

    recent = [add_weeks(current_week, -k) for k in range(lookback, 0, -1)]
    pairs = [(by.data["total"].get(w, math.nan), _ly_value(by, w)) for w in recent]
    pairs = [(t, l) for t, l in pairs if t == t and l == l]
    if len(pairs) < min(3, lookback):
        return info
    info.l_recent = sum(t for t, _ in pairs) / len(pairs)
    info.ly_base = sum(l for _, l in pairs) / len(pairs)
    if info.ly_base < h.min_ly_base or info.l_recent <= 0:
        return info

    info.growth = min(h.growth_max, max(h.growth_min, info.l_recent / info.ly_base))
    vol_rel = info.ly_base / (info.ly_base + h.ly_volume_k)
    n_base = max(1, len(pairs))

    for w in window_weeks:
        lyw = _ly_value(by, w)
        if lyw != lyw:
            continue
        shape = min(h.shape_max, max(h.shape_min, lyw / info.ly_base))
        info.context[w] = (lyw, shape)
        codes = info.event_weeks.get(w, [])
        d = abs(shape - 1.0)
        detected = h.detect_from_last_year and d >= h.min_deviation
        if not (codes or detected):
            continue
        noise = (shape + 1.0 / n_base) / info.ly_base                 # variance of the index from Poisson noise alone
        rel = d * d / (d * d + h.noise_z ** 2 * noise) if d > 0 else 0.0
        if codes:
            rel = max(rel, h.event_min_reliability)                   # the event list already says this week is special
        zh = h.blend_max * vol_rel * rel * (1.0 if codes else h.detected_blend_factor)
        info.weeks[w] = HolidayWeek(w, codes, shape, info.ly_base * info.growth * shape, zh, rel, lyw,
                                    "event" if codes else "seasonal")
    return info
