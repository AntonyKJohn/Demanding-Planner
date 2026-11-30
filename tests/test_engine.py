from datetime import date, timedelta

import pandas as pd
import pytest

from override_agent.adapters import load_by_export, load_item_file
from override_agent.config import load_columns, load_events, load_policy
from override_agent.engine import propose_item
from override_agent.level import apply_gain

from fixtures import CW, WEEKS14, cheesecake_by_export, cheesecake_item_row, wk_hdr

COLS, EVENTS, P = load_columns(), load_events(), load_policy()
W = lambda m, d, y=2026: date(y, m, d)


def _row(**over):
    df, cw, _ = load_item_file(pd.DataFrame([cheesecake_item_row(**over)]), COLS)
    return df.iloc[0], cw


def _by(frame=None):
    items, _ = load_by_export(frame if frame is not None else cheesecake_by_export(), COLS)
    return items["D3230|0755124"]


def flat_weeks(sales: float, lag: float) -> dict:
    """All five recent weeks of sales and of forecast set to one value each (the engine looks at the last 5 weeks)."""
    out = {}
    for k, n in zip(("five", "four", "three", "two", "one"), ("weeks", "weeks", "weeks", "weeks", "week")):
        out[f"sales{k}{n}ago"], out[f"forecast{k}{n}ago"] = sales, lag
    return out


def flat_by(total=20.0, item="0755124", ly=None) -> pd.DataFrame:
    """Flat Blue Yonder block, no existing Type 7. `ly` = {date: last year's value}; blank when not given."""
    ly = ly or {}
    rows = []
    for measure in ["Total History and Forecast", "Base History and Base Forecast", "Worksheet Adjustments (7)",
                    "Total Reconciliation (4)", "Last Year Total History"]:
        row = {"Loc": "D3230-KANSAS CITY/6I", "DmdUnit": f"{item}-FLAT ITEM", "DmdGroup": "Total", "Time": measure}
        for d in WEEKS14:
            if measure.startswith(("Total H", "Base")):
                row[wk_hdr(d)] = total
            elif measure.startswith("Last Year") and d in ly:
                row[wk_hdr(d)] = ly[d]
            else:
                row[wk_hdr(d)] = " "
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ holiday blend + planner Type 7
def test_holiday_blend_matches_hand_calculation_and_respects_planner_t7():
    row, cw = _row()
    by = _by()
    res = propose_item(row, by, cw, P, EVENTS)

    assert [w.offset for w in res.weeks] == [1, 2, 3, 4]               # the NEXT 4 WEEKS: 11/22, 11/29, 12/06, 12/13
    by_week = {w.week: w for w in res.weeks}

    # 12/13 already carries a planner's +11.36: hands off.
    assert by_week[W(12, 13)].skipped == "PLANNER_T7" and not by_week[W(12, 13)].changed
    assert "PLANNER_T7_CONFLICT" in res.flags

    # Hand calculation of the seasonal blend for 11/22 (Thanksgiving week) from the last FIVE weeks
    l_recent = (13 + 22 + 19 + 15 + 8) / 5                             # this year's Total, weeks of 10/11 .. 11/8
    ly_base = (9 + 12 + 9 + 10 + 9) / 5                                # last year's values for the same calendar weeks
    base_1122 = 13.09
    shape = 14 / ly_base                                               # last year's 11/22-aligned week was 14
    d_ = shape - 1                                                     # how far above normal, vs. the chance noise in last year's data
    reliability = max(d_ ** 2 / (d_ ** 2 + (shape + 1 / 5) / ly_base), P.holiday.event_min_reliability)   # event week: at least 0.6
    zh = P.holiday.blend_max * ly_base / (ly_base + P.holiday.ly_volume_k) * reliability
    r_eff = apply_gain(res.level, res.up_gain, res.down_gain)
    level_desired = base_1122 * r_eff
    f = min(1.5, (res.up_gain if l_recent * shape > level_desired else res.down_gain) /
            (P.risk.up_gain_base if l_recent * shape > level_desired else P.risk.down_gain_base))
    expected = level_desired + f * zh * (l_recent * shape - level_desired)
    w = by_week[W(11, 22)]
    assert res.level.n == 5
    assert w.proposed_t7 == pytest.approx(expected - base_1122, abs=0.011)
    assert any(r.startswith("HOLIDAY_BLEND") for r in w.reasons)
    assert "INSIDE_LEAD_TIME" in w.reasons                             # starts 7 days out, lead time is 21 days
    assert (w.ly_value, round(w.seasonal_index, 3)) == (14, round(shape, 3))     # last year's number is shown with the proposal
    assert w.seasonal_forecast == pytest.approx(l_recent * shape) and w.seasonal_weight == pytest.approx(zh)

    # 12/6: last year's 42-case peak pulls hard; the event-week cap (60%) binds
    w = by_week[W(12, 6)]
    assert w.capped and "CAPPED" in w.reasons
    assert w.proposed_t7 == pytest.approx(0.60 * 17.71, abs=0.011)
    assert w.new_total == pytest.approx(w.current_total - w.existing_t7 + w.proposed_t7)
    assert "INSIDE_LEAD_TIME" not in w.reasons                         # 21 days out is not inside a 21-day lead time


def test_unmapped_event_codes_are_flagged_not_used():
    row, cw = _row(eventone="NYE26", eventtwo="THNKS25", eventthree="XMAS25")
    res = propose_item(row, _by(), cw, P, EVENTS)
    assert any(f.startswith("UNMAPPED_EVENT") for f in res.flags)
    assert not any(r.startswith("HOLIDAY") for w in res.weeks for r in w.reasons)      # no event dates known...
    assert any(r.startswith("SEASONAL_BLEND") for w in res.weeks for r in w.reasons)    # ...but last year's data still shows the peak


# ------------------------------------------------------------------ idempotence
def test_rerun_after_loading_proposals_changes_nothing():
    row, cw = _row()
    by = _by()
    first = propose_item(row, by, cw, P, EVENTS)
    agent_weeks = set()
    for w in first.changed_weeks:                                      # simulate: planner approved + loaded in Blue Yonder
        by.data.at[w.week, "t7"] = w.proposed_t7
        by.data.at[w.week, "total"] = w.new_total
        agent_weeks.add((first.key, w.week))
    second = propose_item(row, by, cw, P, EVENTS, agent_weeks)
    assert second.status == "NO_CHANGE"
    for a, b in zip(first.weeks, second.weeks):
        if not a.skipped:
            assert b.proposed_t7 == pytest.approx(a.proposed_t7, abs=0.011)


# ------------------------------------------------------------------ level correction through the engine
def test_over_forecast_is_trimmed_and_scaled_to_the_week():
    row, cw = _row(**{**flat_weeks(10, 20), "eventone": "", "eventtwo": "", "eventthree": "", "shelflife": 365, "onhand": 60.0})
    res = propose_item(row, _by(flat_by(20.0)), cw, P, EVENTS)
    assert res.status == "PROPOSED" and res.level.acted
    ch = res.changed_weeks
    assert ch and all(w.proposed_t7 < 0 for w in ch)
    for w in ch:
        assert w.new_total == pytest.approx(w.base_wo7 * (1 + w.proposed_t7 / w.base_wo7))
        assert abs(w.proposed_t7) <= P.guardrails.max_pct_change * w.base_wo7 + 1e-6


def test_perishable_overstock_is_cut_harder_than_long_life_item():
    common = {**flat_weeks(10, 15), "eventone": "", "eventtwo": "", "eventthree": ""}
    perish, cw = _row(**{**common, "shelflife": 7, "onhand": 60.0})
    durable, _ = _row(**{**common, "shelflife": 365, "onhand": 40.0})
    rp = propose_item(perish, _by(flat_by(15.0)), cw, P, EVENTS)
    rd = propose_item(durable, _by(flat_by(15.0)), cw, P, EVENTS)
    assert rp.risk.spoil == 1.0 and rd.risk.spoil == 0.0
    assert sum(w.proposed_t7 for w in rp.weeks) < sum(w.proposed_t7 for w in rd.weeks) < 0
    assert "RISK_SPOILAGE" in rp.flags


def test_under_forecast_on_a_nearly_empty_shelf_is_raised_harder_than_when_overstocked():
    common = {**flat_weeks(20, 14), "eventone": "", "eventtwo": "", "eventthree": "", "shelflife": 365}
    thin, cw = _row(**{**common, "onhand": 4.0})                       # ~1.5 days of cover vs 21d lead time
    full, _ = _row(**{**common, "onhand": 120.0})
    rt = propose_item(thin, _by(flat_by(14.0)), cw, P, EVENTS)
    rf = propose_item(full, _by(flat_by(14.0)), cw, P, EVENTS)
    assert rt.risk.service > rf.risk.service
    assert sum(w.proposed_t7 for w in rt.weeks) > sum(w.proposed_t7 for w in rf.weeks) > 0
    assert "RISK_STOCKOUT" in rt.flags


# ------------------------------------------------------------------ guardrails
def test_cap_binds_on_extreme_errors_and_total_never_negative():
    row, cw = _row(**{**flat_weeks(4, 40), "eventone": "", "eventtwo": "", "eventthree": "", "onhand": 5.0, "shelflife": 7})
    res = propose_item(row, _by(flat_by(40.0)), cw, P, EVENTS)
    for w in res.weeks:
        assert w.proposed_t7 >= -P.guardrails.max_pct_change * w.base_wo7 - 1e-6
        assert w.new_total >= 0


@pytest.mark.parametrize("over,reason", [
    ({"status": 5}, "INACTIVE"),
    ({"birthdate": "2026-10-20"}, "NEW_ITEM"),
    ({"replacementitem": "1234567"}, "REPLACEMENT"),
    (flat_weeks(0.5, 1), "LOW_VOLUME"),
])
def test_ineligible_items_are_skipped(over, reason):
    row, cw = _row(**over)
    res = propose_item(row, _by(), cw, P, EVENTS)
    assert res.status == "SKIPPED" and res.skip_reason == reason and not res.weeks


def test_item_missing_from_by_export_is_skipped():
    row, cw = _row()
    res = propose_item(row, None, cw, P, EVENTS)
    assert res.skip_reason == "NO_BY_EXPORT"


def test_window_is_the_next_four_weeks_whatever_the_lead_time():
    flat = flat_by(20.0)
    for lead, cal in ((7, "ORD_FIXED_1_7"), (21, "ORD_FIXED_4_14"), (3, "ORD_FLOAT_14")):
        row, cw = _row(**{"leadtimedays": lead, "ordercalendar": cal, "eventone": "", "eventtwo": "", "eventthree": ""})
        res = propose_item(row, _by(flat), cw, P, EVENTS)
        assert [w.offset for w in res.weeks] == [1, 2, 3, 4]
        assert [w.week for w in res.weeks] == [W(11, 22), W(11, 29), W(12, 6), W(12, 13)]


def test_window_is_configurable():
    row, cw = _row(**{"eventone": "", "eventtwo": "", "eventthree": ""})
    two = load_policy(overrides={"window": {"weeks": 2}})
    assert [w.offset for w in propose_item(row, _by(flat_by(20.0)), cw, two, EVENTS).weeks] == [1, 2]
    from_now = load_policy(overrides={"window": {"first_week_offset": 0}})
    assert [w.offset for w in propose_item(row, _by(flat_by(20.0)), cw, from_now, EVENTS).weeks] == [0, 1, 2, 3]


def test_inside_lead_time_label_marks_weeks_that_may_already_be_ordered():
    over = {**flat_weeks(10, 20), "eventone": "", "eventtwo": "", "eventthree": "", "leadtimedays": 16, "onhand": 60.0}
    row, cw = _row(**over)
    res = propose_item(row, _by(flat_by(20.0)), cw, P, EVENTS)
    tagged = {w.week: "INSIDE_LEAD_TIME" in w.reasons for w in res.weeks}
    assert tagged == {W(11, 22): True, W(11, 29): True, W(12, 6): False, W(12, 13): False}   # 7d, 14d inside 16d; 21d, 28d outside
    assert all(w.proposed_t7 < 0 for w in res.weeks)                    # the number is NOT held back by the label


def test_missing_on_hand_still_works_and_is_flagged():
    row, cw = _row(**{"onhand": float("nan")})
    res = propose_item(row, _by(), cw, P, EVENTS)
    assert "NO_ONHAND" in res.flags and res.status in ("PROPOSED", "NO_CHANGE")


def test_holiday_driven_proposals_are_never_high_confidence():
    row, cw = _row()
    res = propose_item(row, _by(), cw, P, EVENTS)
    assert res.status == "PROPOSED" and res.confidence != "HIGH"


def test_holiday_uplift_is_damped_for_overstocked_perishables_and_boosted_when_stock_is_thin():
    common = {"shelflife": 7}
    over, cw = _row(**{**common, "onhand": 60.0})                    # far more than a week of cover on a 7-day item
    thin, _ = _row(**{"shelflife": 365, "onhand": 4.0})             # nearly out of stock, long life
    ref, _ = _row(**{"shelflife": 365, "onhand": 40.0})
    r_over = propose_item(over, _by(), cw, P, EVENTS)
    r_thin = propose_item(thin, _by(), cw, P, EVENTS)
    r_ref = propose_item(ref, _by(), cw, P, EVENTS)
    pick = lambda r: next(w for w in r.weeks if w.week == W(11, 22))
    assert r_over.risk.spoil == 1.0 and r_thin.risk.service > r_ref.risk.service
    assert pick(r_over).proposed_t7 < pick(r_ref).proposed_t7 < pick(r_thin).proposed_t7
    assert "RISK_SHAPED_HOLIDAY" in pick(r_over).reasons


# ================================================================== last year's history drives the seasonal shape
NO_EVENTS = {"eventone": "", "eventtwo": "", "eventthree": "", "eventfour": ""}
WEEKS = {k: W(m, d) for k, (m, d) in {"w1": (11, 22), "w2": (11, 29), "w3": (12, 6), "w4": (12, 13)}.items()}


def ly_pattern(base=10.0, **spikes):
    """Last year = `base` everywhere except the named weeks (w1..w4 -> value)."""
    ly = {d: base for d in [W(10, 4) + timedelta(weeks=k) for k in range(14)]}
    for name, v in spikes.items():
        ly[WEEKS[name]] = v
    return ly


def seasonal_week(res, w):
    return next(x for x in res.weeks if x.week == w)


def test_a_peak_in_last_years_history_is_found_without_any_event_code():
    row, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS})              # forecast matches sales: no level correction at all
    res = propose_item(row, _by(flat_by(20.0, ly=ly_pattern(10.0, w3=30))), cw, P, EVENTS)
    peak = seasonal_week(res, WEEKS["w3"])
    assert not res.level.acted
    assert "SEASONAL_BLEND:PEAK" in peak.reasons and peak.proposed_t7 > 0 and peak.event_codes == []
    assert peak.seasonal_index == pytest.approx(3.0) and peak.ly_value == 30
    # the other weeks look like last year's normal: left alone
    for k in ("w1", "w2", "w4"):
        w = seasonal_week(res, WEEKS[k])
        assert w.proposed_t7 == 0 and w.seasonal_index == pytest.approx(1.0) and w.seasonal_weight == 0


def test_peak_size_follows_the_hand_formula_and_the_current_level():
    row, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS})
    res = propose_item(row, _by(flat_by(20.0, ly=ly_pattern(10.0, w3=30))), cw, P, EVENTS)
    peak = seasonal_week(res, WEEKS["w3"])
    ly_base, l_recent = 10.0, 20.0                                      # normal last year, normal now: growth 2.0
    d_ = 3.0 - 1                                                        # index 3.0 vs. noise
    reliability = d_ ** 2 / (d_ ** 2 + (3.0 + 1 / 5) / ly_base)
    zh = P.holiday.blend_max * ly_base / (ly_base + P.holiday.ly_volume_k) * reliability * P.holiday.detected_blend_factor
    f = min(1.5, res.up_gain / P.risk.up_gain_base)
    expected_total = 20.0 + f * zh * (l_recent * 3.0 - 20.0)           # pull toward 20 x 3.0 = 60
    assert peak.seasonal_forecast == pytest.approx(60.0)
    assert peak.new_total == pytest.approx(expected_total, abs=0.02) or peak.capped


def test_a_dip_in_last_years_history_pulls_the_forecast_down():
    row, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS})
    res = propose_item(row, _by(flat_by(20.0, ly=ly_pattern(10.0, w2=3))), cw, P, EVENTS)
    dip = seasonal_week(res, WEEKS["w2"])
    assert "SEASONAL_BLEND:DIP" in dip.reasons and dip.proposed_t7 < 0 and dip.seasonal_index == pytest.approx(0.3)


def test_the_same_last_year_peak_matters_more_when_recent_sales_are_higher():
    """The peak is applied to the CURRENT level (last 5 weeks), not to last year's absolute number."""
    ly = ly_pattern(10.0, w3=30)
    low, cw = _row(**{**flat_weeks(10, 10), **NO_EVENTS})
    high, _ = _row(**{**flat_weeks(20, 20), **NO_EVENTS})
    a = seasonal_week(propose_item(low, _by(flat_by(10.0, ly=ly)), cw, P, EVENTS), WEEKS["w3"])
    b = seasonal_week(propose_item(high, _by(flat_by(20.0, ly=ly)), cw, P, EVENTS), WEEKS["w3"])
    assert a.seasonal_forecast == pytest.approx(30.0) and b.seasonal_forecast == pytest.approx(60.0)
    assert b.proposed_t7 > a.proposed_t7 > 0


def test_small_wobbles_in_last_year_are_not_chased():
    row, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS})
    wobble = ly_pattern(10.0, w1=11, w2=9, w3=11.5, w4=8.5)
    res = propose_item(row, _by(flat_by(20.0, ly=wobble)), cw, P, EVENTS)
    assert all(w.proposed_t7 == 0 and w.seasonal_weight == 0 for w in res.weeks)       # all within +-20% of normal
    # even with the threshold lowered, a 10-15% swing on a 10-case item is inside normal week-to-week noise: ~no weight
    strict = load_policy(overrides={"holiday": {"min_deviation": 0.10}})
    res2 = propose_item(row, _by(flat_by(20.0, ly=wobble)), cw, strict, EVENTS)
    assert all(w.seasonal_weight < 0.08 and w.proposed_t7 == 0 for w in res2.weeks)


def test_the_same_relative_swing_counts_when_volume_is_high_enough_to_trust_it():
    """+-15% on a 10-case item is noise; the same +15% on a 100-case item is real."""
    strict = load_policy(overrides={"holiday": {"min_deviation": 0.10}})
    small, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS})
    big, _ = _row(**{**flat_weeks(200, 200), **NO_EVENTS})
    a = seasonal_week(propose_item(small, _by(flat_by(20.0, ly=ly_pattern(10.0, w3=11.5))), cw, strict, EVENTS), WEEKS["w3"])
    b = seasonal_week(propose_item(big, _by(flat_by(200.0, ly=ly_pattern(100.0, w3=115))), cw, strict, EVENTS), WEEKS["w3"])
    assert b.seasonal_weight > 5 * a.seasonal_weight
    assert b.proposed_t7 > 3 and a.proposed_t7 == 0


def test_detection_can_be_switched_off_leaving_only_event_weeks():
    off = load_policy(overrides={"holiday": {"detect_from_last_year": False}})
    row, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS})
    res = propose_item(row, _by(flat_by(20.0, ly=ly_pattern(10.0, w3=30))), cw, off, EVENTS)
    assert all(w.proposed_t7 == 0 for w in res.weeks)
    ev_row, _ = _row(**{**flat_weeks(20, 20), **NO_EVENTS, "eventone": "XMAS26"})
    res2 = propose_item(ev_row, _by(flat_by(20.0, ly=ly_pattern(10.0, w3=30))), cw, off, EVENTS)
    assert any(r.startswith("HOLIDAY_BLEND") for w in res2.weeks for r in w.reasons)


def test_peak_and_the_level_correction_work_together():
    """Sales are running below the forecast AND last year had a peak: the peak still lifts that week, the level cuts the rest."""
    row, cw = _row(**{**flat_weeks(10, 20), **NO_EVENTS, "onhand": 60.0, "shelflife": 365})
    res = propose_item(row, _by(flat_by(20.0, ly=ly_pattern(10.0, w3=30))), cw, P, EVENTS)
    assert res.level.acted and res.level.r < 1
    normal = seasonal_week(res, WEEKS["w1"])
    peak = seasonal_week(res, WEEKS["w3"])
    assert normal.proposed_t7 < 0                                        # level cut
    assert peak.new_total > normal.new_total                             # but the peak week stays above a normal week
    assert "LEVEL_DOWN" in peak.reasons and "SEASONAL_BLEND:PEAK" in peak.reasons


def test_the_rationale_quotes_last_year():
    row, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS})
    res = propose_item(row, _by(flat_by(20.0, ly=ly_pattern(10.0, w3=30))), cw, P, EVENTS)
    assert "Last year, week of 12/06 was 30" in res.rationale and "index 3.0x" in res.rationale


def test_planner_weeks_still_show_last_years_context():
    row, cw = _row()
    res = propose_item(row, _by(), cw, P, EVENTS)
    planner = seasonal_week(res, W(12, 13))
    assert planner.skipped == "PLANNER_T7" and planner.ly_value == 28


def test_missing_last_year_history_means_no_seasonal_adjustment_and_no_crash():
    row, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS})
    res = propose_item(row, _by(flat_by(20.0)), cw, P, EVENTS)             # the last-year row is blank
    assert all(w.ly_value != w.ly_value and w.proposed_t7 == 0 for w in res.weeks)


def test_the_level_uses_the_last_five_weeks_not_three():
    old_weeks = {"salesfiveweeksago": 40, "salesfourweeksago": 40, "forecastfiveweeksago": 20, "forecastfourweeksago": 20}
    row, cw = _row(**{**flat_weeks(20, 20), **NO_EVENTS, **old_weeks})
    five = propose_item(row, _by(flat_by(20.0)), cw, P, EVENTS)
    three = propose_item(row, _by(flat_by(20.0)), cw, load_policy(overrides={"run": {"lookback_weeks": 3}}), EVENTS)
    assert five.level.n == 5 and five.level.r_raw > 1.2                    # the two older weeks count
    assert three.level.n == 3 and three.level.r_raw == pytest.approx(1.0)
