import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from openpyxl import load_workbook

from override_agent import ledger as L
from override_agent.agent.context import RunContext
from override_agent.agent.tools import ToolBox
from override_agent.cli import main
from override_agent.config import load_outcome_config
from override_agent.outcomes import arm_metrics, readiness, track_outcomes
from override_agent.simulate import simulate

CYCLES = [date(2026, 10, 25) + timedelta(weeks=k) for k in range(6)]          # 10/25 .. 11/29
CFG = load_outcome_config()


@pytest.fixture(scope="module")
def shadow(tmp_path_factory):
    d = tmp_path_factory.mktemp("shadow")
    world, res, led = simulate(d, CYCLES, "shadow", n_items=100, seed=3)
    return d, world, res, led


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    d = tmp_path_factory.mktemp("pilot")
    world, res, led = simulate(d, CYCLES, "pilot", n_items=100, seed=3)
    return d, world, res, led


def _truth(world, key, week):
    item = key.split("|")[1]
    p = next(x for x in world.items if x["item"] == item)
    return p["truth"][week]


# ====================================================================== correctness against known truth
def test_actuals_are_exactly_the_worlds_demand(shadow):
    _, world, res, _ = shadow
    rows = res.agent_rows.dropna(subset=["actual"])
    assert len(rows) > 300
    for r in rows.itertuples():
        assert r.actual == pytest.approx(_truth(world, r.key, r.week))
    assert rows["week"].max() < CYCLES[-1]                       # nothing scored before its week is history


def test_headline_gain_matches_an_independent_calculation(shadow):
    _, world, res, _ = shadow
    ch = res.agent_rows[res.agent_rows["changed"]].dropna(subset=["actual"])
    truth = np.array([_truth(world, r.key, r.week) for r in ch.itertuples()])
    f_sys = (ch["current_total"] - ch["existing_t7"]).to_numpy()
    f_agent = f_sys + ch["proposed_t7"].to_numpy()
    expected = (np.abs(f_sys - truth).sum() - np.abs(f_agent - truth).sum()) / truth.sum() * 100
    m = res.summary["arms"]["agent_proposed"]["acted"]
    assert m["wape_gain_pts"] == pytest.approx(expected, abs=1e-6)
    assert m["rows"] == len(ch)
    assert m["ci_lo"] <= m["wape_gain_pts"] <= m["ci_hi"]


def test_level_correction_helps_on_a_world_with_persistent_bias(shadow):
    m = shadow[2].summary["arms"]["agent_proposed"]["acted"]
    assert m["wape_gain_pts"] > 0 and m["ci_lo"] > 0
    assert abs(m["bias_arm"]) < abs(m["bias_system"])


def test_system_arm_is_the_same_with_or_without_loaded_overrides(shadow, pilot):
    """Additivity: Total - existing T7 must not move when the agent's own approved values are loaded."""
    a = shadow[2].agent_rows[["cycle", "key", "week", "f_system"]]
    b = pilot[2].agent_rows[["cycle", "key", "week", "f_system"]]
    both = a.merge(b, on=["cycle", "key", "week"], suffixes=("_shadow", "_pilot"))
    assert len(both) > 300
    assert (both["f_system_shadow"] - both["f_system_pilot"]).abs().max() < 0.011


# ====================================================================== decisions and the applied arm
def test_shadow_mode_has_no_decisions_and_no_applied_arm(shadow):
    s = shadow[2].summary
    assert s["arms"]["agent_applied"]["acted"] is None
    assert s["acceptance"]["approval_rate"] is None and "shadow" in s["acceptance"]["note"]


def test_acceptance_matches_the_ledger(pilot):
    _, _, res, led = pilot
    acc = res.summary["acceptance"]
    rows = L.read(led)
    from override_agent.ledger import latest_decisions
    dec = latest_decisions(led)
    st = pd.Series([s for s, _ in dec.values()]).value_counts()
    assert acc["approved"] == st.get("approved", 0) and acc["rejected"] == st.get("rejected", 0)
    assert acc["edited"] == st.get("edited", 0) and acc["decided_rows"] == len(dec)
    assert acc["approval_rate"] == pytest.approx((acc["approved"] + acc["edited"]) / acc["decided_rows"])
    assert acc["median_edit_pct"] == pytest.approx(0.2, abs=0.03)           # the simulated planners shade edits by 20%
    assert acc["rejected"] > 0 and any(r["status"] == "proposed" for r in rows)


def test_applied_arm_uses_exactly_what_the_planner_approved(pilot):
    rows = pilot[2].agent_rows
    ap = rows[rows["decision"] == "approved"]
    assert len(ap) > 20 and np.allclose(ap["f_agent_applied"] - ap["f_system"], ap["proposed_t7"], atol=0.011)
    ed = rows[rows["decision"] == "edited"]
    assert len(ed) > 3 and np.allclose(ed["f_agent_applied"] - ed["f_system"], ed["decision_value"], atol=0.011)
    nonzero = ed[ed["proposed_t7"].abs() > 0]                           # a proposal of 0 is the agent clearing its earlier override
    assert len(nonzero) > 3 and (nonzero["decision_value"].abs() < nonzero["proposed_t7"].abs()).all()
    assert rows[rows["decision"] == "rejected"]["f_agent_applied"].isna().all()
    assert pilot[2].summary["arms"]["agent_applied"]["acted"]["rows"] > 0
    assert any("capped by supply" in w for w in pilot[2].summary["warnings"])


def test_planner_rows_exclude_weeks_the_agent_loaded(pilot):
    _, _, res, led = pilot
    live = {(k, w) for (c, k, w), (s, v) in L.latest_decisions(led).items() if s in ("approved", "edited")}
    pl = res.planner_rows
    assert len(pl) > 5 and not any((k, w) in live for k, w in zip(pl["key"], pl["week"]))
    assert (pl["f_planner"] - pl["f_system"]).abs().min() > 0                  # only weeks where a planner T7 existed


def test_agent_loaded_weeks_stay_recognised_as_the_agents_after_reproposal(pilot):
    """Regression: a later 'proposed' ledger row must not make the agent's own override look like a planner's."""
    _, _, _, led = pilot
    assert len(L.load_agent_weeks(led)) > 10
    rows = L.read(led)
    assert any(r["status"] == "proposed" and r["run_date"] > "2026-11-01" for r in rows)


# ====================================================================== ledger unit tests
def test_ledger_reproposal_does_not_unmark_and_rejection_or_zero_is_not_live(tmp_path):
    led = tmp_path / "l.csv"
    wk = "2026-12-06"
    L.append(led, [
        {"run_id": "r1", "run_date": "2026-11-15", "key": "D3230|1", "week": wk, "t7_value": 3, "status": "proposed"},
        {"run_id": "d1", "run_date": "2026-11-15", "key": "D3230|1", "week": wk, "t7_value": 3, "status": "approved"},
        {"run_id": "r2", "run_date": "2026-11-22", "key": "D3230|1", "week": wk, "t7_value": 3, "status": "proposed"},   # re-proposed
        {"run_id": "d2", "run_date": "2026-11-15", "key": "D3230|2", "week": wk, "t7_value": 4, "status": "rejected"},
        {"run_id": "d3", "run_date": "2026-11-15", "key": "D3230|3", "week": wk, "t7_value": 0, "status": "approved"},   # cleared
    ])
    assert L.load_agent_weeks(led) == {("D3230|1", date(2026, 12, 6))}
    dec = L.latest_decisions(led)
    assert dec[(date(2026, 11, 15), "D3230|2", date(2026, 12, 6))][0] == "rejected"


# ====================================================================== statistics
def _frame(n_items, weeks, f_arm_fn, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_items):
        for w in range(weeks):
            a = float(rng.integers(5, 40))
            sysf = a * rng.uniform(0.6, 1.4)
            rows.append({"key": f"k{i}", "actual": a, "f_system": sysf, "f_arm": f_arm_fn(a, sysf, rng), "perishable": i % 3 == 0})
    return pd.DataFrame(rows)


def test_interval_excludes_zero_for_a_real_improvement_and_includes_it_for_noise():
    good = arm_metrics(_frame(60, 3, lambda a, s, r: (a + s) / 2), "f_arm", CFG)         # halves the error
    noise = arm_metrics(_frame(60, 3, lambda a, s, r: s * r.uniform(0.9, 1.1)), "f_arm", CFG)
    assert good["ci_lo"] > 0
    assert noise["ci_lo"] < 0 < noise["ci_hi"]


def test_no_interval_when_there_are_too_few_items():
    m = arm_metrics(_frame(5, 4, lambda a, s, r: a), "f_arm", CFG)
    assert m["ci_lo"] is None and m["items"] == 5


def test_interval_resamples_items_not_rows():
    """One item with many weeks must not look like many independent wins."""
    rows = [{"key": "big", "actual": 10.0, "f_system": 20.0, "f_arm": 10.0, "perishable": False} for _ in range(200)]
    rows += [{"key": f"k{i}", "actual": 10.0, "f_system": 10.0, "f_arm": 11.0, "perishable": False} for i in range(30)]
    m = arm_metrics(pd.DataFrame(rows), "f_arm", CFG)
    assert m["ci_lo"] < 0 < m["ci_hi"] or m["ci_lo"] < m["wape_gain_pts"] * 0.5


def _summary(arm="agent_proposed", **over):
    m = {"rows": 400, "items": 120, "wape_system": 0.30, "wape_arm": 0.26, "wape_gain_pts": 4.0, "ci_lo": 1.5, "ci_hi": 6.0,
         "bias_system": 0.05, "bias_arm": 0.01, "shortfall_system": 1000.0, "shortfall_arm": 900.0,
         "excess_perishable_system": 500.0, "excess_perishable_arm": 400.0}
    m.update(over)
    return {"arms": {arm: {"acted": m}}, "by_cycle": [{"arm": arm, "cycle": f"c{i}", "rows": 10} for i in range(9)],
            "acceptance": {"approval_rate": 0.8, "median_edit_pct": 0.1}}


def test_readiness_ready_fail_and_not_enough_data():
    assert readiness(_summary(), CFG)["shadow_to_approve"]["status"] == "READY"
    worse = readiness(_summary(ci_lo=-6.0, ci_hi=-1.0, wape_gain_pts=-3.0), CFG)["shadow_to_approve"]
    assert worse["status"] == "NOT_READY"
    unsure = readiness(_summary(ci_lo=-1.0, ci_hi=5.0), CFG)["shadow_to_approve"]
    assert unsure["status"] == "NOT_ENOUGH_DATA"
    few = readiness(_summary(items=10), CFG)["shadow_to_approve"]
    assert few["status"] == "NOT_ENOUGH_DATA"
    badbias = readiness(_summary(bias_arm=0.20), CFG)["shadow_to_approve"]
    assert badbias["status"] == "NOT_READY"
    spoil = readiness(_summary(excess_perishable_arm=900.0), CFG)["shadow_to_approve"]
    assert spoil["status"] == "NOT_READY" and any(c["criterion"].startswith("perishable") and c["status"] == "FAIL" for c in spoil["criteria"])


def test_approve_to_auto_needs_approval_rate_and_small_edits():
    s = _summary("agent_applied")
    assert readiness(s, CFG)["approve_to_auto"]["status"] == "READY"
    s["acceptance"] = {"approval_rate": 0.4, "median_edit_pct": 0.1}
    assert readiness(s, CFG)["approve_to_auto"]["status"] == "NOT_READY"
    s["acceptance"] = {"approval_rate": None}
    assert readiness(s, CFG)["approve_to_auto"]["status"] == "NOT_ENOUGH_DATA"


# ====================================================================== edge cases and outputs
def test_first_cycle_reports_no_outcomes_yet_without_crashing(shadow, tmp_path):
    d = shadow[0]
    only_first = tmp_path / "outputs"
    only_first.mkdir()
    import shutil
    shutil.copytree(d / "outputs" / "2026-10-25", only_first / "2026-10-25")
    res = track_outcomes(only_first, d / "ledger" / "overrides_ledger.csv")
    assert any("No outcomes yet" in w for w in res.summary["warnings"])
    assert "No outcomes yet" in res.brief and (only_first / "outcomes" / "outcome_report.xlsx").exists()


def test_cycles_from_before_snapshots_existed_are_skipped_with_a_note(shadow, tmp_path):
    import shutil
    out = tmp_path / "outputs"
    shutil.copytree(shadow[0] / "outputs", out, ignore=shutil.ignore_patterns("outcomes"))
    (out / "2026-10-25" / "by_snapshot.csv").unlink()
    res = track_outcomes(out, shadow[3], write=False)
    assert any("2026-10-25" in w and "skipped" in w for w in res.summary["warnings"])
    assert "2026-10-25" not in res.summary["cycles"]


def test_report_files_and_workbook(shadow):
    d, _, res, _ = shadow
    out = d / "outputs" / "outcomes"
    for f in ("outcome_summary.json", "outcome_brief.md", "outcome_report.xlsx", "outcomes_agent_rows.csv"):
        assert (out / f).exists(), f
    data = json.loads((out / "outcome_summary.json").read_text())
    assert data["arms"]["agent_proposed"]["acted"]["rows"] == res.summary["arms"]["agent_proposed"]["acted"]["rows"]
    wb = load_workbook(out / "outcome_report.xlsx")
    assert {"Summary", "Trend", "Segments", "Breakdowns", "Acceptance", "Readiness"} <= set(wb.sheetnames)
    assert wb["Summary"].cell(row=2, column=1).value.startswith("Agent proposed")
    assert len(wb["Trend"]._charts) == 1
    stages = [wb["Readiness"].cell(row=r, column=2).value for r in range(2, wb["Readiness"].max_row + 1)]
    assert {"READY", "NOT_READY", "NOT_ENOUGH_DATA"} & set(stages)


def test_breakdowns_and_segments_are_populated(shadow):
    s = shadow[2].summary
    assert {"by_lead_weeks", "by_confidence", "by_reason", "by_event_week", "by_perishable"} <= set(s["breakdowns"])
    assert any(r["group"] == "LEVEL_DOWN" or r["group"] == "LEVEL_UP" for r in s["breakdowns"]["by_reason"])
    assert s["segments"] and all(x["items"] >= 1 for x in s["segments"])
    assert not any(x["is_event"] for x in s["auto_apply_candidates"])         # holiday rows are never auto-apply candidates


def test_cli_track_outcomes_and_agent_tool(shadow):
    d, _, _, led = shadow
    r = CliRunner().invoke(main, ["track-outcomes", "--outputs-dir", str(d / "outputs"), "--ledger", str(led)])
    assert r.exit_code == 0, r.output
    assert "Outcome tracking" in r.output and "WAPE" in r.output

    ctx = RunContext.from_run_dir(d / "outputs" / "2026-11-29")
    out = ToolBox(ctx).call("get_outcomes", {})
    assert out["available"] and out["agent_proposed"]["wape_gain_pts"] > 0
    assert out["readiness"]["shadow_to_approve"]["status"] in ("READY", "NOT_READY", "NOT_ENOUGH_DATA")


def test_agent_tool_says_so_when_there_is_no_history(shadow, tmp_path):
    import shutil
    one = tmp_path / "outputs"
    shutil.copytree(shadow[0] / "outputs" / "2026-10-25", one / "2026-10-25")
    out = ToolBox(RunContext.from_run_dir(one / "2026-10-25")).call("get_outcomes", {})
    assert out["available"] is False
