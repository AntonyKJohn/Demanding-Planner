import csv
from datetime import date

import pandas as pd
import pytest
from openpyxl import load_workbook

from override_agent.adapters import load_item_file
from override_agent.backtest import backtest_level, sweep
from override_agent.config import load_columns, load_policy
from override_agent.ledger import load_agent_weeks
from override_agent.outputs import build_upload, read_decisions
from override_agent.pipeline import run_cycle
from override_agent.synthetic import make_demo_files


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    paths = make_demo_files(d / "inputs", n_items=120, seed=11, random_forecast=False)
    ledger = d / "ledger.csv"
    ro = run_cycle(paths["item"], paths["by"], d / "out", ledger_path=ledger, snapshot_dir=d / "snap")
    return d, paths, ro, ledger


def test_cycle_runs_and_writes_everything(demo):
    d, paths, ro, ledger = demo
    assert not ro.blocked and ro.workbook.exists()
    assert (ro.out_dir / "run_report.json").exists() and (ro.out_dir / "item_weeks.csv").exists()
    assert (d / "snap" / "2026-11-15" / paths["item"].name).exists()          # raw input snapshot kept
    assert {"PROPOSED", "NO_CHANGE", "SKIPPED"} >= set(ro.items_df["status"])
    assert ro.items_df["status"].eq("PROPOSED").sum() > 20
    assert ledger.exists()


def test_planner_t7_weeks_are_left_alone(demo):
    _, _, ro, _ = demo
    conflicts = ro.weeks_df[ro.weeks_df["skipped"] == "PLANNER_T7"]
    assert len(conflicts) > 0
    assert (conflicts["proposed_t7"] == conflicts["existing_t7"]).all()
    assert not conflicts["changed"].any()


def test_no_negative_totals_and_caps_hold(demo):
    _, _, ro, _ = demo
    ch = ro.weeks_df[ro.weeks_df["changed"]]
    assert (ch["new_total"] >= -1e-9).all()
    assert (ch["proposed_t7"].abs() <= load_policy().guardrails.max_abs_cases + 1e-9).all()


def test_workbook_structure_and_formulas(demo):
    _, _, ro, _ = demo
    wb = load_workbook(ro.workbook)
    assert wb.sheetnames == ["Read me", "Proposals", "Risk flags", "Skipped", "Run summary"]
    ws = wb["Proposals"]
    assert ws["H2"].value == "=E2-F2+G2" and ws["P2"].value.startswith("=IF(N2=")
    assert ws["N2"].fill.start_color.rgb.endswith("FFF2CC")                   # input cell is highlighted
    assert ws.column_dimensions["R"].hidden


def _approve(workbook, n_approve=5, n_edit=1, edit_value=1.5):
    wb = load_workbook(workbook)
    ws = wb["Proposals"]
    for i in range(2, 2 + n_approve):
        ws.cell(row=i, column=14, value="Approve")
    for i in range(2 + n_approve, 2 + n_approve + n_edit):
        ws.cell(row=i, column=14, value="Edit")
        ws.cell(row=i, column=15, value=edit_value)
    ws.cell(row=2 + n_approve + n_edit, column=14, value="Reject")
    wb.save(workbook)


def test_approval_flow_builds_upload_and_ledger(demo, tmp_path):
    d, _, ro, ledger = demo
    wb_copy = tmp_path / "reviewed.xlsx"
    wb_copy.write_bytes(ro.workbook.read_bytes())
    _approve(wb_copy, n_approve=5, n_edit=1, edit_value=1.5)

    dec = read_decisions(wb_copy)
    assert len(dec) == 6 and (dec["decision"] == "edit").sum() == 1
    assert dec[dec["decision"] == "edit"]["t7_value"].iloc[0] == 1.5

    out = build_upload(dec, tmp_path / "upload.csv", "wide", "Worksheet Adjustments (7)")
    up = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(up.columns[:4]) == ["Loc", "DmdUnit", "DmdGroup", "Time"]
    assert (up["Time"] == "Worksheet Adjustments (7)").all()
    # every approved value appears in the wide file, in the right week column
    for r in dec.itertuples():
        col = f"{r.week.month}/{r.week.day}/{r.week.year % 100:02d}"
        row = up[(up["Loc"] == r.loc) & (up["DmdUnit"] == r.dmdunit)]
        assert float(row.iloc[0][col]) == pytest.approx(r.t7_value)

    long = build_upload(dec, tmp_path / "upload_long.csv", "long")
    assert len(pd.read_csv(long)) == 6


def test_edit_without_value_is_rejected(demo, tmp_path):
    _, _, ro, _ = demo
    wb_copy = tmp_path / "bad.xlsx"
    wb_copy.write_bytes(ro.workbook.read_bytes())
    wb = load_workbook(wb_copy)
    wb["Proposals"].cell(row=2, column=14, value="Edit")
    wb.save(wb_copy)
    with pytest.raises(ValueError, match="Edited T7"):
        read_decisions(wb_copy)


def test_ledger_marks_agent_authored_weeks(tmp_path):
    from override_agent.ledger import append
    led = tmp_path / "l.csv"
    append(led, [{"run_id": "r1", "run_date": "2026-11-15", "key": "D3230|1", "week": "2026-12-06", "t7_value": 3, "status": "proposed"},
                 {"run_id": "r1", "run_date": "2026-11-15", "key": "D3230|2", "week": "2026-12-06", "t7_value": 3, "status": "proposed"},
                 {"run_id": "a", "run_date": "2026-11-16", "key": "D3230|2", "week": "2026-12-06", "t7_value": 3, "status": "approved"}])
    assert load_agent_weeks(led) == {("D3230|2", date(2026, 12, 6))}     # only the approved one is "live"


def test_backtest_runs_and_level_correction_helps_on_biased_synthetic_data(demo):
    _, paths, _, _ = demo
    items, cw, _ = load_item_file(paths["item"], load_columns())
    summ, df = backtest_level(items, load_policy(), cw)
    assert summ["all"]["items"] > 50 and 0 < summ["touched_share"] < 1
    # synthetic truth has persistent forecast bias on ~40% of items, so the correction should reduce |bias|
    assert abs(summ["all"]["bias_adj"]) < abs(summ["all"]["bias_base"])
    grid = sweep(items, cw)
    assert len(grid) == 27 and grid["wape_gain_pts"].is_monotonic_decreasing
