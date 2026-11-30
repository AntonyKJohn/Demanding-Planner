import json
from datetime import date, timedelta

import pandas as pd
import pytest

from override_agent import app_core as core
from override_agent import ledger as L
from override_agent.adapters import write_clean_file
from override_agent.outputs import read_all_decisions
from override_agent.synthetic import DemoWorld, make_demo_files
from override_agent.adapters.item_file import read_table

from fixtures import real_raw_item_rows


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("appcore")
    paths = make_demo_files(d / "in", n_items=60, seed=5, random_forecast=False)
    ws = core.open_workspace(d / "ws")
    steps = []
    res = core.run_weekly(paths["item"], paths["by"], ws, progress=steps.append)
    return d, paths, ws, res, steps


def fresh_view(run):
    return core.load_run(run[3].run_dir)


# ====================================================================== the two uploads
def test_clean_master_is_used_as_is(run):
    m = core.load_master(run[1]["item"])
    assert m.kind == "clean" and len(m.clean) == 60 and "used as is" in m.notes[0]


def test_master_with_original_headers_and_accuracy_columns_is_converted():
    raw = real_raw_item_rows().copy()
    raw["FORECAST"], raw["SALES"], raw["ABS ERROR"] = [300, 1200, 50], [250, 1250, 50], [60, 125, 0]
    m = core.load_master(raw)
    assert m.kind == "converted" and "onhand" in m.clean.columns
    assert m.clean["periodforecast"].tolist() == [300, 1200, 50]
    assert any("accuracy columns" in n for n in m.notes)
    no_acc = core.load_master(real_raw_item_rows())
    assert no_acc.kind == "converted" and any("No forecast-accuracy columns" in n for n in no_acc.notes)


def test_master_missing_required_columns_is_rejected_with_plain_words():
    raw = real_raw_item_rows().drop(columns=["Lead Tm Dys"])
    m = core.load_master(raw)
    assert m.kind == "invalid" and "missing columns" in m.notes[0] and "leadtimedays" in m.notes[0]


def test_export_check(run, tmp_path):
    info, iss = core.check_export(run[1]["by"])
    assert info["items"] == 60 and info["first_week"] < info["last_week"] and not iss.has_errors
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1]}).to_csv(bad, index=False)
    info2, iss2 = core.check_export(bad)
    assert not info2 and iss2.has_errors


def test_run_with_unusable_files_raises_input_error(tmp_path, run):
    ws = core.open_workspace(tmp_path / "ws")
    bad = tmp_path / "m.csv"
    real_raw_item_rows().drop(columns=["Shelf Life"]).to_csv(bad, index=False)
    with pytest.raises(core.InputError) as e:
        core.run_weekly(bad, run[1]["by"], ws)
    assert "missing columns" in str(e.value)
    notby = tmp_path / "x.csv"
    pd.DataFrame({"foo": [1]}).to_csv(notby, index=False)
    with pytest.raises(core.InputError) as e2:
        core.run_weekly(run[1]["item"], notby, ws)
    assert "forecast export" in str(e2.value)


# ====================================================================== the run
def test_run_reports_progress_and_writes_everything(run):
    _, _, ws, res, steps = run
    assert not res.stopped and res.cycle == date(2026, 11, 15)
    assert steps[0].startswith("Checking the item level data") and any("Writing the planner Excel" in s for s in steps)
    for f in ("items.csv", "item_weeks.csv", "run_report.json", "by_long.csv", "agent/briefing.md", "agent/agent_review.json"):
        assert (res.run_dir / f).exists(), f
    assert next(res.run_dir.glob("planner_review_*.xlsx")).exists()
    assert (res.run_dir / "final").exists() and core.list_runs(ws)[0][0] == res.cycle


def test_proposals_frame_has_what_a_planner_needs(run):
    v = fresh_view(run)
    p = v.proposals
    assert len(p) > 20 and p["row_id"].is_unique
    assert {"item", "desc", "week", "current_total", "existing_t7", "proposed_t7", "confidence", "reasons",
            "explanation", "agent_flag", "pim_class"} <= set(p.columns)
    assert (p["proposed_t7"] != p["existing_t7"]).all()                         # changed rows only
    assert p["desc"].str.startswith("DEMO ITEM").all()                           # description comes from Blue Yonder
    rank = p["confidence"].map({"HIGH": 0, "MED": 1, "LOW": 2})
    assert rank.is_monotonic_increasing                                          # most confident first


# ====================================================================== decisions
def test_final_numbers_follow_the_decision():
    assert core.final_t7(3.5, "Approve", None) == 3.5
    assert core.final_t7(3.5, "Edit", 2.0) == 2.0
    assert pd.isna(core.final_t7(3.5, "Edit", float("nan"))) and pd.isna(core.final_t7(3.5, "Reject", None))
    assert pd.isna(core.final_t7(3.5, "", None))


def _edited(shown, **changes):
    e = shown[["decision", "edited_t7"]].copy()
    for rid, (dec, val) in changes.items():
        e.at[rid, "decision"], e.at[rid, "edited_t7"] = dec, val
    return e


def test_editor_changes_are_saved_with_sensible_rules(tmp_path, run):
    v = fresh_view(run)
    v.store.path = tmp_path / "decisions.json"
    v.store.data = {}
    shown = core.decisions_frame(v.proposals, v.store).set_index("row_id")
    a, b, c, d, e = list(shown.index[:5])
    pe = round(float(shown.at[e, "proposed_t7"]), 2)
    changes = {a: ("Approve", None), b: ("Edit", 1.25), c: (None, 9.0),          # typing a number without choosing Edit -> Edit
               d: ("Reject", 7.0),                                                # a number on a Reject is ignored
               e: ("Edit", pe)}                                                   # "edit" to the very same number -> just Approve
    n = core.apply_editor(v.store, shown, _edited(shown, **changes))
    assert n == 5
    assert v.store.get(a) == {"decision": "approve", "value": None}
    assert v.store.get(b) == {"decision": "edit", "value": 1.25}
    assert v.store.get(c) == {"decision": "edit", "value": 9.0}
    assert v.store.get(d) == {"decision": "reject", "value": None}
    assert v.store.get(e) == {"decision": "approve", "value": None}
    assert json.loads(v.store.path.read_text())[b]["value"] == 1.25                 # persisted
    # nothing changed -> nothing saved; clearing a decision removes it
    shown2 = core.decisions_frame(v.proposals, v.store).set_index("row_id")
    assert core.apply_editor(v.store, shown2, shown2[["decision", "edited_t7"]]) == 0
    assert core.apply_editor(v.store, shown2, _edited(shown2, **{a: ("", None)})) == 1 and v.store.get(a) is None


def test_edit_without_a_number_is_not_usable_yet(tmp_path, run):
    v = fresh_view(run)
    v.store.path, v.store.data = tmp_path / "d.json", {}
    shown = core.decisions_frame(v.proposals, v.store).set_index("row_id")
    rid = shown.index[0]
    core.apply_editor(v.store, shown, _edited(shown, **{rid: ("Edit", None)}))
    df = core.decisions_frame(v.proposals, v.store)
    s = core.summarize_decisions(df)
    assert s["edited"] == 1 and s["edit_needs_value"] == 1 and s["to_load"] == 0
    assert core.upload_rows(v).empty or rid not in set(core.upload_rows(v)["key"] + "|")


def test_bulk_actions_and_summary(tmp_path, run):
    v = fresh_view(run)
    v.store.path, v.store.data = tmp_path / "d.json", {}
    ids = list(v.proposals["row_id"])
    assert core.bulk_set(v.store, ids[:10], "approve") == 10 and core.bulk_set(v.store, ids[10:13], "reject") == 3
    s = core.summarize_decisions(core.decisions_frame(v.proposals, v.store))
    assert (s["approved"], s["rejected"], s["to_load"]) == (10, 3, 10) and s["undecided"] == s["rows"] - 13
    assert core.bulk_set(v.store, ids[:5], None) == 5 and v.store.counts()["approve"] == 5


# ====================================================================== ledger + final files stay in step with the screen
def test_ledger_and_final_files_follow_every_change(tmp_path_factory, run):
    d = tmp_path_factory.mktemp("sync")
    paths = make_demo_files(d / "in", n_items=40, seed=6, random_forecast=False)
    ws = core.open_workspace(d / "ws")
    res = core.run_weekly(paths["item"], paths["by"], ws)
    v = core.load_run(res.run_dir)
    ids = list(v.proposals["row_id"])

    core.bulk_set(v.store, ids[:3], "approve")
    v.store.set(ids[3], "edit", 1.5)
    v.store.set(ids[4], "reject")
    v.store.set(ids[5], "edit", None)                                       # no number yet: must not reach the ledger
    out = core.save_and_sync(ws, v)
    assert out["ledger_rows"] == 5
    rows = L.read(ws.ledger)
    decided = {(r["key"], r["week"]): (r["status"], float(r["t7_value"])) for r in rows if r["status"] != "proposed"}
    assert sorted(s for s, _ in decided.values()) == ["approved", "approved", "approved", "edited", "rejected"]
    assert core.save_and_sync(ws, v)["ledger_rows"] == 0                     # no change -> nothing appended

    live = L.load_agent_weeks(ws.ledger)
    assert len(live) == 4                                                    # 3 approved + 1 edited; the reject is not live

    # the upload CSV has exactly the approved/edited rows with the final numbers
    up = pd.read_csv(out["upload_csv"])
    assert up.shape[0] == len(core.upload_rows(v).groupby(["loc", "dmdunit"])) and up["Time"].eq("Worksheet Adjustments (7)").all()
    vals = up.drop(columns=["Loc", "DmdUnit", "DmdGroup", "Time"]).stack().tolist()
    expected = core.upload_rows(v)["t7_value"].tolist()
    assert sorted(vals) == pytest.approx(sorted(expected)) and len(vals) == 4

    # change of mind: approve -> reject, and clear one -> 'withdrawn'
    v.store.set(ids[0], "reject")
    v.store.clear(ids[1])
    assert core.save_and_sync(ws, v)["ledger_rows"] == 2
    latest = L.latest_decisions(ws.ledger)
    k0, w0 = core.split_row_id(ids[0])
    k1, w1 = core.split_row_id(ids[1])
    assert latest[(v.cycle, k0, w0)][0] == "rejected" and latest[(v.cycle, k1, w1)][0] == "withdrawn"
    assert len(L.load_agent_weeks(ws.ledger)) == 2

    # the final Excel recalculates and agrees
    from openpyxl import load_workbook
    wb = load_workbook(out["final_excel"])
    assert wb.sheetnames == ["Summary", "Decisions", "Upload"]
    assert wb["Decisions"]["I2"].value.startswith("=IF(G2=")                 # formulas, not pasted numbers


def test_planner_workbook_with_decisions_matches_the_final_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("wb")
    paths = make_demo_files(d / "in", n_items=40, seed=8, random_forecast=False)
    ws = core.open_workspace(d / "ws")
    res = core.run_weekly(paths["item"], paths["by"], ws)
    v = core.load_run(res.run_dir)
    ids = list(v.proposals["row_id"])
    core.bulk_set(v.store, ids[:4], "approve")
    v.store.set(ids[4], "edit", 2.25)
    v.store.set(ids[5], "reject")
    v.store.save()
    data = core.workbook_with_decisions(v)
    path = d / "wb.xlsx"
    path.write_bytes(data)
    from openpyxl import load_workbook
    assert load_workbook(path)["Proposals"]["H2"].value == "=E2-F2+G2"        # the workbook's own formulas survive
    allrows = read_all_decisions(path)                                       # the same reader the command line uses
    assert sorted(allrows["decision"]) == ["approve"] * 4 + ["edit", "reject"]
    mine = core.upload_rows(v).set_index(["key", "week"])["t7_value"].to_dict()
    theirs = allrows[allrows["decision"] != "reject"].set_index(["key", "week"])["t7_value"].to_dict()
    assert mine == pytest.approx(theirs)


# ====================================================================== running the same week twice
def test_rerun_of_the_same_week_keeps_unchanged_decisions_and_withdraws_stale_ones(tmp_path_factory):
    d = tmp_path_factory.mktemp("rerun")
    paths = make_demo_files(d / "in", n_items=40, seed=9, random_forecast=False)
    ws = core.open_workspace(d / "ws")
    first = core.run_weekly(paths["item"], paths["by"], ws)
    v = core.load_run(first.run_dir)
    ids = list(v.proposals["row_id"])
    core.bulk_set(v.store, ids, "approve")
    core.save_and_sync(ws, v)
    n_first = len(ids)

    # same files again: every decision survives
    again = core.run_weekly(paths["item"], paths["by"], ws)
    assert again.carried_over == n_first and again.withdrawn == 0
    assert len(core.load_run(again.run_dir).store.data) == n_first
    assert len(list(ws.outputs.glob("2026-11-15_prev_*"))) == 1 and len(core.list_runs(ws)) == 1   # old run set aside

    # corrected master data: sales of the first items change, so their proposals change
    master = read_table(paths["item"])
    for c in ("salesoneweekago", "salestwoweeksago", "salesthreeweeksago"):
        master.loc[:9, c] = master.loc[:9, c] * 3 + 5
    changed = write_clean_file(master, d / "fixed.xlsx")
    third = core.run_weekly(changed, paths["by"], ws)
    assert 0 < third.carried_over < n_first and third.withdrawn > 0
    assert third.carried_over + third.withdrawn == n_first
    latest = L.latest_decisions(ws.ledger)
    live_now = {(k, w) for (c, k, w), (s, _v) in latest.items() if s in ("approved", "edited")}
    kept = {core.split_row_id(r) for r in core.load_run(third.run_dir).store.data}
    assert live_now == kept                                                  # nothing stale stays live


# ====================================================================== charts, history, track record
def test_item_series_for_the_chart(run):
    v = fresh_view(run)
    key = v.proposals["key"].iloc[0]
    s = core.item_series(v, key)
    assert {"Actual sales", "Current forecast", "Last year", "With agent change"} <= set(s.columns)
    assert s["Actual sales"].notna().sum() >= 5 and s["With agent change"].notna().sum() >= 1


def test_second_week_brings_the_track_record_and_the_decisions_it_needs(tmp_path_factory):
    d = tmp_path_factory.mktemp("two")
    world = DemoWorld(60, 12)
    ws = core.open_workspace(d / "ws")
    cycles = [date(2026, 11, 1) + timedelta(weeks=k) for k in range(3)]
    agent_t7 = {}
    for cw in cycles:
        p = world.cycle_files(d / "in", cw, agent_t7)
        res = core.run_weekly(p["item"], p["by"], ws)
        v = core.load_run(res.run_dir)
        if cw == cycles[0]:
            assert v.outcomes is None or not v.outcomes.get("arms")           # nothing to score yet
        ids = list(v.proposals["row_id"])
        core.bulk_set(v.store, ids[:15], "approve")
        core.bulk_set(v.store, ids[15:20], "reject")
        core.save_and_sync(ws, v)
        for r in core.upload_rows(v).itertuples():
            agent_t7[(r.key.split("|")[1], r.week)] = r.t7_value
    last = core.load_run(core.list_runs(ws)[0][1])
    assert last.outcomes and last.outcomes["arms"]["agent_proposed"]["acted"]["rows"] > 0
    acc = last.outcomes["acceptance"]
    assert acc["rejected"] > 0 and acc["approved"] > 0
    assert "Outcome tracking" in last.outcome_brief


# ====================================================================== the final file is the uploaded export, Type 7 row changed
def _cells(path):
    from openpyxl import load_workbook
    return [[c.value for c in r] for r in load_workbook(path).worksheets[0].iter_rows()]


def test_the_final_file_is_the_uploaded_export_with_type_7_and_total_changed(tmp_path_factory):
    d = tmp_path_factory.mktemp("full")
    paths = make_demo_files(d / "in", n_items=30, seed=14, random_forecast=False)
    ws = core.open_workspace(d / "ws")
    res = core.run_weekly(paths["item"], paths["by"], ws)
    v = core.load_run(res.run_dir)
    assert v.source_export is not None and v.source_export.name == paths["by"].name         # a copy of the upload travels with the run
    src = _cells(paths["by"])
    ids = list(v.proposals["row_id"])
    core.bulk_set(v.store, ids[:6], "approve")
    v.store.set(ids[6], "edit", 3.75)
    v.store.set(ids[7], "reject")
    out = core.save_and_sync(ws, v)
    full = out["full_export"]
    assert full.name == f"{paths['by'].stem}_with_type7.xlsx" and out["full_export_missing"] == []

    got = _cells(full)
    changed = {(i, j) for i in range(len(src)) for j in range(len(src[0])) if src[i][j] != got[i][j]}
    assert len(got) == len(src)                                              # every item, every row, still there
    assert {r[1] for r in got[1:]} == {r[1] for r in src[1:]} and len({r[1] for r in got[1:]}) == 30
    expected = core.upload_rows(v)
    t7_cells = {(i, j) for i, j in changed if got[i][3] == "Worksheet Adjustments (7)"}
    tot_cells = {(i, j) for i, j in changed if got[i][3] == "Total History and Forecast"}
    assert len(t7_cells) == len(tot_cells) == len(expected) == 7              # 6 approved + 1 edited; the reject changed nothing
    assert changed == t7_cells | tot_cells                                    # only the Type 7 row and the Total row moved
    assert sorted(got[i][j] for i, j in t7_cells) == pytest.approx(sorted(expected["t7_value"]))
    for i, j in t7_cells:                                                     # Total = old Total - old Type 7 + new Type 7
        ti = max(r for r, c in tot_cells if c == j and r < i)
        assert got[ti][j] == pytest.approx(round(src[ti][j] - (src[i][j] or 0) + got[i][j], 2), abs=0.011)

    # change of mind: the file is rebuilt from the ORIGINAL upload, so a taken-back decision restores the original cell
    v.store.set(ids[0], "reject")
    core.save_and_sync(ws, v)
    again = _cells(core.write_final_files(v)["full_export"])
    assert len({(i, j) for i in range(len(src)) for j in range(len(src[0])) if src[i][j] != again[i][j]}) == 12
    core.bulk_set(v.store, ids, None)
    core.save_and_sync(ws, v)
    assert _cells(next((v.run_dir / "final").glob("*_with_type7.xlsx"))) == src          # nothing decided -> identical to the input


def test_command_line_build_upload_can_also_write_the_full_copy(tmp_path_factory):
    from click.testing import CliRunner
    from openpyxl import load_workbook
    from override_agent.cli import main
    d = tmp_path_factory.mktemp("cli")
    paths = make_demo_files(d / "in", n_items=20, seed=15, random_forecast=False)
    ws = core.open_workspace(d / "ws")
    res = core.run_weekly(paths["item"], paths["by"], ws)
    wb_path = d / "reviewed.xlsx"
    wb_path.write_bytes(core.workbook_with_decisions(_decided(core.load_run(res.run_dir), 3)))
    r = CliRunner().invoke(main, ["build-upload", str(wb_path), "--ledger", str(d / "l.csv"), "--source-export", str(paths["by"])])
    assert r.exit_code == 0, r.output
    full = d / f"{paths['by'].stem}_with_type7.xlsx"
    assert full.exists() and "Full copy" in r.output and "(3 cells, 3 totals recalculated)" in r.output
    src, got = _cells(paths["by"]), _cells(full)
    assert sum(src[i][j] != got[i][j] for i in range(len(src)) for j in range(len(src[0]))) == 6     # 3 Type 7 + 3 Totals


def _decided(view, n):
    core.bulk_set(view.store, list(view.proposals["row_id"])[:n], "approve")
    return view
