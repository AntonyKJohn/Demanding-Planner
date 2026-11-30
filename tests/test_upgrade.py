"""Agent Demanding Planner upgrade: market matching, onhand, SQL track record + weekly learning, per-week editing,
Total recalculation in the final file, pie-chart analytics, the 5-week dummy dataset."""
from datetime import date, timedelta

import pandas as pd
import pytest

from override_agent import app_core as core
from override_agent.adapters import load_by_export, load_item_file
from override_agent.config import load_columns, load_policy
from override_agent.db import TrackDB, apply_learnings, compute_learnings
from override_agent.synthetic import DemoWorld, make_five_week_dataset
from override_agent.util import market_code

COLS = load_columns()


# ====================================================================== market matching
@pytest.mark.parametrize("raw,code", [("D3230-KANSAS CITY/6I", "D3230"), ("d3230", "D3230"), (" D3230 ", "D3230"),
                                      ("3230", "D3230"), ("KC-D3230/6I", "D3230"), ("D32301", ""), ("XD3230", ""),
                                      ("", ""), (3230.0, "D3230")])
def test_market_code_is_d_plus_four_digits(raw, code):
    assert market_code(raw) == code


def test_loc_and_market_join_on_the_d_code_and_bad_rows_are_flagged(tmp_path):
    wk = ["11/22/26", "11/29/26"]
    by = pd.DataFrame([
        {"Loc": "D3230-KANSAS CITY/6I", "DmdUnit": "1000001-A", "DmdGroup": "Total", "Time": "Total History and Forecast", wk[0]: 5, wk[1]: 6},
        {"Loc": "D3230-KANSAS CITY/6I", "DmdUnit": "1000001-A", "DmdGroup": "Total", "Time": "Worksheet Adjustments (7)", wk[0]: None, wk[1]: 1},
        {"Loc": "KANSAS CITY", "DmdUnit": "1000002-B", "DmdGroup": "Total", "Time": "Total History and Forecast", wk[0]: 5, wk[1]: 6},
        {"Loc": "D1120-DALLAS/2B", "DmdUnit": "1000001-A", "DmdGroup": "Total", "Time": "Total History and Forecast", wk[0]: 9, wk[1]: 9},
    ])
    items, iss = load_by_export(by, COLS)
    assert set(items) == {"D3230|1000001", "D1120|1000001"}               # same item in two markets = two keys
    assert items["D3230|1000001"].data["t7"].tolist() == [pytest.approx(float("nan"), nan_ok=True), 1.0]
    assert any(i.source == "market_match" and "KANSAS CITY" in i.message for i in iss.issues)


def test_item_file_market_is_normalised_and_onhand_is_read():
    from fixtures import real_clean_item_rows
    raw = real_clean_item_rows()
    raw.loc[0, "market"] = " d3230 "
    raw.loc[1, "market"] = "NOT A MARKET"
    df, _, iss = load_item_file(raw, COLS)
    assert set(df["market"]) == {"D3230"} and len(df) == len(raw) - 1
    assert any(i.source == "market_match" for i in iss.issues)
    assert df["on_hand"].notna().all()                                     # read from the 'onhand' column


# ====================================================================== per-week decisions
def _view(tmp_path, n=30, seed=4):
    w = DemoWorld(n, seed, n_markets=2)
    p = w.cycle_files(tmp_path / "in", date(2026, 11, 15))
    ws = core.open_workspace(tmp_path / "ws")
    res = core.run_weekly(p["item"], p["by"], ws)
    return ws, core.load_run(res.run_dir)


def test_set_cell_rules(tmp_path):
    store = core.DecisionStore(tmp_path)
    assert core.set_cell(store, "a", "Approve", 2.0, 2.0) and store.get("a") == {"decision": "approve", "value": None}
    assert core.set_cell(store, "a", "Approve", 3.5, 2.0) and store.get("a") == {"decision": "edit", "value": 3.5}
    assert core.set_cell(store, "a", "Reject", 3.5, 2.0) and store.get("a")["decision"] == "reject"
    assert core.set_cell(store, "a", None, 2.0, 2.0) and store.get("a") is None
    assert core.set_cell(store, "b", None, 1.25, 2.0) and store.get("b") == {"decision": "edit", "value": 1.25}
    assert not core.set_cell(store, "c", "Approve", 0.0, 0.0, existing=0.0, agent_row=False)   # nothing typed on a free week
    assert core.set_cell(store, "c", None, 4.0, 0.0, existing=0.0, agent_row=False) and store.get("c")["value"] == 4.0
    assert core.cell_state(store, "b", 2.0) == ("Approve", 1.25) and core.cell_state(store, "zz", 2.0) == ("", 2.0)


def test_week_grid_edits_each_week_independently_and_feeds_the_files(tmp_path):
    ws, v = _view(tmp_path)
    keys = list(dict.fromkeys(v.proposals["key"]))
    grid, offs = core.week_grid(v, keys)
    assert offs == [1, 2, 3, 4] and len(grid) == len(keys) and grid["market"].nunique() == 2
    g = grid.set_index("key")
    key = keys[0]
    agent_wks = [k for k in offs if g.at[key, f"wk{k}_agent"]]
    after = g.copy()
    after.at[key, f"wk{agent_wks[0]}_dec"] = "Reject"
    if len(agent_wks) > 1:
        after.at[key, f"wk{agent_wks[1]}_t7"] = 7.77
    free = [k for k in offs if not g.at[key, f"wk{k}_agent"]]
    if free:
        after.at[key, f"wk{free[0]}_t7"] = float(g.at[key, f"wk{free[0]}_exist"]) + 2.0
    n = core.apply_week_grid(v.store, g, after, offs)
    assert n == 1 + (len(agent_wks) > 1) + bool(free)
    v = core.load_run(v.run_dir)
    df = core.decisions_frame(v.proposals, v.store)
    mine = df[df["key"] == key].set_index("week")
    assert mine.at[g.at[key, f"wk{agent_wks[0]}_date"], "decision"] == "Reject"
    if len(agent_wks) > 1:
        assert mine.at[g.at[key, f"wk{agent_wks[1]}_date"], "final_t7"] == 7.77
    if free:
        assert "MANUAL" in mine.at[g.at[key, f"wk{free[0]}_date"], "reasons"]
    out = core.save_and_sync(ws, v)
    up = core.upload_rows(v)
    assert len(up) == (len(agent_wks) > 1) + bool(free) and out["full_export_missing"] == []
    s = core.summarize_decisions(df)
    assert s["to_load"] == len(up)


# ====================================================================== SQL track record + learning loop
def test_track_record_and_learning_shrink_a_segment_planners_keep_halving(tmp_path):
    world = DemoWorld(60, 12)
    ws = core.open_workspace(tmp_path / "ws")
    agent_t7 = {}
    for k in range(3):
        cw = date(2026, 11, 1) + timedelta(weeks=k)
        p = world.cycle_files(tmp_path / "in", cw, agent_t7)
        v = core.load_run(core.run_weekly(p["item"], p["by"], ws).run_dir)
        for r in v.proposals.itertuples():                     # planners keep half of the engine's move, every time
            eng = r.engine_t7 if r.engine_t7 == r.engine_t7 else r.proposed_t7
            v.store.set(r.row_id, "edit", round(r.existing_t7 + 0.5 * (eng - r.existing_t7), 2))
        v.store.save()
        core.save_and_sync(ws, v)
        for r in core.upload_rows(v).itertuples():
            agent_t7[(r.key.split("|")[1], r.week)] = r.t7_value
    db = ws.db()
    c = db.counts()
    assert c["runs"] == 3 and c["decisions"] > 0 and c["actuals"] > 0 and c["forecasts"] > c["proposals"]
    tr = db.track_record(["cycle_week"])
    assert len(tr) >= 1 and {"wape_system", "wape_agent", "wape_final", "gain_pts_agent"} <= set(tr.columns)
    pats = db.decision_patterns(["category"])
    assert pats["kept_share"].between(0.4, 0.6).all()             # measured against the engine's own value
    lr = pd.read_csv(v.run_dir / "learning.csv")
    assert (lr["scale"] < 0.999).any() and lr.loc[lr["scale"] < 0.999, "scale"].between(0.5, 0.6).all()
    w = v.weeks[v.weeks["changed"]]
    scaled = w[w["learn_scale"] < 0.999]
    assert len(scaled) and scaled["reasons"].str.contains("LEARNED:x").all()
    moved = (scaled["proposed_t7"] - scaled["existing_t7"]).abs()
    assert (moved <= (scaled["engine_t7"] - scaled["existing_t7"]).abs() + 0.011).all()   # learning never enlarges a move
    assert (v.run_dir / "track_record.json").exists()


def test_learning_only_uses_earlier_cycles_and_needs_enough_history(tmp_path):
    db = TrackDB(f"sqlite:///{tmp_path / 't.sqlite'}")
    cfg = load_policy().learning
    assert compute_learnings(db, date(2026, 11, 15), cfg) == {}
    from types import SimpleNamespace as NS
    res = [NS(market="D3230", pim_class="DAIRY", confidence="HIGH", flags=[], weeks=[], changed_weeks=[], status="PROPOSED")]
    assert apply_learnings(res, {}, cfg, load_policy(), lambda r: (r.market, r.pim_class)) == 0


# ====================================================================== analytics (pies)
def test_direction_classes_and_pie_frames(tmp_path):
    ws, v = _view(tmp_path, 40, 9)
    a = core.analytics_frame(v, "run")
    assert len(a) and {"market", "category", "sales", "forecast", "error", "abs_error", "week"} <= set(a.columns)
    cls = core.classify_direction(a, 0.8, 0.10)
    assert set(cls["direction"]) <= set(core.DIRECTION_ORDER) and len(cls) == a["key"].nunique()
    fake = pd.DataFrame({"key": ["u"] * 5 + ["o"] * 5 + ["m"] * 4 + ["a"] * 2,
                         "error": [-1] * 5 + [2] * 5 + [1, -1, 1, -1] + [0.1, -0.1],
                         "sales": [10] * 16})
    fake["abs_error"] = fake["error"].abs()
    got = core.classify_direction(fake, 0.8, 0.05).set_index("key")["direction"].to_dict()
    assert got == {"u": "Consistently under", "o": "Consistently over", "m": "Mixed", "a": "Accurate"}
    pf = core.pie_frame(pd.DataFrame({"c": list("abcdefghij"), "v": range(1, 11)}), "c", "v", top_n=3)
    assert list(pf["label"]) == ["j", "i", "h", "Other"] and pf["share"].sum() == pytest.approx(1.0)


# ====================================================================== 5-week dummy dataset
def test_five_week_dataset_runs_end_to_end(tmp_path):
    sets = make_five_week_dataset(tmp_path / "fw", n_markets=3, items_per_market=8, seed=3)
    assert [s["week"] for s in sets] == [date(2026, 11, 1) + timedelta(weeks=k) for k in range(5)]
    first = pd.read_excel(sets[0]["item"])
    assert "onhand" in first.columns and (first["onhand"] == 0).any() and first["market"].nunique() == 3
    by = pd.read_excel(sets[0]["by"])
    assert by["Loc"].dropna().str.match(r"^D\d{4}-").all()
    last = pd.read_excel(sets[-1]["by"])
    assert last["Time"].eq("Worksheet Adjustments (7)").any()
    ws = core.open_workspace(tmp_path / "ws")
    for s in sets:
        res = core.run_weekly(s["item"], s["by"], ws)
        v = core.load_run(res.run_dir)
        core.bulk_set(v.store, list(v.proposals["row_id"])[:10], "approve")
        core.save_and_sync(ws, v)
    assert ws.db().counts()["runs"] == 5 and len(ws.db().track_record(["market"])) == 3
    assert (tmp_path / "fw" / "README.md").exists()


def test_streaming_excel_writer_gives_the_same_values(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    from override_agent import export_writer as ew
    from override_agent.synthetic import make_demo_files
    p = make_demo_files(tmp_path / "in", n_items=6, seed=7, random_ids=True)
    g = [[c.value for c in r] for r in load_workbook(p["by"]).worksheets[0].iter_rows()]
    loc, unit = g[1][0], g[1][1]
    week = pd.to_datetime(g[0][64]).date()
    rows = pd.DataFrame([{"key": "k", "loc": loc, "dmdunit": unit, "dmdgroup": "Total", "week": week, "t7_value": 2.5}])
    normal = ew.write_full_export(p["by"], rows, tmp_path / "a.xlsx")
    monkeypatch.setattr(ew, "STREAM_EXCEL_BYTES", 0)
    streamed = ew.write_full_export(p["by"], rows, tmp_path / "b.xlsx")
    va = [[c.value for c in r] for r in load_workbook(normal.path).worksheets[0].iter_rows()]
    vb = [[c.value for c in r] for r in load_workbook(streamed.path).worksheets[0].iter_rows()]
    assert (normal.updated, normal.totals_updated) == (streamed.updated, streamed.totals_updated) == (1, 1)
    assert va == vb
