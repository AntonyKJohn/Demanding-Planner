"""The 6-item random test: random demand, random forecast, raw files -> combine -> next 4 weeks."""
import re
from datetime import date, timedelta

import pandas as pd
import pytest
from click.testing import CliRunner

from override_agent.adapters import load_by_export, load_item_file
from override_agent.cli import main
from override_agent.config import load_columns
from override_agent.pipeline import run_cycle
from override_agent.synthetic import make_demo_files

NEXT_4 = [date(2026, 11, 15) + timedelta(weeks=k) for k in (1, 2, 3, 4)]


@pytest.fixture(scope="module")
def six(tmp_path_factory):
    d = tmp_path_factory.mktemp("six")
    paths = make_demo_files(d / "in", n_items=6, seed=7)
    ro = run_cycle(paths["item"], paths["by"], d / "out", ledger_path=d / "led.csv", snapshot_dir=d / "snap")
    return d, paths, ro


def test_exactly_two_files_go_into_the_run(six):
    _, paths, ro = six
    assert set(ro.input_paths) == {paths["item"], paths["by"]}
    snap = list((six[0] / "snap" / "2026-11-15").iterdir())
    assert sorted(p.name for p in snap) == sorted([paths["item"].name, paths["by"].name])


def test_the_clean_file_is_small_and_plain(six):
    _, paths, _ = six
    clean = pd.read_excel(paths["item"])
    raw = pd.read_excel(paths["raw_item"])
    assert len(clean) == 6 and len(clean.columns) < len(raw.columns) / 2
    assert all(re.fullmatch(r"[a-z]+", c) for c in clean.columns)
    assert clean["onhand"].notna().all()                              # inventory present and named exactly "onhand"
    assert {"periodforecast", "periodsales", "periodabsoluteerror"} <= set(clean.columns)   # accuracy merged in


def test_six_items_have_random_values_and_a_random_forecast(six):
    _, paths, _ = six
    clean = pd.read_excel(paths["item"])
    sales = clean[[c for c in clean.columns if c.startswith("sales")]]
    assert sales.nunique().min() > 1                                   # different numbers per item
    by, _ = load_by_export(paths["by"], load_columns())
    tot = pd.DataFrame({k: b.data["total"] for k, b in by.items()})
    assert tot.loc[NEXT_4].nunique().min() > 1
    assert len(by) == 6


def test_every_proposal_is_in_the_next_four_weeks(six):
    _, _, ro = six
    weeks = ro.weeks_df
    assert len(weeks) > 0
    assert set(weeks["week"]) <= set(NEXT_4)
    assert set(weeks["offset"]) <= {1, 2, 3, 4}
    for r in ro.results:
        if r.status != "SKIPPED":
            assert [w.week for w in r.weeks] == NEXT_4                # all four weeks considered for each eligible item


def test_changes_respect_the_guardrails(six):
    _, _, ro = six
    ch = ro.weeks_df[ro.weeks_df["changed"]]
    assert len(ch) > 0
    assert (ch["new_total"] >= 0).all()
    assert (ch["proposed_t7"].abs() <= 0.60 * (ch["current_total"] - ch["existing_t7"]).clip(lower=1) + 0.011).all()


def test_the_run_is_repeatable(six, tmp_path):
    _, paths, ro = six
    again = run_cycle(paths["item"], paths["by"], tmp_path / "out", write=False)
    a = ro.weeks_df[["key", "week", "proposed_t7"]].reset_index(drop=True)
    b = again.weeks_df[["key", "week", "proposed_t7"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_demo_command_prints_each_item_and_week(tmp_path):
    r = CliRunner().invoke(main, ["demo", "--out-dir", str(tmp_path / "demo")])
    assert r.exit_code == 0, r.output
    assert r.output.count("DEMO ITEM") >= 6
    assert all(f"{w:%m/%d}" in r.output for w in NEXT_4)
    assert "proposed T7" in r.output
