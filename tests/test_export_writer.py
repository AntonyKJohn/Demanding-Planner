"""The final file must be the uploaded export with EVERY other cell untouched: only Type 7 cells change, plus the Total
(old Total - old Type 7 + new Type 7) unless recalc_total=False."""
import csv
from datetime import date, datetime, timedelta

import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font

from override_agent.export_writer import write_full_export
from override_agent.synthetic import make_demo_files

T7 = "Worksheet Adjustments (7)"


def rows(*items):
    """(loc, dmdunit, week, value) -> the frame upload_rows() returns."""
    return pd.DataFrame([{"key": "k", "loc": l, "dmdunit": u, "dmdgroup": "Total", "week": w, "t7_value": v} for l, u, w, v in items])


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    d = tmp_path_factory.mktemp("exp")
    p = make_demo_files(d, n_items=6, seed=7, random_ids=True)
    return p["by"]


def grid(path):
    ws = load_workbook(path).worksheets[0]
    return [[c.value for c in r] for r in ws.iter_rows()]


def t7_rows(g):
    return [i for i, r in enumerate(g) if r[3] == T7]


def first_item(path):
    g = grid(path)
    return g[1][0], g[1][1], g


# ====================================================================== Excel
def test_only_the_type_7_cells_change_and_every_item_is_kept(sample, tmp_path):
    loc, unit, g0 = first_item(sample)
    hdr = g0[0]
    wk = [j for j, h in enumerate(hdr) if j > 3][60]                       # some forecast week column
    week = pd.to_datetime(hdr[wk]).date()
    rep = write_full_export(sample, rows((loc, unit, week, 4.25)), tmp_path / "out.xlsx", recalc_total=False)
    g1 = grid(rep.path)
    assert rep.updated == 1 and rep.missing == [] and len(g1) == len(g0) and len(g1[0]) == len(g0[0])
    changed = [(i, j) for i in range(len(g0)) for j in range(len(g0[0])) if g0[i][j] != g1[i][j]]
    assert len(changed) == 1
    i, j = changed[0]
    assert g1[i][3] == T7 and g1[i][0] == loc and g1[i][1] == unit and j == wk and g1[i][j] == 4.25
    assert len({r[1] for r in g1[1:]}) == len({r[1] for r in g0[1:]}) == 6            # all six items still there
    assert [r[3] for r in g1] == [r[3] for r in g0]                                    # every row of every item still there


def test_several_items_and_weeks_and_existing_planner_values_elsewhere_survive(sample, tmp_path):
    g0 = grid(sample)
    units = sorted({(r[0], r[1]) for r in g0[1:]})
    hdr = g0[0]
    w = [pd.to_datetime(hdr[j]).date() for j in (62, 63, 64)]
    want = [(units[0][0], units[0][1], w[0], 1.5), (units[0][0], units[0][1], w[2], -2.0), (units[3][0], units[3][1], w[1], 0.0)]
    rep = write_full_export(sample, rows(*want), tmp_path / "o.xlsx", recalc_total=False)
    g1 = grid(rep.path)
    assert rep.updated == 3
    diff = {(i, j) for i in range(len(g0)) for j in range(len(g0[0])) if g0[i][j] != g1[i][j]}
    assert len(diff) == 3 and all(g1[i][3] == T7 for i, _ in diff)
    vals = sorted(g1[i][j] for i, j in diff)
    assert vals == [-2.0, 0.0, 1.5]                                                    # an explicit 0.0 clears a value


def test_no_approvals_gives_an_identical_copy(sample, tmp_path):
    rep = write_full_export(sample, rows(), tmp_path / "copy.xlsx")
    assert rep.updated == 0 and grid(rep.path) == grid(sample)


def test_formatting_is_preserved(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.append(["Loc", "DmdUnit", "DmdGroup", "Time", datetime(2026, 11, 22), datetime(2026, 11, 29)])
    ws.append(["L1", "0001-A", "Total", "Total History and Forecast", 10, 11])
    ws.append([None, None, None, T7, None, None])
    ws["A1"].font = Font(bold=True, color="FF0000")
    ws.column_dimensions["B"].width = 33
    ws["E3"].number_format = "#,##0.000"
    src = tmp_path / "s.xlsx"
    wb.save(src)
    rep = write_full_export(src, rows(("L1", "0001-A", date(2026, 11, 22), 3.0), ("L1", "0001-A", date(2026, 11, 29), 1.0)), tmp_path / "o.xlsx", recalc_total=False)
    out = load_workbook(rep.path).active
    assert out["E3"].value == 3.0 and out["F3"].value == 1.0 and out["E2"].value == 10      # real date headers, blanks below the block head
    assert out["A1"].font.bold and out["A1"].font.color.rgb == "00FF0000" and out.column_dimensions["B"].width == 33
    assert out["E3"].number_format == "#,##0.000"                                           # an existing number format is kept


def test_values_that_cannot_be_placed_are_reported_not_hidden(sample, tmp_path):
    loc, unit, g0 = first_item(sample)
    wk = pd.to_datetime(g0[0][62]).date()
    rep = write_full_export(sample, rows((loc, unit, wk, 2.0), (loc, "9999999-NOT THERE", wk, 5.0),
                                         (loc, unit, date(2031, 1, 6), 1.0)), tmp_path / "o.xlsx")
    assert rep.updated == 1 and len(rep.missing) == 2
    assert any("9999999-NOT THERE" in m for m in rep.missing) and any("not a column" in m for m in rep.missing)


def test_an_item_without_a_type_7_row_is_reported(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.append(["Loc", "DmdUnit", "DmdGroup", "Time", datetime(2026, 11, 22)])
    ws.append(["L1", "0001-A", "Total", "Total History and Forecast", 10])
    src = tmp_path / "s.xlsx"
    wb.save(src)
    rep = write_full_export(src, rows(("L1", "0001-A", date(2026, 11, 22), 3.0)), tmp_path / "o.xlsx")
    assert rep.updated == 0 and "no" in rep.missing[0] and grid(rep.path) == grid(src)


def test_a_file_without_the_expected_columns_is_refused_clearly(tmp_path):
    wb = Workbook()
    wb.active.append(["a", "b"])
    src = tmp_path / "bad.xlsx"
    wb.save(src)
    with pytest.raises(ValueError, match="Loc, DmdUnit, DmdGroup and Time"):
        write_full_export(src, rows(("L1", "u", date(2026, 11, 22), 1.0)), tmp_path / "o.xlsx")


# ====================================================================== CSV / TSV
@pytest.mark.parametrize("delim,suffix", [(",", ".csv"), ("\t", ".tsv")])
def test_csv_and_tsv_keep_every_other_field_and_the_delimiter(tmp_path, delim, suffix):
    src = tmp_path / f"s{suffix}"
    lines = [["Loc", "DmdUnit", "DmdGroup", "Time", "11/22/26", "11/29/26"],
             ["L1", "0001-A, WITH COMMA", "Total", "Total History and Forecast", "10.00", "11.00"],
             ["", "", "", T7, "", "2.00"],
             ["L2", "0002-B", "Total", "Total History and Forecast", "5.00", "6.00"],
             ["", "", "", T7, "", ""]]
    with open(src, "w", newline="") as fh:
        csv.writer(fh, delimiter=delim).writerows(lines)
    rep = write_full_export(src, rows(("L2", "0002-B", date(2026, 11, 22), 7.5), ("L1", "0001-A, WITH COMMA", date(2026, 11, 29), -1.0)),
                            tmp_path / f"o{suffix}", recalc_total=False)
    out = list(csv.reader(open(rep.path, newline=""), delimiter=delim))
    assert rep.updated == 2 and rep.path.suffix == suffix
    expected = [r[:] for r in lines]
    expected[4][4] = "7.50"
    expected[2][5] = "-1.00"
    assert out == expected                                                              # nothing else moved, even the comma inside a name


# ====================================================================== Total recalculated with the new Type 7
def test_csv_total_moves_by_the_change_in_type_7(tmp_path):
    src = tmp_path / "s.csv"
    lines = [["Loc", "DmdUnit", "DmdGroup", "Time", "11/22/26", "11/29/26"],
             ["D3230-KANSAS CITY/6I", "0001-A", "Total", "Total History and Forecast", "10.00", "11.00"],
             ["", "", "", T7, "", "2.00"],
             ["D3230-KANSAS CITY/6I", "0002-B", "Total", "Total History and Forecast", "5.00", "6.00"],
             ["", "", "", T7, "", ""]]
    with open(src, "w", newline="") as fh:
        csv.writer(fh).writerows(lines)
    rep = write_full_export(src, rows(("D3230-KANSAS CITY/6I", "0002-B", date(2026, 11, 22), 7.5),
                                      ("D3230-KANSAS CITY/6I", "0001-A", date(2026, 11, 29), -1.0)), tmp_path / "o.csv")
    out = list(csv.reader(open(rep.path, newline="")))
    assert rep.updated == 2 and rep.totals_updated == 2
    assert out[4][4] == "7.50" and out[3][4] == "12.50"                 # 5 - 0 + 7.5
    assert out[2][5] == "-1.00" and out[1][5] == "8.00"                 # 11 - 2 + (-1)
    assert out[1][4] == "10.00" and out[3][5] == "6.00"                 # weeks without a decision untouched


def test_excel_total_is_recalculated_and_nothing_else_moves(sample, tmp_path):
    loc, unit, g0 = first_item(sample)
    hdr = g0[0]
    wk = [j for j, h in enumerate(hdr) if j > 3][60]
    week = pd.to_datetime(hdr[wk]).date()
    rep = write_full_export(sample, rows((loc, unit, week, 4.25)), tmp_path / "out.xlsx")
    g1 = grid(rep.path)
    changed = {(i, j) for i in range(len(g0)) for j in range(len(g0[0])) if g0[i][j] != g1[i][j]}
    assert rep.totals_updated == 1 and len(changed) == 2 and {j for _, j in changed} == {wk}
    t7_row = next(i for i, _ in changed if g1[i][3] == T7)
    tot_row = next(i for i, _ in changed if g1[i][3] == "Total History and Forecast")
    old_t7 = g0[t7_row][wk] or 0.0
    assert g1[tot_row][wk] == pytest.approx(round(g0[tot_row][wk] - old_t7 + 4.25, 2))
