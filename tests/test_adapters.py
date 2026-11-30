import re
from datetime import date

import pandas as pd
import pytest
from click.testing import CliRunner

from override_agent.adapters import (check_decomposition, load_by_export, load_item_file, prepare_item_file,
                                     write_clean_file)
from override_agent.cli import main
from override_agent.config import load_columns

from fixtures import (CW, cheesecake_by_export, matching_fa_rows, real_clean_item_rows, real_fa_rows,
                      real_raw_item_rows)

COLS = load_columns()


# ================================================================== the combine step (raw item file + raw accuracy -> one clean file)
def test_clean_file_has_only_lowercase_letter_headers_except_on_hand():
    df, issues, info = prepare_item_file(real_raw_item_rows(), matching_fa_rows(), COLS)
    assert not issues.has_errors
    bad = [c for c in df.columns if not re.fullmatch(r"[a-z]+", c)]
    assert bad == []                                                   # no spaces, digits, underscores or symbols
    assert "onhand" in df.columns                                     # the one exception you asked for


def test_unused_columns_are_dropped_and_the_kept_ones_are_listed():
    df, _, info = prepare_item_file(real_raw_item_rows(), matching_fa_rows(), COLS)
    for gone in ("Buyer", "HOS%", "Market Name", "Product Description", "Vendor Description", "Low Volume", "Fcst Cw"):
        assert gone not in info["kept"] and gone in info["dropped_raw_columns"] or gone not in real_raw_item_rows().columns
    assert set(df.columns) <= set(COLS["prepare"]["order"])
    assert "Buyer" in info["dropped_raw_columns"] and "HOS%" in info["dropped_raw_columns"]
    assert len(df.columns) < len(real_raw_item_rows().columns)
    assert list(df.columns[:2]) == ["market", "item"]


def test_values_survive_the_rename_and_the_accuracy_report_is_joined():
    df, issues, _ = prepare_item_file(real_raw_item_rows(), matching_fa_rows(), COLS)
    first = df.iloc[0]
    assert first["item"] == "1000054" and first["leadtimedays"] == 21 and first["shelflife"] == 365
    assert first["salesthreeweeksago"] == 11 and first["forecastfiveweeksago"] == pytest.approx(11.20)
    assert first["eventfour"] == "XMAS26" and first["schoolcollegeflag"] == "K12"
    assert first["onhand"] == 40.0
    assert first["periodforecast"] == 300 and first["periodsales"] == 250 and first["periodabsoluteerror"] == 60
    assert df.iloc[1]["periodforecast"] == 1200                        # '1,200' parsed
    # the third real item has no accuracy row: blank, with a warning. The extra accuracy row is dropped with a note.
    assert pd.isna(df.iloc[2]["periodforecast"])
    msgs = " ".join(issues.as_lines())
    assert "no row in the accuracy report" in msgs and "not in the item file (dropped)" in msgs
    assert len(df) == 3


def test_accuracy_columns_not_used_for_the_maths_can_be_removed_entirely():
    cols = {**COLS, "prepare": {**COLS["prepare"], "accuracy_keep": {}}}
    df, _, info = prepare_item_file(real_raw_item_rows(), matching_fa_rows(), cols)
    assert not any(c.startswith("period") for c in df.columns) and info["accuracy_columns"] == []
    df2, _, _ = prepare_item_file(real_raw_item_rows(), None, COLS)           # no accuracy file at all
    assert not any(c.startswith("period") for c in df2.columns)


def test_on_hand_found_by_your_own_header_or_created_empty():
    raw = real_raw_item_rows().rename(columns={"On Hand": "Cases OH"})
    blank, issues, _ = prepare_item_file(raw, None, COLS)
    assert blank["onhand"].isna().all() and any("no on-hand column" in str(i) for i in issues.issues)
    found, _, _ = prepare_item_file(raw, None, COLS, on_hand_column="Cases OH")
    assert found["onhand"].tolist() == [40.0, 150.0, 60.0]
    spaced = real_raw_item_rows().rename(columns={"On Hand": " ON  HAND "})        # case and extra spaces do not matter
    assert prepare_item_file(spaced, None, COLS)[0]["onhand"].tolist() == [40.0, 150.0, 60.0]


def test_missing_required_raw_column_is_an_error():
    raw = real_raw_item_rows().drop(columns=["Lead Tm Dys"])
    _, issues, _ = prepare_item_file(raw, None, COLS)
    assert issues.has_errors and any("leadtimedays" in str(i) for i in issues.issues)


def test_real_accuracy_rows_alone_match_nothing_and_say_so():
    df, issues, _ = prepare_item_file(real_raw_item_rows(), real_fa_rows(), COLS)      # different items in the sample report
    assert df["periodforecast"].isna().all() and any("no row in the accuracy report" in str(i) for i in issues.issues)


def test_clean_file_roundtrips_through_excel_into_the_loader(tmp_path):
    df, _, _ = prepare_item_file(real_raw_item_rows(), matching_fa_rows(), COLS)
    path = write_clean_file(df, tmp_path / "clean.xlsx")
    items, cw, iss = load_item_file(path, COLS)
    assert not iss.has_errors and cw == CW
    assert list(items["key"]) == ["D3230|1000054", "D3230|1000066", "D3230|1000170"]
    assert items.loc[0, "period_forecast"] == 300 and items.loc[0, "hist_3"] == 11


def test_cli_prepare_item_file(tmp_path):
    raw_i, raw_a = tmp_path / "raw_item.xlsx", tmp_path / "raw_acc.xlsx"
    real_raw_item_rows().to_excel(raw_i, index=False)
    matching_fa_rows().to_excel(raw_a, index=False)
    out = tmp_path / "clean.xlsx"
    r = CliRunner().invoke(main, ["prepare-item-file", "--item-file", str(raw_i), "--accuracy-report", str(raw_a), "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert out.exists() and "Dropped" in r.output and "onhand" in r.output


# ================================================================== loading the clean file
def test_item_file_loads_real_rows_after_the_combine_step():
    df, cw, iss = load_item_file(real_clean_item_rows(), COLS)
    assert not iss.has_errors
    assert cw == CW                                    # 2026-11-19 (Thu) -> week starting Sun 11/15
    assert list(df["key"]) == ["D3230|1000054", "D3230|1000066", "D3230|1000170"]
    # the file's own net error: lag - hist (e.g. 5 wk ago for the first item = 5.20)
    assert df.loc[0, "lag_5"] - df.loc[0, "hist_5"] == pytest.approx(5.20)
    assert df.loc[1, "lag_5"] - df.loc[1, "hist_5"] == pytest.approx(-3.04)
    assert df.loc[2, "shelf_life"] == 999


def test_item_file_does_not_need_forecast_description_vendor_or_customer_mix_columns():
    df, _, iss = load_item_file(real_clean_item_rows(), COLS)
    assert not iss.has_errors
    assert not {"desc", "vendor", "fc_0", "fc_5", "hos_pct"} & set(df.columns)


def test_missing_required_column_in_the_clean_file_is_an_error():
    raw = real_clean_item_rows().drop(columns=["leadtimedays"])
    _, _, iss = load_item_file(raw, COLS)
    assert iss.has_errors and any("lead_time_days" in str(i) for i in iss.issues)


def test_on_hand_explicit_header_and_missing_warning_in_the_clean_file():
    raw = real_clean_item_rows().rename(columns={"onhand": "cases oh"})
    df, _, iss = load_item_file(raw, COLS)
    assert df["on_hand"].isna().all() and any("no 'onhand' column" in str(i) for i in iss.issues)
    df2, _, _ = load_item_file(raw, COLS, on_hand_column="cases oh")
    assert df2["on_hand"].tolist() == [40.0, 150.0, 60.0]


# ================================================================== Blue Yonder export (used exactly as exported)
def test_by_export_cheesecake():
    items, iss = load_by_export(cheesecake_by_export(), COLS)
    assert not iss.has_errors
    b = items["D3230|0755124"]
    assert b.loc_raw == "D3230-KANSAS CITY/6I" and b.desc.startswith("CHEESECAKE")
    assert b.history_weeks(CW)[-1] == date(2026, 11, 8) and b.forecast_weeks(CW)[0] == CW
    assert b.data.at[date(2026, 12, 13), "t7"] == pytest.approx(11.36)
    assert b.data.at[date(2026, 12, 6), "ly"] == 42
    # Total = Base + T4 + T7 on every forecast week (the identity the engine relies on)
    assert check_decomposition(b, CW) == []
