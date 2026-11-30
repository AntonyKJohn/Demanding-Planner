"""Fixtures built from the sample rows you pasted. Values copied from your files are marked REAL;
anything I had to invent to make a complete row is marked SYNTHETIC."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

CW = date(2026, 11, 15)


# ---------------------------------------------------------------- item file (3 REAL rows, subset of columns)
def real_raw_item_rows(on_hand=(40.0, 150.0, 60.0)) -> pd.DataFrame:
    """RAW item-level rows with the real header names (extra unused columns included)."""
    rows = [
        {   # SANDWICH, CHIX SSG CHS WAFL IW
            "Market Number": "D3230", "Market Name": "KANSAS CITY", "Product Number": 1000054,
            "Product Description": "SANDWICH, CHIX SSG CHS WAFL IW", "PIM Class Description": "APPETIZERS, ENTREES, & POTATOES REF & FZN",
            "Lead Tm Dys": 21, "Order Cal": "ORD_FIXED_4_14", "Shelf Life": 365, "Status": 0, "Abc": "DN",
            "Event": "NYE27", "Event 2": "CINCO26", "Event 3": "THNKS26", "Event 4": "XMAS26",
            "School Code": "S2627", "K12/COL >50%": "K12", "Low Volume": "Y", "Replacement Item": "0000000", "Buyer": 102, "HOS%": 0.1331,
            "Birthdate": "2023-07-25", "Bi Insert Date": "2026-11-19",
            "5 Wk Ago Base Hist": 6, "4 Wk Ago Base Hist": 0, "3 Wk Ago Base Hist": 11, "2 Wk Ago Base Hist": 6, "1 Wk Ago Base Hist": 6,
            "Lag Fcst 5 Wk Ago": 11.20, "Lag Fcst 4 Wk Ago": 10.89, "Lag Fcst 3 Wk Ago": 9.12, "Lag Fcst 2 Wk Ago": 10.38, "Lag Fcst 1 Wk Ago": 10.01,
            "Fcst Cw": 9.44, "Fcst 1 Wk": 6.74, "Fcst 2 Wk": 9.87, "Fcst 3 Wk": 5.82, "Fcst 4 Wk": 4.77, "Fcst 5 Wk": 1.92,
            "On Hand": on_hand[0],                      # SYNTHETIC
        },
        {   # POTATO, SCLPD DHY
            "Market Number": "D3230", "Market Name": "KANSAS CITY", "Product Number": 1000066,
            "Product Description": "POTATO, SCLPD DHY", "PIM Class Description": "GROCERY, DRY",
            "Lead Tm Dys": 9, "Order Cal": "ORD_FLOAT_14", "Shelf Life": 365, "Status": 0, "Abc": "DN",
            "Event": "NYE27", "Event 2": "", "Event 3": "THNKS26", "Event 4": "XMAS26",
            "School Code": "", "K12/COL >50%": "", "Low Volume": "", "Replacement Item": "0000000",
            "Birthdate": "2021-10-07", "Bi Insert Date": "2026-11-19",
            "5 Wk Ago Base Hist": 27.95, "4 Wk Ago Base Hist": 26.94, "3 Wk Ago Base Hist": 28.86, "2 Wk Ago Base Hist": 23.5, "1 Wk Ago Base Hist": 25.19,
            "Lag Fcst 5 Wk Ago": 24.91, "Lag Fcst 4 Wk Ago": 24.66, "Lag Fcst 3 Wk Ago": 25.24, "Lag Fcst 2 Wk Ago": 25.19, "Lag Fcst 1 Wk Ago": 25.40,
            "Fcst Cw": 24.77, "Fcst 1 Wk": 19.13, "Fcst 2 Wk": 25.23, "Fcst 3 Wk": 24.05, "Fcst 4 Wk": 31.04, "Fcst 5 Wk": 17.05,
            "On Hand": on_hand[1],
        },
        {   # GLOVE, NTRLE MED UNISX PF BLK
            "Market Number": "D3230", "Market Name": "KANSAS CITY", "Product Number": 1000170,
            "Product Description": "GLOVE, NTRLE MED UNISX PF BLK", "PIM Class Description": "DISPOSABLES",
            "Lead Tm Dys": 10, "Order Cal": "ORD_FIXED_1_7", "Shelf Life": 999, "Status": 0, "Abc": "DN",
            "Event": "NYE26", "Event 2": "", "Event 3": "THNKS25", "Event 4": "XMAS25",
            "School Code": "", "K12/COL >50%": "", "Low Volume": "", "Replacement Item": "0000000",
            "Birthdate": "2023-02-02", "Bi Insert Date": "2026-11-19",
            "5 Wk Ago Base Hist": 16, "4 Wk Ago Base Hist": 12.84, "3 Wk Ago Base Hist": 11, "2 Wk Ago Base Hist": 12, "1 Wk Ago Base Hist": 12,
            "Lag Fcst 5 Wk Ago": 13.33, "Lag Fcst 4 Wk Ago": 13.38, "Lag Fcst 3 Wk Ago": 12.94, "Lag Fcst 2 Wk Ago": 13.24, "Lag Fcst 1 Wk Ago": 13.30,
            "Fcst Cw": 13.43, "Fcst 1 Wk": 12.35, "Fcst 2 Wk": 12.73, "Fcst 3 Wk": 13.45, "Fcst 4 Wk": 14.12, "Fcst 5 Wk": 12.98,
            "On Hand": on_hand[2],
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- accuracy report (3 REAL rows, text as exported)
def real_fa_rows() -> pd.DataFrame:
    """RAW accuracy-report rows exactly as you pasted them (these are different items from the item rows)."""
    return pd.DataFrame([
        {"Market Number": "D3230", "Market Name": "KANSAS CITY", "ITEM": "1328699", "ITEM DESC": "SHORTENING, FRYG SOYBN LIQ CLR",
         "STATUS": "0", "Legacy/SCPO Owned": "S", "DIV SHELF LIFE DAYS": "365", "PIM CLASS": "29 - OILS & SHORTENING",
         "VENDOR": "125100 - VENTURA - EB OIL", "FORECAST": "16,634", "SALES": "14,613", "NET ERROR": "2,021",
         "ABS ERROR": "2,021", "FA": "86.17%", "BIAS": "13.83%"},
        {"Market Number": "D3230", "Market Name": "KANSAS CITY", "ITEM": "2720977", "ITEM DESC": "CHICKEN, BRST DBL RNDM BLS JMB",
         "STATUS": "0", "Legacy/SCPO Owned": "S", "DIV SHELF LIFE DAYS": "15", "PIM CLASS": "31 - POULTRY",
         "VENDOR": "039817 - WAYNE-SANDERSON FARMS LL-FRESH", "FORECAST": "10,137", "SALES": "9,069", "NET ERROR": "1,068",
         "ABS ERROR": "1,068", "FA": "88.22%", "BIAS": "11.78%"},
        {"Market Number": "D3230", "Market Name": "KANSAS CITY", "ITEM": "1579327", "ITEM DESC": "WATER, PRFID PLST BTL SHLF",
         "STATUS": "0", "Legacy/SCPO Owned": "S", "DIV SHELF LIFE DAYS": "548", "PIM CLASS": "16 - BEVERAGE",
         "VENDOR": "075957 - BLUETRITON BRANDS INC-CANADA", "FORECAST": "9,280", "SALES": "9,419", "NET ERROR": "-139",
         "ABS ERROR": "1,061", "FA": "88.74%", "BIAS": "-1.48%"},
    ])


# ---------------------------------------------------------------- Blue Yonder export: cheesecake item (REAL values, last 14 weeks)
WEEKS14 = [date(2026, 10, 4) + timedelta(weeks=k) for k in range(14)]       # 10/4/26 .. 1/3/27
_BY = {
    "Total History and Forecast":     [13, 13, 22, 19, 15, 8, 15.17, 13.09, 16.09, 17.71, 29.32, 14.01, 11.23, 11.02],
    "Base History and Base Forecast": [13, 13, 22, 19, 15, 8, 12.95, 16.95, 14.75, 31.49, 21.38, 8.98, 6.39, 7.54],
    "Worksheet Adjustments (7)":      [None] * 7 + [0.00, None, None, 11.36, None, None, None],   # +11.36 on 12/13/26
    "Forecast Overrides (6)":         [None] * 14,
    "Promotions (5)":                 [None] * 14,
    "Total Reconciliation (4)":       [None] * 6 + [2.22, -3.86, 1.35, -13.78, -3.42, 5.03, 4.84, 3.47],
    "Last Year Total History":        [9, 9, 12, 9, 10, 9, 16, 14, 28, 42, 28, 16, 2, 7],
}


def wk_hdr(d: date) -> str:
    return f"{d.month}/{d.day}/{d.year % 100:02d}"


def cheesecake_by_export(item="0755124", desc="CHEESECAKE, TRTL NY 10  14 FZN") -> pd.DataFrame:
    rows = []
    for measure, vals in _BY.items():
        row = {"Loc": "D3230-KANSAS CITY/6I", "DmdUnit": f"{item}-{desc}", "DmdGroup": "Total", "Time": measure}
        for d, v in zip(WEEKS14, vals):
            row[wk_hdr(d)] = " " if v is None else v
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- an item-file row for the cheesecake (SYNTHETIC attributes)
def cheesecake_item_row(**over) -> dict:
    """One item in the CLEAN combined-file layout (attributes SYNTHETIC; sales 10/11..11/8 are REAL)."""
    row = {
        "market": "D3230", "item": "0755124", "productclass": "DESSERTS",
        "leadtimedays": 21, "ordercalendar": "ORD_FIXED_4_14", "shelflife": 180, "status": 0, "abcclass": "A",
        "eventone": "XMAS26", "eventtwo": "THNKS26", "eventthree": "NYE27", "eventfour": "",
        "schoolcode": "", "schoolcollegeflag": "", "replacementitem": "0000000",
        "birthdate": "2022-01-10", "datadate": "2026-11-19",
        "salesfiveweeksago": 13, "salesfourweeksago": 22, "salesthreeweeksago": 19, "salestwoweeksago": 15, "salesoneweekago": 8,
        "forecastfiveweeksago": 13.0, "forecastfourweeksago": 14.0, "forecastthreeweeksago": 14.0,
        "forecasttwoweeksago": 13.0, "forecastoneweekago": 12.5,
        "onhand": 40.0,
    }
    row.update(over)
    return row


def matching_fa_rows() -> pd.DataFrame:
    """RAW accuracy rows for two of the three real item-file items (numbers SYNTHETIC), plus one item that is not in the item file."""
    return pd.DataFrame([
        {"Market Number": "D3230", "ITEM": 1000054, "ITEM DESC": "SANDWICH", "FORECAST": "300", "SALES": "250", "NET ERROR": "50",
         "ABS ERROR": "60", "FA": "76.00%", "BIAS": "20.00%"},
        {"Market Number": "D3230", "ITEM": 1000066, "ITEM DESC": "POTATO", "FORECAST": "1,200", "SALES": "1,250", "NET ERROR": "-50",
         "ABS ERROR": "125", "FA": "90.00%", "BIAS": "-4.00%"},
        {"Market Number": "D3230", "ITEM": 9999999, "ITEM DESC": "NOT IN ITEM FILE", "FORECAST": "10", "SALES": "10", "NET ERROR": "0",
         "ABS ERROR": "0", "FA": "100.00%", "BIAS": "0.00%"},
    ])


def real_clean_item_rows(on_hand=(40.0, 150.0, 60.0)) -> pd.DataFrame:
    """The three real items after the combine step (clean lowercase headers)."""
    from override_agent.adapters import prepare_item_file
    from override_agent.config import load_columns
    df, issues, _ = prepare_item_file(real_raw_item_rows(on_hand), matching_fa_rows(), load_columns())
    assert not issues.has_errors
    return df
