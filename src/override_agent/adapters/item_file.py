"""Adapter for the COMBINED item-level Excel file (one row per market + item, clean lowercase headers).

Build it from your raw item-level export and raw accuracy report with `override-agent prepare-item-file`.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from ..util import IssueLog, clean_str, market_codes, norm_header, norm_item, num_series, week_start

try:
    import python_calamine  # noqa: F401
    _HAS_CALAMINE = True
except ImportError:
    _HAS_CALAMINE = False

NUMERIC = [
    "lead_time_days", "shelf_life", "status", "on_hand", "on_order",
    "hist_5", "hist_4", "hist_3", "hist_2", "hist_1",
    "lag_5", "lag_4", "lag_3", "lag_2", "lag_1",
    "period_forecast", "period_sales", "period_abs_error",
]
TEXT = [
    "market", "pim_class", "order_cal", "abc", "event_1", "event_2", "event_3", "event_4",
    "school_code", "k12_flag", "replacement_item",
]


def read_table(path: str | Path, sheet_name=0) -> pd.DataFrame:
    """Read .xlsx/.xls/.csv/.tsv into a string-ish DataFrame (nothing is coerced yet)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        if _HAS_CALAMINE:                                   # much faster reader for big files (pip install python-calamine)
            try:
                return pd.read_excel(p, sheet_name=sheet_name, dtype=object, engine="calamine")
            except Exception:
                pass
        return pd.read_excel(p, sheet_name=sheet_name, dtype=object)
    sep = "\t" if suffix in (".tsv", ".txt") else ","
    return pd.read_csv(p, sep=sep, dtype=object, keep_default_na=False)


def _map_headers(df: pd.DataFrame, spec: dict, issues: IssueLog, source: str, required: bool,
                 explicit: dict[str, str] | None = None) -> dict[str, str]:
    """canonical -> actual header in df."""
    lookup: dict[str, str] = {}
    for h in df.columns:
        lookup.setdefault(norm_header(h), h)
    found: dict[str, str] = {}
    for canon, aliases in spec.items():
        if explicit and canon in explicit:
            aliases = [explicit[canon]]
        hit = next((lookup[norm_header(a)] for a in aliases if norm_header(a) in lookup), None)
        if hit is not None:
            found[canon] = hit
        elif required:
            issues.add("ERROR", source, f"required column missing for '{canon}' (looked for {aliases})")
    return found


def load_item_file(src, columns_cfg: dict, run_date: date | None = None,
                   on_hand_column: str | None = None) -> tuple[pd.DataFrame, date, IssueLog]:
    """Return (items, current_week_start, issues).

    `src` is a path or an already-loaded DataFrame.
    """
    issues = IssueLog()
    raw = read_table(src) if not isinstance(src, pd.DataFrame) else src.copy()
    spec = columns_cfg["item_file"]
    explicit = {"on_hand": on_hand_column} if on_hand_column else None

    req = _map_headers(raw, spec["required"], issues, "item_file", required=True)
    opt = _map_headers(raw, spec["optional"], issues, "item_file", required=False, explicit=explicit)
    if issues.has_errors:
        return pd.DataFrame(), run_date or date.today(), issues

    mapping = {**req, **opt}
    df = pd.DataFrame({canon: raw[actual] for canon, actual in mapping.items()})

    for c in NUMERIC:
        if c in df:
            df[c] = num_series(df[c])
    for c in TEXT:
        if c in df:
            df[c] = df[c].map(clean_str)
    for c in ["birthdate", "data_date"]:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    df["item"] = df.pop("item").map(norm_item) if "item" in df else ""
    # market: the 'D' + 4 digits code (D3230). The Blue Yonder Loc (D3230-KANSAS CITY/6I) is reduced to the same code.
    raw_market = df["market"].copy()
    df["market"] = market_codes(raw_market)
    bad = df["market"] == ""
    if bad.any():
        issues.add("WARN", "market_match", f"market values that are not a 'D' + 4 digits code (rows skipped), "
                                           f"e.g. {sorted(set(raw_market[bad].astype(str)))[:3]}", int(bad.sum()))
        df = df[~bad].copy()
    df["key"] = df["market"] + "|" + df["item"]

    if "on_hand" not in df:
        issues.add("WARN", "item_file",
                   "no 'onhand' column found: spoilage/stock-out risk will be skipped. Add a column headed exactly "
                   "'onhand' (cases) to the combined item file.")
        df["on_hand"] = float("nan")
    if "on_order" not in df:
        df["on_order"] = 0.0
    df["on_order"] = df["on_order"].fillna(0.0)

    dup = int(df["key"].duplicated().sum())
    if dup:
        issues.add("WARN", "item_file", "duplicate market+item rows: keeping the first", dup)
        df = df.drop_duplicates("key", keep="first")

    # Run date: explicit > data date column > today. Week = Sunday on or before.
    if run_date is None and "data_date" in df and df["data_date"].notna().any():
        run_date = df["data_date"].max().date()
    run_date = run_date or date.today()
    cw = week_start(run_date)
    issues.add("INFO", "item_file", f"run date {run_date}, current week starts {cw}, {len(df)} items")

    for c in ["hist_3", "hist_2", "hist_1", "lag_3", "lag_2", "lag_1"]:
        n = int(df[c].isna().sum())
        if n:
            issues.add("WARN", "item_file", f"blank values in {c}: those items get no level correction", n)

    return df.reset_index(drop=True), cw, issues
