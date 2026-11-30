"""Build the COMBINED clean item-level file from your two raw exports.

   raw item-level export  +  raw forecast-accuracy report   ->   one small file, lowercase headers

Keeps only what the override maths uses (plus three accuracy columns for the planner view), renames
everything to plain lowercase letters (the inventory column is called "onhand"), joins the accuracy
report on market + item, and drops everything else. The Blue Yonder export is NOT touched.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from ..util import IssueLog, clean_str, norm_item, num_series
from .item_file import _map_headers, read_table

NUMERIC = {"status", "leadtimedays", "shelflife", "onhand", "onorder", "periodforecast", "periodsales",
           "periodabsoluteerror", "salesfiveweeksago", "salesfourweeksago", "salesthreeweeksago",
           "salestwoweeksago", "salesoneweekago", "forecastfiveweeksago", "forecastfourweeksago",
           "forecastthreeweeksago", "forecasttwoweeksago", "forecastoneweekago"}
DATES = {"birthdate", "datadate"}


def prepare_item_file(item_src, accuracy_src, columns_cfg: dict,
                      on_hand_column: str | None = None) -> tuple[pd.DataFrame, IssueLog, dict]:
    """Return (clean frame, issues, info). `info` lists what was kept and what was dropped."""
    issues = IssueLog()
    cfg = columns_cfg["prepare"]
    raw = read_table(item_src) if not isinstance(item_src, pd.DataFrame) else item_src.copy()

    explicit = {"onhand": on_hand_column} if on_hand_column else None
    req = _map_headers(raw, cfg["item_file_required"], issues, "prepare", required=True)
    opt = _map_headers(raw, cfg["item_file_optional"], issues, "prepare", required=False, explicit=explicit)
    if issues.has_errors:
        return pd.DataFrame(), issues, {}
    mapping = {**req, **opt}

    clean = pd.DataFrame(index=raw.index)
    for name, actual in mapping.items():
        col = raw[actual]
        if name == "item":
            clean[name] = col.map(norm_item)
        elif name in NUMERIC:
            clean[name] = num_series(col)
        elif name in DATES:
            clean[name] = pd.to_datetime(col, errors="coerce").dt.date
        else:
            clean[name] = col.map(clean_str)
    # A combined master file already carries the accuracy columns next to the item columns: pick them up from there.
    inline_acc: list[str] = []
    if accuracy_src is None and cfg.get("accuracy_keep"):
        found_acc = _map_headers(raw, cfg["accuracy_keep"], issues, "prepare", required=False)
        for name, actual in found_acc.items():
            clean[name] = num_series(raw[actual])
            inline_acc.append(name)
    if "onhand" not in clean:
        issues.add("WARN", "prepare", "no on-hand column found in the raw item file: the 'onhand' column is created empty. "
                   "Fill it in (cases), or pass --on-hand-column with your exact raw header.")
        clean["onhand"] = float("nan")

    dup = int((clean["market"] + "|" + clean["item"]).duplicated().sum())
    if dup:
        issues.add("WARN", "prepare", "duplicate market+item rows in the raw item file: keeping the first", dup)
        clean = clean[~(clean["market"] + "|" + clean["item"]).duplicated()]

    # ---- accuracy report: keep only the configured columns, join on market + item
    kept_acc: list[str] = list(inline_acc)
    if accuracy_src is not None and cfg.get("accuracy_keep"):
        acc_raw = read_table(accuracy_src) if not isinstance(accuracy_src, pd.DataFrame) else accuracy_src.copy()
        keys = _map_headers(acc_raw, cfg["accuracy_keys"], issues, "prepare/accuracy", required=True)
        keep = _map_headers(acc_raw, cfg["accuracy_keep"], issues, "prepare/accuracy", required=True)
        if not issues.has_errors:
            acc = pd.DataFrame({"market": acc_raw[keys["market"]].map(clean_str),
                                "item": acc_raw[keys["item"]].map(norm_item)})
            for name, actual in keep.items():
                acc[name] = num_series(acc_raw[actual])
            acc = acc.drop_duplicates(["market", "item"], keep="first")
            before = len(clean)
            clean = clean.merge(acc, on=["market", "item"], how="left")
            kept_acc = list(keep)
            matched = int(clean[kept_acc[0]].notna().sum())
            if matched < before:
                issues.add("WARN", "prepare", "items in the item file with no row in the accuracy report: "
                           "their period accuracy columns are blank", before - matched)
            only_acc = len(set(zip(acc["market"], acc["item"])) - set(zip(clean["market"], clean["item"])))
            if only_acc:
                issues.add("INFO", "prepare", "accuracy-report items not in the item file (dropped)", only_acc)
    if issues.has_errors:
        return pd.DataFrame(), issues, {}

    order = [c for c in cfg["order"] if c in clean.columns]
    clean = clean[order].reset_index(drop=True)
    dropped = [str(c) for c in raw.columns if c not in set(mapping.values())]
    info = {"kept": order, "dropped_raw_columns": dropped, "accuracy_columns": kept_acc}
    issues.add("INFO", "prepare", f"{len(clean)} items; kept {len(order)} columns, dropped {len(dropped)} raw item-file columns")
    return clean, issues, info


def write_clean_file(df: pd.DataFrame, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="items")
        ws = xw.sheets["items"]
        for j, name in enumerate(df.columns, 1):
            ws.cell(row=1, column=j).font = Font(name="Arial", bold=True, size=10)
            width = 12 if name not in ("item", "market") else 10
            ws.column_dimensions[get_column_letter(j)].width = max(width, min(26, len(name) + 2))
        ws.freeze_panes = "C2"
    return out
