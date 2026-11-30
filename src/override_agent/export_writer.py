"""The final file: a copy of the forecast export you uploaded, with EVERY item and EVERY row kept as it was,
and only two cells changed for each item-week you approved or edited:
   "Worksheet Adjustments (7)"     -> the new Type 7 value
   "Total History and Forecast"    -> old Total - old Type 7 + new Type 7   (so the file already shows the new forecast)

 * Excel input  -> Excel output: the file is opened and only those cells are written, so formatting, column
                   widths and every other value stay exactly as they were.
 * CSV / TSV    -> same delimiter, every other field copied as text.
 * Old .xls     -> saved as .xlsx (the old format cannot be written); values are kept, styling may differ.

Type 7 is additive, so the Total moves by exactly the change in Type 7. Blue Yonder recalculates the Total itself
when it loads the file; the value written here is the same number. Pass recalc_total=False to leave the Total as exported.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from .util import clean_str, norm_header, to_date


@dataclass
class ExportReport:
    path: Path
    updated: int = 0
    missing: list[str] = field(default_factory=list)       # approved values that could not be placed, with the reason
    totals_updated: int = 0                                  # Total History and Forecast cells recalculated


def _week_columns(header: list) -> tuple[dict[int, date], dict[str, int]]:
    """index -> week for date columns; and id column name -> index."""
    ids, weeks = {}, {}
    for j, h in enumerate(header):
        n = norm_header(h) if h is not None else ""
        if n in ("loc", "dmdunit", "dmdgroup", "time"):
            ids[n] = j
            continue
        try:
            weeks[j] = to_date(pd.to_datetime(h))
        except Exception:
            pass
    return weeks, ids


def write_full_export(source: str | Path, rows: pd.DataFrame, out_path: str | Path | None = None,
                      measure_label: str = "Worksheet Adjustments (7)", total_label: str = "Total History and Forecast",
                      recalc_total: bool = True) -> ExportReport:
    """`rows`: columns loc, dmdunit, dmdgroup, week, t7_value (what upload_rows() returns)."""
    source = Path(source)
    suffix = source.suffix.lower()
    out = Path(out_path) if out_path else source.with_name(f"{source.stem}_with_type7{'.xlsx' if suffix in ('.xls', '.xlsm') else suffix}")
    if suffix == ".xls":
        out = out.with_suffix(".xlsx")
    want = {(clean_str(r.loc), clean_str(r.dmdunit), clean_str(r.dmdgroup).lower(), to_date(r.week)): float(r.t7_value)
            for r in rows.itertuples(index=False)} if len(rows) else {}
    tl = total_label if recalc_total else None
    if suffix in (".xlsx", ".xlsm") and source.stat().st_size > STREAM_EXCEL_BYTES:
        return _write_excel_stream(source, out, want, measure_label, tl)
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return _write_excel(source, out, want, measure_label, tl)
    return _write_csv(source, out, want, measure_label, "\t" if suffix in (".tsv", ".txt") else ",", tl)


# ------------------------------------------------------------------ shared: find each item's Type 7 row
def _scan(grid: list[list], measure_label: str, total_label: str | None = None):
    header = grid[0]
    weeks, ids = _week_columns(header)
    needed = {"loc", "dmdunit", "dmdgroup", "time"}
    if not needed <= set(ids):
        raise ValueError(f"the export needs the columns Loc, DmdUnit, DmdGroup and Time (found: {sorted(ids)})")
    target = norm_header(measure_label)
    tot_target = norm_header(total_label) if total_label else None
    loc = unit = grp = ""
    rows_by_item: dict[tuple, int] = {}
    total_rows: dict[tuple, int] = {}
    for i, row in enumerate(grid[1:], 1):
        cell = lambda name: row[ids[name]] if ids[name] < len(row) else None
        loc, unit, grp = clean_str(cell("loc")) or loc, clean_str(cell("dmdunit")) or unit, clean_str(cell("dmdgroup")) or grp
        t = norm_header(clean_str(cell("time")))
        if t == target:
            rows_by_item[(loc, unit, grp.lower())] = i
        elif tot_target and t == tot_target:
            total_rows[(loc, unit, grp.lower())] = i
    return header, weeks, rows_by_item, total_rows


def _num(v) -> float:
    if v is None:
        return 0.0
    if isinstance(v, (int, float)):
        return 0.0 if v != v else float(v)
    try:
        return float(str(v).replace(",", "").strip() or 0)
    except ValueError:
        return 0.0


def _place(want: dict, weeks: dict[int, date], rows_by_item: dict, setter, total_rows: dict | None = None,
           getter=None) -> tuple[int, list[str], int]:
    col_of = {d: j for j, d in weeks.items()}
    done, missing, totals = 0, [], 0
    for (loc, unit, grp, wk), v in want.items():
        r = rows_by_item.get((loc, unit, grp))
        if r is None:
            missing.append(f"{unit}: no 'Worksheet Adjustments (7)' row found for this item")
        elif wk not in col_of:
            missing.append(f"{unit}: the week {wk:%m/%d/%y} is not a column in the export")
        else:
            j = col_of[wk]
            if total_rows is not None:
                tr = total_rows.get((loc, unit, grp))
                if tr is None:
                    missing.append(f"{unit}: no 'Total History and Forecast' row, so the Total was not recalculated")
                else:
                    old_t7, old_tot = _num(getter(r, j)), getter(tr, j)
                    if old_tot is not None and str(old_tot).strip() != "":
                        setter(tr, j, max(0.0, _num(old_tot) - old_t7 + v))
                        totals += 1
            setter(r, j, v)
            done += 1
    return done, missing, totals


# ------------------------------------------------------------------ Excel
def _write_excel(source: Path, out: Path, want: dict, label: str, total_label: str | None = None) -> ExportReport:
    from openpyxl import Workbook, load_workbook
    if source.suffix.lower() == ".xls":                                   # cannot be written: convert, keeping the values
        df = pd.read_excel(source, dtype=object, header=None)
        wb = Workbook()
        ws = wb.active
        for r in df.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and v != v) else v for v in r])
    else:
        wb = load_workbook(source)
        ws = wb.worksheets[0]
    grid = [[c.value for c in row] for row in ws.iter_rows()]
    header, weeks, rows_by_item, total_rows = _scan(grid, label, total_label)

    def setter(r: int, j: int, v: float) -> None:
        cell = ws.cell(row=r + 1, column=j + 1)
        cell.value = round(v, 2)
        if cell.number_format == "General":
            cell.number_format = "0.00"

    getter = lambda r, j: ws.cell(row=r + 1, column=j + 1).value
    done, missing, totals = _place(want, weeks, rows_by_item, setter, total_rows if total_label else None, getter)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return ExportReport(out, done, missing, totals)


# ------------------------------------------------------------------ streaming (CSV always; very large Excel files)
STREAM_EXCEL_BYTES = 25_000_000      # Excel exports bigger than this are streamed (values kept, cell styling not)


def _stream(rows, header: list, want: dict, label: str, total_label: str | None, fmt, emit) -> tuple[int, list[str], int]:
    """Read the export block by block (one item = one block of rows), change the item's Type 7 / Total cells,
    and pass every row on to `emit` unchanged otherwise. Memory stays flat whatever the file size."""
    weeks, ids = _week_columns(header)
    if not {"loc", "dmdunit", "dmdgroup", "time"} <= set(ids):
        raise ValueError(f"the export needs the columns Loc, DmdUnit, DmdGroup and Time (found: {sorted(ids)})")
    col_of = {d: j for j, d in weeks.items()}
    by_item: dict[tuple, dict] = {}
    for (loc, unit, grp, wk), v in want.items():
        by_item.setdefault((loc, unit, grp), {})[wk] = v
    target, tot_target = norm_header(label), (norm_header(total_label) if total_label else None)
    seen: set = set()
    done, totals, missing = 0, 0, []
    cell = lambda row, name: row[ids[name]] if ids[name] < len(row) else None

    def flush(key, block):
        nonlocal done, totals
        if key is None:
            return
        wk_vals = by_item.get(key)
        if wk_vals:
            seen.add(key)
            t7_i = next((i for i, r in enumerate(block) if norm_header(clean_str(cell(r, "time"))) == target), None)
            tot_i = next((i for i, r in enumerate(block) if tot_target and norm_header(clean_str(cell(r, "time"))) == tot_target), None)
            if t7_i is None:
                missing.append(f"{key[1]}: no 'Worksheet Adjustments (7)' row found for this item")
            else:
                for wk, v in wk_vals.items():
                    j = col_of.get(wk)
                    if j is None:
                        missing.append(f"{key[1]}: the week {wk:%m/%d/%y} is not a column in the export")
                        continue
                    for r in (t7_i, tot_i):
                        if r is not None and len(block[r]) <= j:
                            block[r] = list(block[r]) + [None] * (j + 1 - len(block[r]))
                    if tot_target:
                        if tot_i is None:
                            missing.append(f"{key[1]}: no 'Total History and Forecast' row, so the Total was not recalculated")
                        else:
                            old_tot = block[tot_i][j]
                            if old_tot is not None and str(old_tot).strip() != "":
                                block[tot_i][j] = fmt(max(0.0, _num(old_tot) - _num(block[t7_i][j]) + v))
                                totals += 1
                    block[t7_i][j] = fmt(v)
                    done += 1
        for r in block:
            emit(r)

    loc = unit = grp = ""
    key, block = None, []
    for row in rows:
        row = list(row)
        loc = clean_str(cell(row, "loc")) or loc
        unit = clean_str(cell(row, "dmdunit")) or unit
        grp = clean_str(cell(row, "dmdgroup")) or grp
        k = (loc, unit, grp.lower())
        if k != key:
            flush(key, block)
            key, block = k, []
        block.append(row)
    flush(key, block)
    for k in by_item:
        if k not in seen:
            missing.append(f"{k[1]}: no 'Worksheet Adjustments (7)' row found for this item")
    return done, missing, totals


def _write_excel_stream(source: Path, out: Path, want: dict, label: str, total_label: str | None) -> ExportReport:
    from openpyxl import Workbook, load_workbook
    src = load_workbook(source, read_only=True)
    ws_in = src.worksheets[0]
    it = ws_in.iter_rows(values_only=True)
    header = list(next(it))
    wb = Workbook(write_only=True)
    ws = wb.create_sheet(ws_in.title or "Sheet1")
    ws.append(header)
    done, missing, totals = _stream(it, header, want, label, total_label, lambda v: round(v, 2), ws.append)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    src.close()
    return ExportReport(out, done, missing, totals)


# ------------------------------------------------------------------ CSV / TSV
def _write_csv(source: Path, out: Path, want: dict, label: str, delim: str, total_label: str | None = None) -> ExportReport:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(source, newline="", encoding="utf-8-sig") as fh, open(out, "w", newline="", encoding="utf-8") as fo:
        rd, wr = csv.reader(fh, delimiter=delim), csv.writer(fo, delimiter=delim)
        header = next(rd)
        wr.writerow(header)
        done, missing, totals = _stream(rd, header, want, label, total_label, lambda v: f"{round(v, 2):.2f}", wr.writerow)
    return ExportReport(out, done, missing, totals)
