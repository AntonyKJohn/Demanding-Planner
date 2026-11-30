"""Adapter for the Blue Yonder demand worksheet export.

Layout (one block of rows per item):  Loc | DmdUnit | DmdGroup | Time | <week columns...>
`Time` names the measure (Total, Base, Worksheet Adjustments (7), ...).

Observed on your sample: Total = Base + Reconciliation(4) + Overrides(6) + Promotions(5) + Type 7.
So Type 7 is additive, in cases, by week. The engine relies on that identity and checks it.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from ..util import IssueLog, clean_str, market_codes, norm_header, norm_item, num_series, to_date, to_num
from .item_file import read_table

MEASURES = ["total", "base", "t7", "t6", "t5", "t4", "ly", "cy_cs_var"]
COMPONENTS = ["base", "t4", "t5", "t6", "t7"]


@dataclass
class ByItem:
    key: str
    market: str
    item: str
    desc: str
    loc_raw: str
    dmdunit_raw: str
    dmdgroup: str
    data: pd.DataFrame            # index: week start (date); columns: MEASURES

    def weeks(self) -> list[date]:
        return list(self.data.index)

    def history_weeks(self, current_week: date) -> list[date]:
        return [w for w in self.data.index if w < current_week]

    def forecast_weeks(self, current_week: date) -> list[date]:
        return [w for w in self.data.index if w >= current_week]


def _parse_week_headers(columns, id_cols: list[str], issues: IssueLog) -> dict:
    """Return {original_header: date} for all week columns."""
    out = {}
    skipped = []
    ids = {norm_header(c) for c in id_cols}
    for h in columns:
        if norm_header(h) in ids:
            continue
        try:
            out[h] = to_date(pd.to_datetime(h))
        except Exception:
            skipped.append(str(h))
    if skipped:
        issues.add("WARN", "by_export", f"non-date columns ignored: {skipped[:5]}", len(skipped))
    return out


def _read_export(src, id_cols: list[str]) -> pd.DataFrame:
    """CSV exports: id columns as text, week columns parsed straight to numbers (a fraction of the memory of
    reading every cell as a Python object). Excel: as before."""
    from pathlib import Path
    pth = Path(src)
    if pth.suffix.lower() not in (".csv", ".tsv", ".txt"):
        return read_table(pth)
    sep = "\t" if pth.suffix.lower() in (".tsv", ".txt") else ","
    head = pd.read_csv(pth, sep=sep, nrows=0).columns
    ids = {norm_header(c) for c in id_cols}
    dtypes = {c: str for c in head if norm_header(c) in ids}
    try:
        return pd.read_csv(pth, sep=sep, dtype=dtypes, keep_default_na=True, low_memory=False)
    except ValueError:
        return read_table(pth)


def load_by_export(src, columns_cfg: dict, dmd_group: str = "Total") -> tuple[dict[str, ByItem], IssueLog]:
    """Parse the export into one ByItem per market + item.

    Vectorised: the whole sheet is converted to numbers in one pass and split by item afterwards, so a
    500,000-row export loads in seconds rather than minutes. The market is the 'D' + 4 digits code taken from
    `Loc` (D3230-KANSAS CITY/6I -> D3230); rows where no code can be found are reported and skipped.
    """
    issues = IssueLog()
    spec = columns_cfg["by_export"]
    id_cols = spec["id_columns"]
    raw = _read_export(src, id_cols) if not isinstance(src, pd.DataFrame) else src.copy()
    measure_map = {norm_header(k): v for k, v in spec["measures"].items()}

    lookup = {norm_header(c): c for c in raw.columns}
    missing = [c for c in id_cols if norm_header(c) not in lookup]
    if missing:
        issues.add("ERROR", "by_export", f"id columns missing: {missing}")
        return {}, issues
    loc_c, unit_c, grp_c, time_c = (lookup[norm_header(c)] for c in id_cols)

    week_cols = _parse_week_headers(raw.columns, id_cols, issues)
    if not week_cols:
        issues.add("ERROR", "by_export", "no week columns found")
        return {}, issues

    # Excel often leaves Loc / DmdUnit only on the first row of a block: forward-fill them.
    for c in (loc_c, unit_c, grp_c):
        raw[c] = raw[c].map(lambda v: clean_str(v) or None).ffill()

    grp = raw[grp_c].fillna("").astype(str).str.strip()
    other = grp.str.lower() != dmd_group.lower()
    other_groups = int(raw.loc[other, [loc_c, unit_c, grp_c]].drop_duplicates().shape[0])
    raw = raw.loc[~other].copy()
    if raw.empty:
        issues.add("ERROR", "by_export", f"no rows for demand group '{dmd_group}'")
        return {}, issues

    tnames = raw[time_c].map(lambda v: norm_header(clean_str(v)))
    raw["_m"] = tnames.map(measure_map)
    unknown_measures = sorted({clean_str(v) for v, m in zip(raw[time_c], raw["_m"]) if m is None or m != m})
    raw = raw[raw["_m"].notna()]

    # numbers for every week column at once
    ordered = sorted(week_cols.items(), key=lambda kv: kv[1])
    hdrs = [h for h, _ in ordered]
    all_weeks = sorted(set(week_cols.values()))
    vals = pd.DataFrame({wk: num_series(raw[h]) for h, wk in ordered}, index=raw.index)
    vals = vals.T.groupby(level=0).first().T if vals.columns.duplicated().any() else vals   # same week twice: first wins

    loc_s = raw[loc_c].map(clean_str)
    unit_s = raw[unit_c].map(clean_str)
    market = market_codes(loc_s)
    bad_loc = market == ""
    if bad_loc.any():
        bad = sorted(set(loc_s[bad_loc]))
        issues.add("WARN", "market_match", f"Loc values without a 'D' + 4 digits market code (skipped), e.g. {bad[:3]}", len(bad))
    item_s = unit_s.map(lambda u: norm_item(u.partition("-")[0]))
    desc_s = unit_s.map(lambda u: u.partition("-")[2].strip())
    key_s = market + "|" + item_s

    items: dict[str, ByItem] = {}
    dup_keys: set[str] = set()
    frame_cols = MEASURES
    keep = ~bad_loc
    sub = pd.DataFrame({"key": key_s[keep], "loc": loc_s[keep], "unit": unit_s[keep], "grp": raw.loc[keep, grp_c].map(clean_str),
                        "m": raw.loc[keep, "_m"], "market": market[keep], "item": item_s[keep], "desc": desc_s[keep]})
    V = vals.loc[keep].to_numpy(dtype=float)
    sub = sub.reset_index(drop=True)
    week_index = pd.Index(all_weeks)                       # one shared index: 100k+ items stay small in memory
    col_index = pd.Index(frame_cols)
    mcol = {m: i for i, m in enumerate(frame_cols)}
    sub_m = sub["m"].to_numpy()
    sub_key, sub_market, sub_item, sub_desc = (sub[c].to_numpy() for c in ("key", "market", "item", "desc"))
    del raw, vals
    groups = sorted(sub.groupby(["loc", "unit", "grp"], sort=False).indices.items(), key=lambda kv: kv[1][0])
    for (loc, unit, g), rows in groups:                     # in the order the export lists them
        r0 = rows[0]
        key = sub_key[r0]
        if key in items:
            dup_keys.add(key)
            continue
        block = np.full((len(all_weeks), len(frame_cols)), np.nan)
        for r in rows:                                      # a repeated measure row: the last one wins (as before)
            block[:, mcol[sub_m[r]]] = V[r]
        items[key] = ByItem(key, sub_market[r0], sub_item[r0], sub_desc[r0], loc, unit, g,
                            pd.DataFrame(block, index=week_index, columns=col_index, copy=False))

    if dup_keys:
        issues.add("WARN", "by_export", f"duplicate blocks for the same market + item: keeping the first, e.g. {sorted(dup_keys)[:3]}",
                   len(dup_keys))
    if unknown_measures:
        issues.add("INFO", "by_export", f"unrecognised Time rows ignored: {unknown_measures[:6]}")
    if other_groups:
        issues.add("INFO", "by_export", f"blocks for other demand groups ignored (only '{dmd_group}' used)", other_groups)
    n_mk = len({b.market for b in items.values()})
    issues.add("INFO", "by_export", f"{len(items)} items in {n_mk} market(s), {len(week_cols)} weeks "
                                    f"({min(week_cols.values())} .. {max(week_cols.values())})")
    return items, issues


def check_decomposition(by: ByItem, current_week: date, tol: float = 0.06) -> list[str]:
    """Verify Total = Base + T4 + T5 + T6 + T7 on forecast weeks. Returns a list of problems."""
    d = by.data
    idx = d.index
    sel = [i for i, w in enumerate(idx) if w >= current_week]
    if not sel:
        return []
    pos = [d.columns.get_loc(c) for c in ["total", "base"] + COMPONENTS]
    arr = d.to_numpy(dtype=float)[np.ix_(sel, pos)]
    tot, base = arr[:, 0], arr[:, 1]
    comp = np.nansum(arr[:, 2:], axis=1)
    ok = np.isnan(tot) | np.isnan(base) | (np.abs(tot - comp) <= np.maximum(tol, 0.01 * np.abs(tot)))
    return [f"{idx[sel[i]]}: total {tot[i]:.2f} != components {comp[i]:.2f}" for i in np.flatnonzero(~ok)]
