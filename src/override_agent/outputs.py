"""Outputs: tidy frames, the planner review workbook (Excel) and the Blue Yonder upload file.

Flow:  engine -> planner_review.xlsx -> planner fills Decision (+ Edited T7) -> build_upload() -> CSV
Only rows a planner marked Approve (or Edit) reach the upload file.
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .engine import ItemResult
from .review import Finding
from .util import IssueLog, to_date

FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="1F3864")
INPUT_FILL = PatternFill("solid", start_color="FFF2CC")
FLAG_FILL = PatternFill("solid", start_color="FCE4D6")


# ------------------------------------------------------------------ frames
def results_to_frames(results: list[ItemResult]) -> tuple[pd.DataFrame, pd.DataFrame]:
    items, weeks = [], []
    for r in results:
        rk = r.risk
        items.append({
            "key": r.key, "market": r.market, "item": r.item, "desc": r.desc, "pim_class": r.pim_class,
            "status": r.status, "skip_reason": r.skip_reason, "confidence": r.confidence,
            "shelf_life": r.shelf_life, "lead_time_days": r.lead_time_days, "on_hand": r.on_hand,
            "cover_days": rk.cover_days if rk else math.nan,
            "spoil_risk": rk.spoil if rk else math.nan, "service_risk": rk.service if rk else math.nan,
            "r_raw": r.level.r_raw, "z": r.level.z, "r": r.level.r, "level_acted": r.level.acted,
            "level_why": r.level.why, "up_gain": r.up_gain, "down_gain": r.down_gain,
            "flag_codes": ", ".join(r.flags), "rationale": r.rationale,
            "changed_weeks": len(r.changed_weeks),
            "net_delta": sum(w.proposed_t7 - w.existing_t7 for w in r.changed_weeks),
        })
        for w in r.weeks:
            weeks.append({
                "key": r.key, "market": r.market, "item": r.item, "desc": r.desc, "week": w.week,
                "offset": w.offset, "current_total": w.current_total, "existing_t7": w.existing_t7,
                "proposed_t7": w.proposed_t7, "new_total": w.new_total, "changed": w.changed,
                "skipped": w.skipped, "events": "+".join(w.event_codes), "reasons": ", ".join(w.reasons),
                "capped": w.capped, "confidence": r.confidence, "rationale": r.rationale,
                "loc_raw": r.loc_raw, "dmdunit_raw": r.dmdunit_raw, "dmdgroup": r.dmdgroup,
                "ly_value": w.ly_value, "seasonal_index": w.seasonal_index,
                "seasonal_forecast": w.seasonal_forecast, "seasonal_weight": w.seasonal_weight,
                "engine_t7": w.proposed_t7 if w.engine_t7 != w.engine_t7 else w.engine_t7, "learn_scale": w.learn_scale,
                "category": r.pim_class,
            })
    return pd.DataFrame(items), pd.DataFrame(weeks)


# ------------------------------------------------------------------ workbook helpers
def _hdr(ws, row: int, headers: list[str]) -> None:
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=j, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center")


STYLE_MAX_ROWS = 20_000           # bigger sheets keep Excel's default font: per-cell styling would take minutes


def _style_body(ws, first_row: int, last_row: int, ncols: int) -> None:
    if last_row - first_row > STYLE_MAX_ROWS:
        return
    plain, blue_f = Font(name=FONT, size=10), Font(name=FONT, size=10, color="0000FF")
    for r in range(first_row, last_row + 1):
        for c in range(1, ncols + 1):
            cell = ws.cell(row=r, column=c)
            blue = cell.font is not None and cell.font.color is not None and cell.font.color.rgb == "000000FF"
            cell.font = blue_f if blue else plain


def _widths(ws, widths: list[float]) -> None:
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


# ------------------------------------------------------------------ planner workbook
PROPOSAL_HEADERS = [
    "Market", "Item", "Description", "Week (Sun)", "Current Total", "Existing T7", "Proposed T7",
    "New Total", "Change %", "Confidence", "Reason codes", "Events", "Rationale",
    "Decision", "Edited T7", "Final T7", "Final New Total",
    "Loc", "DmdUnit", "DmdGroup", "Key", "Period FA", "Period Bias", "Cycle", "Last year (same week)", "Seasonal index",
]


WORKBOOK_MAX_ROWS = 30_000       # Excel review copy: the top rows by priority; the web app and proposals_all.csv have every row


def write_planner_workbook(path: str | Path, results: list[ItemResult], items_df: pd.DataFrame,
                           weeks_df: pd.DataFrame, findings: list[Finding], issues: IssueLog,
                           current_week: date, run_id: str, fa: pd.DataFrame | None = None,
                           max_rows: int | None = None) -> Path:
    max_rows = int(max_rows or WORKBOOK_MAX_ROWS)
    wb = Workbook()
    fa_idx = fa.set_index("key") if fa is not None and len(fa) else None

    # ---------------- Read me
    ws = wb.active
    ws.title = "Read me"
    lines = [
        (f"Type 7 override proposals: run {run_id}", True),
        (f"Current week starts {current_week:%Y-%m-%d} (Sunday). Cases. Type 7 is ADDITIVE: New Total = Current Total - Existing T7 + Type 7.", False),
        ("", False),
        ("How to use", True),
        ("1. Go to 'Proposals'. Each row is one item-week the engine wants to change.", False),
        ("2. Set Decision (yellow cells): Approve = load the Proposed T7; Edit = load your Edited T7; Reject / blank = do nothing.", False),
        ("3. Save the file, then run:  override-agent build-upload <this file>  to produce the Blue Yonder upload CSV.", False),
        ("4. 'Risk flags' lists spoilage / stock-out / planner-conflict items even where no override was proposed.", False),
        ("", False),
        ("Colours: yellow fill = cells you edit. Black = calculated or engine output. Orange fill = risk flag.", False),
        ("Existing planner Type 7s are never overwritten: those weeks are listed in 'Risk flags' as PLANNER_T7_CONFLICT.", False),
        ("Every number comes from deterministic code. 'Rationale' is generated from the same numbers.", False),
    ]
    for i, (t, bold) in enumerate(lines, 1):
        ws.cell(row=i, column=1, value=t).font = Font(name=FONT, bold=bold, size=12 if i == 1 else 10)
    ws.column_dimensions["A"].width = 130

    # ---------------- Proposals
    wp = wb.create_sheet("Proposals")
    _hdr(wp, 1, PROPOSAL_HEADERS)
    prop = weeks_df[weeks_df["changed"]].copy() if len(weeks_df) else weeks_df
    conf_rank = {"HIGH": 0, "MED": 1, "LOW": 2}
    if len(prop):
        # items grouped together: most confident first, then biggest total change, then by week
        prop["_c"] = prop["confidence"].map(conf_rank)
        prop["_a"] = (prop["proposed_t7"] - prop["existing_t7"]).abs().groupby(prop["key"]).transform("sum")
        prop = prop.sort_values(["_c", "_a", "key", "week"], ascending=[True, False, True, True]).drop(columns=["_c", "_a"])
    n_all = len(prop)
    if n_all > max_rows:                     # 500k item-weeks do not belong in one Excel sheet: keep the top rows here
        prop.to_csv(Path(path).with_name("proposals_all.csv"), index=False)
        prop = prop.iloc[:max_rows]
        ws.cell(row=len(lines) + 2, column=1,
                value=f"This file lists the top {max_rows:,} of {n_all:,} proposed item-weeks (most confident and largest first). "
                      f"Review all of them in the web app; every row is also in proposals_all.csv.").font = Font(name=FONT, bold=True, size=10, color="C00000")
    r0 = 2
    for i, rec in enumerate(prop.itertuples(index=False), r0):
        wp.cell(row=i, column=1, value=rec.market)
        wp.cell(row=i, column=2, value=rec.item)
        wp.cell(row=i, column=3, value=rec.desc)
        wp.cell(row=i, column=4, value=rec.week).number_format = "mm/dd/yy"
        wp.cell(row=i, column=5, value=round(rec.current_total, 2))
        wp.cell(row=i, column=6, value=round(rec.existing_t7, 2))
        wp.cell(row=i, column=7, value=round(rec.proposed_t7, 2))
        wp.cell(row=i, column=8, value=f"=E{i}-F{i}+G{i}")
        wp.cell(row=i, column=9, value=f'=IF(E{i}=0,"",(H{i}-E{i})/E{i})').number_format = "0.0%;-0.0%;-"
        wp.cell(row=i, column=10, value=rec.confidence)
        wp.cell(row=i, column=11, value=rec.reasons)
        wp.cell(row=i, column=12, value=rec.events)
        wp.cell(row=i, column=13, value=rec.rationale)
        d = wp.cell(row=i, column=14); d.fill = INPUT_FILL
        e = wp.cell(row=i, column=15); e.fill = INPUT_FILL
        e.font = Font(name=FONT, size=10, color="0000FF")
        wp.cell(row=i, column=16, value=f'=IF(N{i}="Approve",G{i},IF(N{i}="Edit",O{i},""))')
        wp.cell(row=i, column=17, value=f'=IF(P{i}="","",E{i}-F{i}+P{i})')
        wp.cell(row=i, column=18, value=rec.loc_raw)
        wp.cell(row=i, column=19, value=rec.dmdunit_raw)
        wp.cell(row=i, column=20, value=rec.dmdgroup)
        wp.cell(row=i, column=21, value=rec.key)
        if fa_idx is not None and rec.key in fa_idx.index:
            wp.cell(row=i, column=22, value=float(fa_idx.at[rec.key, "fa"])).number_format = "0.0%"
            wp.cell(row=i, column=23, value=float(fa_idx.at[rec.key, "bias"])).number_format = "0.0%;-0.0%"
        wp.cell(row=i, column=24, value=current_week).number_format = "yyyy-mm-dd"
        if rec.ly_value == rec.ly_value:
            wp.cell(row=i, column=25, value=round(rec.ly_value, 1)).number_format = "#,##0.0"
            wp.cell(row=i, column=26, value=round(rec.seasonal_index, 2)).number_format = '0.00"x"'
        for col in (5, 6, 7, 8, 15, 16, 17):
            wp.cell(row=i, column=col).number_format = "#,##0.00;-#,##0.00;-"
    last = max(r0, r0 + len(prop) - 1)
    if len(prop):
        dv = DataValidation(type="list", formula1='"Approve,Reject,Edit"', allow_blank=True)
        wp.add_data_validation(dv)
        dv.add(f"N{r0}:N{last}")
    _style_body(wp, r0, last, len(PROPOSAL_HEADERS))
    wp.freeze_panes = "E2"
    wp.auto_filter.ref = f"A1:{get_column_letter(len(PROPOSAL_HEADERS))}{last}"
    _widths(wp, [8, 10, 34, 11, 11, 11, 11, 11, 10, 11, 30, 18, 70, 11, 11, 11, 13, 14, 30, 10, 14, 10, 10, 11, 13, 11])
    for col in ("R", "S", "T", "U", "X"):
        wp.column_dimensions[col].hidden = True
    wp.row_dimensions[1].height = 32

    # ---------------- Risk flags
    wr = wb.create_sheet("Risk flags")
    rh = ["Market", "Item", "Description", "Status", "Flags", "On hand", "Shelf life (d)", "Lead time (d)",
          "Cover (days)", "Spoilage risk", "Stock-out risk", "Confidence"]
    _hdr(wr, 1, rh)
    flagged = items_df[items_df["flag_codes"].str.contains("RISK_|PLANNER_T7|DECOMP|UNMAPPED", na=False)] if len(items_df) else items_df
    flagged = flagged.sort_values(["spoil_risk", "service_risk"], ascending=False) if len(flagged) else flagged
    flagged = flagged.iloc[:max_rows]
    for i, rec in enumerate(flagged.itertuples(index=False), 2):
        vals = [rec.market, rec.item, rec.desc, rec.status, rec.flag_codes, rec.on_hand, rec.shelf_life,
                rec.lead_time_days, None if rec.cover_days != rec.cover_days or math.isinf(rec.cover_days) else rec.cover_days,
                rec.spoil_risk, rec.service_risk, rec.confidence]
        for j, v in enumerate(vals, 1):
            c = wr.cell(row=i, column=j, value=None if (isinstance(v, float) and v != v) else v)
            if j == 5:
                c.fill = FLAG_FILL
        for j in (6, 9):
            wr.cell(row=i, column=j).number_format = "#,##0.0"
        for j in (10, 11):
            wr.cell(row=i, column=j).number_format = "0.00"
    _style_body(wr, 2, max(2, len(flagged) + 1), len(rh))
    wr.freeze_panes = "D2"
    _widths(wr, [8, 10, 34, 12, 46, 9, 10, 10, 10, 10, 10, 11])

    # ---------------- Skipped
    wsk = wb.create_sheet("Skipped")
    _hdr(wsk, 1, ["Market", "Item", "Description", "Skip reason"])
    skipped = items_df[items_df["status"] == "SKIPPED"] if len(items_df) else items_df
    skipped = skipped.iloc[:max_rows]
    for i, rec in enumerate(skipped.itertuples(index=False), 2):
        for j, v in enumerate([rec.market, rec.item, rec.desc, rec.skip_reason], 1):
            wsk.cell(row=i, column=j, value=v)
    _style_body(wsk, 2, max(2, len(skipped) + 1), 4)
    _widths(wsk, [8, 10, 40, 18])

    # ---------------- Summary (formulas read the Proposals sheet)
    wsu = wb.create_sheet("Run summary")
    wsu["A1"] = "Run summary"; wsu["A1"].font = Font(name=FONT, bold=True, size=12)
    rng = lambda col: f"Proposals!${col}$2:${col}${last}"
    rows = [
        ("Proposed item-weeks", n_all if n_all > max_rows else f"=COUNTA({rng('A')})"),
        ("Net Type 7 change, proposed (cases)", f"=SUM({rng('G')})-SUM({rng('F')})"),
        ("Items proposed", len(items_df[items_df["status"] == "PROPOSED"]) if len(items_df) else 0),
        ("Items no change", len(items_df[items_df["status"] == "NO_CHANGE"]) if len(items_df) else 0),
        ("Items skipped", len(items_df[items_df["status"] == "SKIPPED"]) if len(items_df) else 0),
        ("Approved so far (rows)", f'=COUNTIF({rng("N")},"Approve")+COUNTIF({rng("N")},"Edit")'),
        ("Net change if all approved (cases)", f'=SUMIF({rng("N")},"Approve",{rng("G")})+SUMIF({rng("N")},"Edit",{rng("O")})-SUMIF({rng("N")},"Approve",{rng("F")})-SUMIF({rng("N")},"Edit",{rng("F")})'),
    ]
    for i, (k, v) in enumerate(rows, 3):
        wsu.cell(row=i, column=1, value=k).font = Font(name=FONT, size=10)
        c = wsu.cell(row=i, column=2, value=v); c.font = Font(name=FONT, size=10)
        c.number_format = "#,##0.0;-#,##0.0;-" if i in (4, 9) else "#,##0"
    r = 3 + len(rows) + 1
    wsu.cell(row=r, column=1, value="Reviewer findings").font = Font(name=FONT, bold=True, size=10)
    for f in findings:
        r += 1
        wsu.cell(row=r, column=1, value=f"[{f.level}] {f.code}").font = Font(name=FONT, size=10)
        wsu.cell(row=r, column=2, value=f.message).font = Font(name=FONT, size=10)
    r += 2
    wsu.cell(row=r, column=1, value="Data checks").font = Font(name=FONT, bold=True, size=10)
    for line in issues.as_lines():
        r += 1
        wsu.cell(row=r, column=1, value=line).font = Font(name=FONT, size=10)
    wsu.column_dimensions["A"].width = 52
    wsu.column_dimensions["B"].width = 110

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


# ------------------------------------------------------------------ upload
def read_all_decisions(path: str | Path) -> pd.DataFrame:
    """Every row a planner decided on: approve / edit / reject (blank rows are 'undecided' and omitted).

    Reads inputs only (Decision, Proposed T7, Edited T7), never formula caches.
    """
    df = pd.read_excel(path, sheet_name="Proposals", dtype=object)
    need = {"Decision", "Proposed T7", "Edited T7", "Key", "Loc", "DmdUnit", "DmdGroup", "Week (Sun)"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"Proposals sheet is missing columns: {sorted(miss)}")
    out = []
    for _, r in df.iterrows():
        dec = str(r["Decision"]).strip().lower() if pd.notna(r["Decision"]) else ""
        if dec not in ("approve", "edit", "reject"):
            continue
        proposed = float(r["Proposed T7"])
        if dec == "approve":
            val = proposed
        elif dec == "edit":
            if pd.isna(r["Edited T7"]):
                raise ValueError(f"Edit chosen without an Edited T7 value for {r['Key']} {r['Week (Sun)']}")
            val = float(r["Edited T7"])
        else:
            val = proposed
        cycle = to_date(r["Cycle"]) if "Cycle" in df.columns and pd.notna(r.get("Cycle")) else None
        out.append({"key": r["Key"], "loc": r["Loc"], "dmdunit": r["DmdUnit"], "dmdgroup": r["DmdGroup"],
                    "week": to_date(r["Week (Sun)"]), "t7_value": round(val, 2), "proposed_t7": round(proposed, 2),
                    "decision": dec, "cycle": cycle})
    return pd.DataFrame(out, columns=["key", "loc", "dmdunit", "dmdgroup", "week", "t7_value", "proposed_t7",
                                      "decision", "cycle"])


def read_decisions(path: str | Path) -> pd.DataFrame:
    """Only the rows to LOAD into Blue Yonder (approve / edit)."""
    d = read_all_decisions(path)
    return d[d["decision"].isin(["approve", "edit"])].reset_index(drop=True)


def build_upload(decisions: pd.DataFrame, path: str | Path, fmt: str = "wide",
                 measure_label: str = "Worksheet Adjustments (7)") -> Path:
    """Write the Blue Yonder load file. 'wide' mirrors the export layout (Type 7 row only)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if decisions.empty:
        pd.DataFrame(columns=["Loc", "DmdUnit", "DmdGroup", "Time"]).to_csv(out, index=False)
        return out
    if fmt == "long":
        d = decisions.rename(columns={"loc": "Loc", "dmdunit": "DmdUnit", "dmdgroup": "DmdGroup",
                                      "week": "Week", "t7_value": "Value"})
        d["Measure"] = measure_label
        d[["Loc", "DmdUnit", "DmdGroup", "Measure", "Week", "Value"]].to_csv(out, index=False)
        return out
    weeks = sorted(decisions["week"].unique())
    label = lambda w: f"{w.month}/{w.day}/{w.year % 100:02d}"
    rows = []
    for (loc, unit, grp), g in decisions.groupby(["loc", "dmdunit", "dmdgroup"], sort=False):
        row = {"Loc": loc, "DmdUnit": unit, "DmdGroup": grp, "Time": measure_label}
        for w in weeks:
            row[label(w)] = ""
        for rec in g.itertuples(index=False):
            row[label(rec.week)] = f"{rec.t7_value:.2f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def finalize_decisions(workbook: str | Path, ledger_path: str | Path | None, out_path: str | Path | None = None,
                       upload_format: str = "wide", measure_label: str = "Worksheet Adjustments (7)",
                       today: date | None = None) -> tuple[pd.DataFrame, Path]:
    """Planner workbook -> Blue Yonder upload file (approve/edit rows) + ledger rows for EVERY decision.

    Rejections are recorded too: the outcome tracker needs them to compute approval rates.
    Returns (all decisions, upload path).
    """
    from .ledger import append as ledger_append
    allrows = read_all_decisions(workbook)
    load = allrows[allrows["decision"].isin(["approve", "edit"])].reset_index(drop=True)
    out_path = Path(out_path) if out_path else Path(workbook).with_name("by_upload_type7.csv")
    build_upload(load, out_path, upload_format, measure_label)
    today = today or date.today()
    if len(allrows) and ledger_path:
        status = {"approve": "approved", "edit": "edited", "reject": "rejected"}
        ledger_append(ledger_path, [{
            "run_id": f"decision-{today:%Y%m%d}", "run_date": (r.cycle or today).isoformat(),
            "key": r.key, "week": r.week.isoformat(), "t7_value": r.t7_value,
            "status": status[r.decision]} for r in allrows.itertuples()])
    return allrows, out_path
