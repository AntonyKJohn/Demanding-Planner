"""Write the agent layer's output into the planner workbook without touching any number or formula.

Adds: a sheet 'Agent review' (verdicts, findings, briefing) and two columns at the end of 'Proposals'
('Explanation', 'Agent flag'). The Decision / Edited T7 columns and every formula are left exactly as they were.
"""
from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

FONT = "Arial"
HEAD = PatternFill("solid", start_color="1F3864")
FLAG = PatternFill("solid", start_color="FCE4D6")
SEV_LABEL = {"critical": "CRITICAL", "warn": "WARN", "info": "info"}


def annotate_workbook(path: str | Path, dq: dict, review: dict, explanations: dict[str, str],
                      notes: list[dict], briefing_md: str) -> Path:
    wb = load_workbook(path)
    wp = wb["Proposals"]
    headers = [c.value for c in wp[1]]
    col_expl, col_flag = len(headers) + 1, len(headers) + 2
    for col, title in ((col_expl, "Explanation"), (col_flag, "Agent flag")):
        c = wp.cell(row=1, column=col, value=title)
        c.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        c.fill = HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center")
    wp.column_dimensions[wp.cell(row=1, column=col_expl).column_letter].width = 70
    wp.column_dimensions[wp.cell(row=1, column=col_flag).column_letter].width = 55

    key_col = headers.index("Key") + 1
    week_col = headers.index("Week (Sun)") + 1
    by_key: dict[str, list[dict]] = {}
    for n in notes:
        by_key.setdefault(n["key"], []).append(n)
    for r in range(2, wp.max_row + 1):
        key = wp.cell(row=r, column=key_col).value
        if key is None:
            continue
        wk = wp.cell(row=r, column=week_col).value
        wk_iso = wk.date().isoformat() if hasattr(wk, "date") else str(wk)[:10]
        if key in explanations:
            wp.cell(row=r, column=col_expl, value=explanations[key]).font = Font(name=FONT, size=10)
        mine = [n for n in by_key.get(key, []) if not n["week"] or n["week"] == wk_iso]
        if mine:
            c = wp.cell(row=r, column=col_flag, value=" | ".join(f"[{SEV_LABEL[n['severity']]}] {n['text']}" for n in mine))
            c.font = Font(name=FONT, size=10)
            if any(n["severity"] in ("warn", "critical") for n in mine):
                c.fill = FLAG

    if "Agent review" in wb.sheetnames:
        del wb["Agent review"]
    ws = wb.create_sheet("Agent review", 1)
    row = 1
    def put(text, bold=False, size=10, col=1):
        nonlocal row
        c = ws.cell(row=row, column=col, value=text)
        c.font = Font(name=FONT, bold=bold, size=size)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        row += 1

    put("Agent review (advisory: no number in this workbook was changed by an agent)", True, 12)
    row += 1
    put(f"Data-quality verdict: {dq['verdict']}  [{dq.get('source', '')}]", True)
    for r_ in dq.get("reasons", []):
        put(f"- {r_}")
    put(dq.get("planner_message", ""))
    row += 1
    put(f"Reviewer verdict: {review['verdict'].upper()}  [{review.get('source', '')}]", True)
    put(review.get("summary", ""))
    row += 1
    if review.get("findings"):
        for j, h in enumerate(["Severity", "Item key", "Week", "Issue", "Evidence"], 1):
            c = ws.cell(row=row, column=j, value=h)
            c.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
            c.fill = HEAD
        row += 1
        for f in review["findings"]:
            for j, v in enumerate([f["severity"], f["key"], f.get("week") or "", f["issue"], f["evidence"]], 1):
                c = ws.cell(row=row, column=j, value=v)
                c.font = Font(name=FONT, size=10)
                c.alignment = Alignment(wrap_text=True, vertical="top")
                if f["severity"] != "info":
                    c.fill = FLAG
            row += 1
        row += 1
    put("Briefing", True, 11)
    for line in briefing_md.splitlines():
        put(line)
    for col, w in zip("ABCDE", (14, 22, 12, 70, 60)):
        ws.column_dimensions[col].width = w
    wb.save(path)
    return Path(path)
