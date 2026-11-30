# Skill: weekly Type 7 override cycle (Agent Demanding Planner)

Trigger: a planner runs `/weekly-override-cycle` after the Blue Yonder forecast run and the two inputs (clean item-level file and the Blue Yonder export) are in the inbox folder. If only raw exports exist, run `override-agent prepare-item-file` first.

## Steps (the agent follows these; code does all calculation)

1. **Data-quality check.** Run `override-agent validate`. If any ERROR, stop and tell the planner what is wrong.
   If WARN: summarise (missing on-hand, items missing from the Blue Yonder export, Total != components) and ask whether to continue.
2. **Propose.** Run `override-agent propose --db <track_record.sqlite or DB URL>` (the web app does this for you). The weekly
   learning loop scales proposals from past decisions and actuals. Never edit numbers by hand, never compute overrides yourself.
3. **Read the run report** (`outputs/<week>/run_report.json`). If `blocked_by_reviewer` is true, stop and report the FAIL findings.
4. **Review pass.** Check the WARN findings (PORTFOLIO_SHIFT, CLASS_CONCENTRATION), the top 20 largest proposals and every
   `PLANNER_T7_CONFLICT`. For each concern say what you looked at and why it is or is not a problem. Cite only values present in
   `items.csv` / `item_weeks.csv`. If a rationale does not match its numbers, flag the row; do not rewrite it.
5. **Hand over.** Give the planner the workbook path, a 5-line summary (counts, net cases, biggest classes, risk flags,
   conflicts) and the list of things you want them to look at first.
6. **After approval.** Run `override-agent build-upload <workbook> --source-export <export>`; the full export gets the new Type 7
   values and the Total moved by the same amount. Report how many rows were approved/edited and the file path.
7. **Next cycle.** Before proposing, read the SQL track record (`get_learnings`): by cycle, market and category, did the agent's
   changes beat the plain forecast, and which segments were scaled down?

## Hard rules
- Nothing is uploaded without a planner's Approve/Edit on that row.
- Existing planner Type 7s are never overwritten.
- If unsure what a column or code means, ask; do not guess.
