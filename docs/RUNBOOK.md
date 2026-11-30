# Agent Demanding Planner runbook: from zero to a weekly routine

**Fastest way: the web app.** `override-agent app` (or `agent-demanding-planner app`) opens a page on your own computer. Each week:
upload the two files, click Run agent, read the results, approve or reject each item-week on screen, download the files. Parts 3 to 7
below describe the same flow and what each number means; the command-line steps in Parts 1 to 3 are the alternative if you prefer scripts.

## AI model (optional, set in config, not in the app)
The agent runs without one. To have an AI model write the explanations, review and briefing and to enable chat, put the key in ONE of:
1. environment variables (`ANTHROPIC_API_KEY`, or `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT` + `AZURE_OPENAI_DEPLOYMENT`, or `OPENAI_API_KEY` + `OPENAI_MODEL`);
2. `config/secrets.yaml` (copy `config/secrets.example.yaml`; gitignored);
3. a `.env` file in the project folder (`ANTHROPIC_API_KEY=sk-ant-...`).
Choose the provider with `OVERRIDE_AGENT_PROVIDER` (or `llm.provider` in `config/agents.yaml`). Restart the app; the sidebar shows
"Configured" and a **Test connection** button. Microsoft Copilot itself has no plain API key; Azure OpenAI is the API behind it.
Read the first few cycles' transcripts (`outputs/<week>/agent/transcripts/`): the agents were tested against scripted responses and fake servers.

## Sign-in and users
- First time: open the app and use **Create account**, or from a terminal: `agent-demanding-planner add-user rohan`.
- `agent-demanding-planner list-users` shows every user and their folder; `reset-password <name>` sets a new password and clears a lock-out.
- Each user's uploads, weeks, ledger and track record live in `app_workspace/users/<name>/`; users never see each other's data.
- To stop strangers creating accounts: `OVERRIDE_AGENT_ALLOW_SIGNUP: "false"` in `config/secrets.yaml`.
- Anything older in `app_workspace/` (before sign-in existed) is not shown to any user; delete it or move a week folder into a user's folder.
- On a network or the internet, put the app behind HTTPS (IIS / nginx with a certificate). The sign-in protects the data, not the connection.

## Using the web app each week
1. `override-agent app` (first time: `pip install -r requirements.txt && pip install -e .`, or double-click `run_app.bat` / `run_app.sh`).
2. **Page 1:** upload the **item level data** (clean layout, inventory column `onhand`) and the **Blue Yonder export**. Each shows a green "read OK" message, or a plain explanation of what is missing.
   Markets are matched on the **D + 4 digits** code: `market` = `D3230` in the item file, `Loc` = `D3230-KANSAS CITY/6I` in the export. Rows where no code can be found, and markets present in only one file, are listed on page 6.
3. Click **Run agent**. If a data problem makes the output unreliable it stops and tells you why instead of showing numbers.
4. **Page 2 (Overview):** read the briefing and the two verdicts. Use the buttons under "Look at these first".
5. **Page 3 (Review & decide):** filter by market, week, confidence, category, reason. Default layout: **one row per item with Week 1 to Week 4 side by side**; every week has its own **Type 7** cell and its own **Approve / Reject** dropdown. Typing a different number approves that number (stored as an edit); you can also type a Type 7 on a week the agent left alone. The other layout shows one row per item-week. Bulk buttons act on the rows you are currently showing. The totals at the top, the ledger, the SQL track record and the downloads update immediately; there is no Save button. Big runs are paged (500 rows per page by default).
6. **Page 5 (Error & volume mix):** three pie charts with filters (market, week, category, ABC, agent status, error direction): consistently under- vs over-forecast items, sales / forecast volume mix by category or item, and which categories or items carry the most forecast error. Switch the data source to the track-record database to use every scored week.
7. **Download** the **updated forecast export**: your uploaded file with every item and row kept; for each week you approved or edited the `Worksheet Adjustments (7)` cell holds the new value and `Total History and Forecast` is moved by the same amount (old Total - old Type 7 + new Type 7). Also available: the planner Excel and the decision log.
   Every step has a **Next** button at the bottom (and Back).
8. You can come back any time, from the sidebar "Open a previous week", and change decisions.
9. Next week, repeat. From the second week on, page 7 (Track record) scores earlier proposals against what actually sold, week by week, by market and by category, and shows the **weekly learning** applied to this week's proposals.

Notes: running the same week again keeps your earlier decisions on proposals that did not change and withdraws the ones that did. Approved values are assumed to be live in Blue Yonder once you load the file; if you approve but never load, tell next week's run by clearing those decisions first.

## SQL track record and the weekly learning loop
Every run writes to a relational store: `runs`, `proposals`, `decisions`, `forecasts`, `actuals`, indexed on `(week, market, item, category)`.
Default: `app_workspace/track_record.sqlite` (nothing to install). For a shared server set `OVERRIDE_AGENT_DB_URL`, e.g.
`postgresql+psycopg://user:pass@host:5432/planner` (`pip install "psycopg[binary]"`). Actuals arrive with each later export (rolling).
Each week, per **market + category**, the code reads the earlier cycles (12 weeks back by default): how many proposals planners approved,
how much of the engine's change they kept, and whether the agent beat the plain forecast once actuals arrived. New proposals in that
segment are scaled by that factor (never below 0.5, never above 1.0; reason code `LEARNED:x0.75`), confidence drops one step where
approval is low, and the reviewer flags segments where the agent made things worse. Settings: `learning` in `config/policy.yaml`.
The agents read it through the `get_learnings` tool.

### Setting up / checking the database
1. `pip install -r requirements.txt` inside the same environment the app runs in (`run_app.bat` / `run_app.sh` now do this every start).
2. `agent-demanding-planner db-check` prints the database in use, creates the tables and shows row counts. `OK` = ready.
3. SQLite (default) needs nothing else: the file `app_workspace/track_record.sqlite` appears on the first run.
4. PostgreSQL: create an empty database, `pip install "psycopg[binary]"`, put
   `OVERRIDE_AGENT_DB_URL: postgresql+psycopg://user:password@host:5432/planner` in `config/secrets.yaml`, run `db-check`.
5. Tables fill when you click **Run agent**; decisions are written on every click; scores appear from the second week.
   To look inside the SQLite file: DB Browser for SQLite (free), or Power BI / Excel via an ODBC SQLite driver.

## Scale (500,000+ item-weeks, 76 markets)
The export loader is vectorised, the engine runs in several processes above 5,000 items (`performance` in `config/policy.yaml`),
the track record is a GROUP BY inside the database, and the review screen is paged. For very large files export **CSV** from Blue
Yonder (much faster than Excel), or `pip install python-calamine` for a faster Excel reader. `python scripts/scale_test.py --markets 76
--items-per-market 1650` builds a synthetic portfolio of that size and times one run (measured on a 2-core, 8 GB machine:
about 3 minutes, 4.6 GB peak; give the machine at least 8 GB). Above 5,000 decided rows the final files are built when you click
**Build the final files now** instead of on every click, and the planner Excel lists the top 30,000 rows (all rows are in the web
app and in `proposals_all.csv`).

## Try it with 5 weeks of dummy files
`sample_files/five_weeks/` holds five consecutive weeks of uploads (4 markets, 120 items, stock-out and spoilage cases, holiday weeks;
later exports carry the earlier weeks' actuals and approved Type 7s). Upload week 1, decide, then week 2, and so on.
Regenerate with `override-agent demo-five-weeks`.

Read the parts below once. After setup, the weekly routine is about 20 minutes.

## Part 1. One-time setup (day 1)

1. **Install.**
   ```bash
   pip install -r requirements.txt && pip install -e .
   pytest            # all tests should pass before you touch real data
   ```
2. **Try the demo** so you know what good output looks like:
   `override-agent demo --out-dir demo_run`, then open the workbook it creates. Everything in it is synthetic.
3. **Export three raw files** after the Blue Yonder forecast run: the item-level file, the forecast accuracy/bias report, the Blue Yonder worksheet export. Save them in one folder named by date. Only TWO files go into the tool each week: the item-level file and the accuracy report are combined first (next step).
   ```bash
   override-agent prepare-item-file --item-file raw_item_level.xlsx --accuracy-report raw_accuracy.xlsx --out item_level_clean.xlsx
   ```
   This keeps only the columns the maths needs, renames them to lowercase letters (numbers spelled out, e.g. `salesthreeweeksago`), joins the accuracy report on market + item, and drops the rest. The inventory column is called `onhand`. Open the result and check that `onhand` is filled in.
4. **Tell the tool where your on-hand column is.** In `prepare-item-file`, pass `--on-hand-column "Your Raw Header"` (or add the header to `prepare.item_file_optional.onhand` in `config/columns.yaml`). If you also have open POs or in-transit quantities, add them as an `onorder` source the same way: it is only kept if present.
5. **Validate your files.**
   ```bash
   override-agent validate --item-file item_level_clean.xlsx --by-export by.xlsx
   ```
   Fix every `[ERROR]`. Read every `[WARN]`. The usual causes: a header spelled differently (add it as an alias in `columns.yaml`), a missing on-hand column, items in one file but not the other.
6. **Check the Total identity.** If validate prints `Total != Base+T4+T5+T6+T7`, your export has a component the tool does not know about. Stop and tell me which rows: Type 7 handling depends on that identity.
7. **Replace my guesses with facts** (each takes minutes, each matters):
   - `config/events.yaml`: the real week windows for `THNKS26`, `XMAS26`, `NYE27`, and school breaks per school code.
   - Confirm what `Order Cal` codes mean (the tool reads the last number as the cycle in days).
   - Ask your replenishment owner: does the system already add safety stock from forecast error? If yes, set `risk.service_boost_up: 0` in `config/policy.yaml` so the forecast is not padded twice.
   - Ask your Blue Yonder admin how Type 7 values are loaded (file template, who loads it, which demand group).

## Part 2. Calibrate (week 1)

8. **Backtest the level correction on your own data.**
   ```bash
   override-agent backtest --item-file items.xlsx --by-export by.xlsx --sweep
   ```
   Read: `touched_share` (how many items get a correction), `wape_gain_pts` (accuracy gained, in points), `bias_base` vs `bias_adj` (bias before and after).
   Pick settings from the top of the grid, but prefer a **higher K and a wider deadband** when two rows are close: it touches fewer items for almost the same gain. Put your choice in `config/policy.yaml` (`level.K_by_volume_tier`, `level.deadband_pct`, `risk.up_gain_base`, `risk.down_gain_base`).
   This tests only 2 weeks and only the level logic. It cannot judge holiday shaping or spoilage.
9. **Start the archive habit now.** Every `propose` / `agent-cycle` run copies the two input files into `data/raw/<week>/`. Never delete these. They are what makes a real backtest possible in a month.

## Part 3. The weekly routine

Run after Blue Yonder has produced the new forecast.

10. **Export the raw files, then build the clean item-level file** (`prepare-item-file`, see Part 1 step 3).
11. **Run the cycle.**
    - With the LLM agents (needs `export ANTHROPIC_API_KEY=...`):
      ```bash
      override-agent agent-cycle --item-file item_level_clean.xlsx --by-export by.xlsx
      ```
    - Without (deterministic triage, rule-based review, template briefing): add `--offline`.
    The first lines show data checks and the two verdicts: **data quality** (proceed / proceed_with_caution / stop) and **reviewer** (pass / revise / fail). If data quality says `stop`, nothing is written: fix the input and rerun.
12. **Read the briefing** (`outputs/<week>/agent/briefing.md`, also printed, also the "Agent review" sheet). It lists what to look at first.
13. **Open `planner_review_<week>.xlsx`.**
    - `Proposals`: one row per item-week, for **each of the next 4 weeks**. A reason code `INSIDE_LEAD_TIME` means that week starts sooner than the item's lead time, so supply may already be on order and the change may not move purchasing (the number is still proposed).
    - Columns you care about: Current Total, Existing T7, Proposed T7, New Total, Change %, Confidence, Reason codes, Explanation, Agent flag.
    - Rows are grouped by item, most confident first. Work from the top, or filter to the classes you own.
    - Set **Decision** (yellow): `Approve` loads the Proposed T7, `Edit` loads your number from **Edited T7**, blank or `Reject` does nothing.
    - `Risk flags`: items with spoilage or stock-out risk, planner-Type-7 conflicts, unmapped event codes, even where no override was proposed.
14. **Ask questions when a row looks odd.**
    ```bash
    override-agent explain outputs/<week> 1000054          # offline, instant
    override-agent chat outputs/<week>                     # LLM, e.g. "why +6 on 1000054?" or "what if 12/06 were +4?"
    ```
    The chat can simulate a Type 7 value but can never change or approve anything.
15. **Build the upload file** from your approved rows.
    ```bash
    override-agent build-upload outputs/<week>/planner_review_<week>.xlsx
    ```
    Load `by_upload_type7.csv` into Blue Yonder the way your admin specified. Approved rows are recorded in the ledger so next week the tool knows those Type 7s are its own and keeps them in step instead of treating them as a planner's.
16. **Keep the folder.** `outputs/<week>/` (inputs snapshot, workbook, CSVs, agent verdicts, transcripts) is your audit trail. Never delete old `outputs/<week>/` folders or the ledger: outcome tracking is built from them.
17. **Run `build-upload` even if you approved nothing.** It records your Rejects in the ledger, and the approval rate in the outcome report depends on them. (In shadow mode you can skip it: no decisions is a valid state.)

### What the weekly job tracks for you (automatic)
`propose` and `agent-cycle` finish by running `track-outcomes` (you can also run it alone). Each week's export contains the actual demand for the week that just ended, so the job scores every earlier proposal that now has an actual. Open `outputs/outcomes/outcome_brief.md` (also the `outcome_report.xlsx`). It is empty for the first cycle by design: a forecast week's actual only appears in the next export, so you need at least 2 cycles, and 4 or more before anything means much.

## Part 4. Reading the outcome report

**Counterfactual.** Type 7 is additive, so "no override" is exactly `Total - existing Type 7` at the time of the proposal. Every actor is scored against that same baseline, on the rows where it acted.

| Arm | Meaning |
|---|---|
| **Agent proposed** | System forecast + the agent's proposed Type 7. Valid even in shadow mode, because nothing was loaded |
| **Agent loaded** | System forecast + the value a planner approved or edited. What actually went into Blue Yonder |
| **Planner** | Total in force on weeks where a planner set a Type 7 themselves |

Agent and planner act on different rows (the engine leaves planner weeks alone). Compare each one's gain over the system forecast; do not subtract one from the other.

| Number | How to read it |
|---|---|
| **WAPE gain (pts)** | Points of weighted absolute % error removed. Positive is good |
| **95% interval** | Bootstrap over ITEMS. If it includes zero, the gain is not proven yet. No interval = too few items |
| **Bias** | Net over/under-forecast. A gain in accuracy can come with a worse bias: watch both |
| **Shortfall** | Cases under-forecast: a proxy for service risk |
| **Perishable excess** | Cases over-forecast on items with shelf life at or below 30 days: a proxy for spoilage |
| **Approval rate, median edit** | How much planners trust the values (needs `build-upload` each week) |

Proxies are not fill rate or write-offs. If you can export real fill rate and write-off cases by item-week, send me the layout and I will add them as direct measures.

The `Readiness` sheet applies the thresholds in `config/outcomes.yaml` to decide whether a stage is `READY`, `NOT_READY` (a criterion failed) or `NOT_ENOUGH_DATA`. **Those thresholds are my placeholders. Agree real ones with your planning and finance leads before shadow mode starts**, otherwise the readiness verdict means nothing. The `Segments` sheet shows where the agent helps or hurts (confidence, direction, event week, perishable); `Auto-apply candidates` lists only segments with enough items, an interval above zero, and no holiday rows; `Tighten` lists segments that measurably made forecasts worse, which is where to adjust `policy.yaml`.

Caution for pilot weeks: overrides you load change what you order. If an item runs short, its recorded sales are capped by supply, which can flatter or punish the loaded arm. The shadow-style `Agent proposed` arm is the cleaner comparison.

## Part 5. Rollout in stages (do not skip stage 1)

| Stage | What happens | Move on when |
|---|---|---|
| **1. Shadow (4 to 6 weeks)** | Run weekly, upload nothing. The outcome job scores the proposals against what sold, automatically. | `Readiness: shadow -> approve` is READY (interval above zero, bias, service and spoilage proxies not worse). |
| **2. Approve by exception (6 to 10 weeks)** | One category or market. Planners approve in the workbook, you upload and run `build-upload` weekly. Also compare real write-offs and stock-outs for these items against similar items you did not touch. | `Readiness: approve -> auto-apply` is READY (approval rate, small edits, accuracy gain on loaded overrides). |
| **3. Auto-apply for low-risk rows** | Only the segments listed under `Auto-apply candidates`, planners review exceptions. | 8+ cycles of clean results. Until then: no. |

Rows the tool should **never** auto-apply: planner-Type-7 weeks, holiday-driven rows (they are capped at MED confidence for a reason: one prior year of shape), anything the reviewer flagged.

## Part 6. What the agents do (and do not do)

| Agent | Does | Cannot |
|---|---|---|
| Data-quality | Reads the data-check messages, decides proceed / caution / stop | Excuse an ERROR |
| Reviewer | Investigates the rule-check findings and the biggest proposals, checks them against the outcome track record (segments that hurt), leaves notes, gives a verdict | Change a number, or excuse a hard failure |
| Explainer | Writes a 1 to 2 sentence note for the top 25 proposals | Quote a number the tools did not return |
| Briefing | Writes the cover note | Call the overrides "correct" |
| Chat | Answers planner questions, runs what-ifs, can read the outcome track record | Approve, edit, upload |

Safety built into the code, not just the prompts: read-only tools (the only write is an advisory note), per-run caps on steps, tool calls and tokens, a **grounding check** that rejects any number not found in tool output (one repair attempt, then the text is marked `[UNVERIFIED]`), and a fallback to deterministic output if the API call fails. Transcripts of every agent run are saved under `outputs/<week>/agent/transcripts/` for audit.

**If you see `[UNVERIFIED]`:** treat that sentence as unchecked and look at the workbook numbers instead.
**Cost:** `agent_review.json` records tokens per cycle. Read it after the first real run and set a budget from that.
**First real run:** read the transcripts of the first two or three cycles. The LLM path is tested against scripted responses and the real SDK's request format, but not against a live model, so check that the reviewer's findings make sense to a planner.

## Part 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `required column missing for 'x'` | Header differs from the config | Add the header as an alias in `config/columns.yaml` |
| `no on-hand column found` | On-hand header not mapped | Part 1, step 4 |
| Most items `NO_BY_EXPORT` | Item numbers differ (padding, prefix) or wrong market | Compare a key in both files; items are matched on market + 7-digit item |
| `DECOMP_MISMATCH` | Export has extra components or a different demand group | Check the Time rows in the export |
| Many `UNMAPPED_EVENT:...` | Event codes in the item file have no dates | Add them to `config/events.yaml` |
| Everything skipped as `LOW_VOLUME` | Weekly volumes below `eligibility.min_weekly_volume` | Lower it, or check the units (cases) |
| Outcome brief says "No outcomes yet" | Only one cycle exists, or older cycles lack `by_snapshot.csv` | Run the next weekly cycle; keep all `outputs/<week>/` folders |
| Approval rate empty | `build-upload` was not run (or no decisions) | Run it every week after planners decide |
| Readiness says NOT_READY on bias | Agent corrections shift overall bias even though accuracy improves | Look at the `Segments` and `Tighten` sheets; adjust gains/deadband, or revisit the threshold if the system bias was already near zero |
| Agent cycle says `STOPPED` | Data-quality verdict stop | Read `agent/briefing.md` |
| Reviewer shows `source: offline` | No API key, or the call failed | Set the key; see `llm_error` in `agent_review.json` |
