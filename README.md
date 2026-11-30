# Agent Demanding Planner: Type 7 overrides for Blue Yonder

Proposes **Type 7 (Worksheet Adjustment) overrides** on top of your Blue Yonder forecast, per item and week,
using the last 5 weeks of sales, **last year's history for each week** (holidays and other seasonal peaks or dips), on-hand stock (spoilage and stock-out risk),
for **the next 4 weeks of forecast**.
A planner approves in Excel; only approved rows go into the Blue Yonder upload file.

**All numbers come from code, not from an LLM.** An LLM agent layer (triage, review, explain, brief, chat) sits on top and can only read.

Start with **`docs/RUNBOOK.md`** (step-by-step setup, weekly routine, rollout stages, troubleshooting).

**Built for scale:** 500,000+ item-weeks across 76 markets (measured: 125,400 items, 485k item-weeks, 250k proposals in
about 3 minutes and 4.6 GB peak memory on a 2-core, 8 GB machine; `scripts/scale_test.py`). Vectorised loaders, a multi-process engine, a paged review screen, and a
**SQL track record** (SQLite by default, PostgreSQL via `OVERRIDE_AGENT_DB_URL`) with a **weekly learning loop** that feeds past
decisions and actuals back into each week's proposals.

### New in v3: sign-in, per-user data, new layout
| Area | Change |
|---|---|
| Sign-in | Username + password (salted PBKDF2 hashes, 5 wrong tries = 15-minute lock, 8-hour idle sign-out). Create accounts on the sign-in screen or with `agent-demanding-planner add-user <name>`; turn self sign-up off with `OVERRIDE_AGENT_ALLOW_SIGNUP=false` |
| Separate data | Every user has `app_workspace/users/<name>/`: own uploads, weeks, ledger and `track_record.sqlite`. On a server, put `{user}` in `OVERRIDE_AGENT_DB_URL` for one database per user |
| Layout | No left sidebar. App name, a **green / red AI dot**, the week picker and Sign out sit top-centre; the 9 sections are a bar on the right |
| Colours | 🟢 approved/edited · 🔴 rejected · 🟠 still to review, in Overview, Review and Item detail. Review and Overview have **To review / Approved / Rejected** tabs; a decision moves the item to its tab |
| Look at these first | Up to 30 items, each with the reasons (stock risk, size of change, low confidence, flags, events, planner conflicts) |
| Why this Type 7 | A *why* column next to every agent value in Review; on Item detail hover the ⓘ for the full reason with the numbers |
| Item detail | Each week: your Type 7 box + Approve / Reject, saved at once |
| Track record | Item by item: agent vs system accuracy, weeks the agent was closer, verdict; click an item for its week-by-week chart |
| Ask the agent | One-click answers across ALL uploaded weeks (most error, hard to forecast, consistently over/under, trend changes, where the agent's Type 7 hurt or helped, spoilage, stock-out), an **accuracy & risk report** (Excel), and chat with the same tools |

### What was new in v2
| Area | Change |
|---|---|
| Name | **Agent Demanding Planner** in the app, CLI (`agent-demanding-planner`, `override-agent` still works) and package metadata |
| Inventory column | `onhand` (lowercase, no space); old files headed `on hand` are still read. The on-hand header box is gone from the sidebar |
| AI key | Read from environment / `config/secrets.yaml` / `.env`, never typed into the app. No key = rule-based agent |
| Markets | `market` (`D3230`) joined to the export's `Loc` (`D3230-KANSAS CITY/6I`) on the **D + 4 digits** code; mismatches flagged |
| Review | One row per item, **Week 1 to Week 4 side by side**, each week with its own **Type 7** cell and **Approve / Reject** dropdown (bulk buttons kept) |
| Final file | The Blue Yonder file gets the new Type 7 **and** the Total History and Forecast moved by the same amount |
| Track record | SQL tables `runs, proposals, decisions, forecasts, actuals`; week-by-week WAPE / bias for forecast, agent and what was loaded; by market and category |
| Learning | Per market + category: approval rate, share of the change planners kept, accuracy gain -> scale and confidence of new proposals |
| Pie charts | New tab: under- vs over-forecast items, volume mix, error hotspots, with filters |
| Test data | `sample_files/five_weeks/`: 5 consecutive weeks of uploads, 4 markets, rolling actuals |

```
raw item file + raw accuracy report -> prepare-item-file -> ONE clean file
clean item file + Blue Yonder export (2 inputs) -> adapters -> engine -> reviewer checks -> planner workbook -> (approve) -> upload CSV
                                                                   ^ ledger + weekly input snapshots
```

## Quick start (synthetic data, 1 minute)

```bash
pip install -r requirements.txt
pip install -e .
override-agent demo --out-dir demo_run          # 6 random items with a random forecast: raw files -> combine -> next 4 weeks
pytest                                           # 223 tests
override-agent demo-five-weeks                   # 5 weeks of dummy uploads in sample_files/five_weeks
```
Open `demo_run/outputs/<week>/planner_review_<week>.xlsx`, set **Decision** on some rows (Approve / Edit / Reject), save, then:
```bash
override-agent build-upload demo_run/outputs/<week>/planner_review_<week>.xlsx
```

## The web app (easiest way to use this)

```bash
pip install -r requirements.txt && pip install -e .
override-agent app                      # opens http://localhost:8501 ; everything stays on your computer
# or double-click run_app.bat (Windows) / run ./run_app.sh (Mac, Linux): sets everything up the first time
# try it with the two files in sample_files/ (5 invented items), or the 5 weeks in sample_files/five_weeks/
```
Weekly: **upload two files** (1. item level data = your item-level file with the forecast-accuracy columns combined into it; 2. the Blue Yonder export)
-> **Run agent** -> read the briefing, checks and proposals -> **approve / edit / reject on screen** -> download the files. Every step ends with a **Next** button.
Every click is saved, and the final files and the ledger update by themselves; you can come back later and change your mind.

| Page | What you get |
|---|---|
| 1 Upload & run | Two uploaders with an instant check of each file; progress while the agent runs |
| 2 Overview | Briefing, data-quality and reviewer verdicts, net cases, items to look at first, change by week |
| 3 Review & decide | Filters (market, week, confidence, category, reason). **Week 1..4 side by side per item**, each week with its own Type 7 and Approve / Reject; or one row per item-week. Bulk buttons, live totals, paging |
| 4 Item detail | History and forecast chart, stock and risk numbers, the agent's reasoning, a what-if box |
| 5 Error & volume mix | **Pie charts** with filters: under- vs over-forecast items, volume mix by category/item, error hotspots |
| 6 Risks & data checks | Data problems (incl. market-code mismatches), reviewer findings, spoilage/stock-out flags, skipped items |
| 7 Track record | SQL track record week by week, by market and category; planner decision patterns; the learning applied this week; the bootstrap outcome report |
| 8 Ask the agent | Chat (needs an API key, optional) |
| 9 Downloads | **Updated forecast export** (every item kept; Type 7 and Total updated), planner Excel (with your decisions), decision log |

**The final file** is a copy of the forecast export you uploaded: every item and row exactly as it was. For each week you approved or edited,
`Worksheet Adjustments (7)` holds the new value and `Total History and Forecast` = old Total - old Type 7 + new Type 7 (Type 7 is additive,
so this is the number Blue Yonder will show after loading). Set `output.recalc_total_in_export: false` to leave the Total as exported.

**AI model (optional).** Without one the agent still runs (rule-based checks, template explanations). Keys are set in code/config, not in
the app: environment variables, `config/secrets.yaml` (copy `config/secrets.example.yaml`), or a `.env` file. Provider: `OVERRIDE_AGENT_PROVIDER`
= `anthropic` (`ANTHROPIC_API_KEY`), `azure_openai` (`AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`) or
`openai_compatible`. The sidebar shows whether it is configured and offers "Test connection".
Item level data can be the clean layout or still have the original export headers: it is converted automatically.
Files and history live in the `app_workspace/` folder (`override-agent app --workspace <folder>` to choose another), including the
SQL track record `track_record.sqlite`. For a shared PostgreSQL server: `OVERRIDE_AGENT_DB_URL=postgresql+psycopg://user:pass@host/db`.

## SQL track record and weekly learning

| Table | One row per | Filled by |
|---|---|---|
| `runs` | weekly cycle | every run |
| `proposals` | cycle x item x week the agent proposed (engine value, value after learning, system forecast) | every run |
| `decisions` | planner decision on a proposal (approved / edited / rejected, final Type 7) | every click in the app |
| `forecasts` | cycle x item x forecast week (Total and Type 7 in force) | every run, all items |
| `actuals` | item x week actual sales | the history weeks of every later export (rolling) |

Indexes on `(week, market, item, category)`. Track-record figures are GROUP BY queries inside the database (WAPE and bias of the
Blue Yonder forecast, the agent's proposals and what was loaded). **Learning** (`learning` in `config/policy.yaml`): per market + category,
from earlier cycles only, `scale = approval rate x share of the engine's change planners kept`, bounded to [0.5, 1.0]; a segment where the
agent made accuracy worse is capped at 0.5 and flagged by the reviewer (`SEGMENT_HURT_BEFORE`); low approval lowers confidence one step.
Proposals carry the reason code `LEARNED:x0.75`. Agents read it through `get_learnings`. CLI: `override-agent propose --db track.sqlite`.

## Outcome tracking

```bash
override-agent track-outcomes --outputs-dir outputs --ledger ledger/overrides_ledger.csv   # also runs after propose / agent-cycle
override-agent demo-history --mode pilot            # 8 simulated weekly cycles with planners approving, then the outcome report
```
Each cycle saves a forecast snapshot; the next cycle's export contains last week's actual demand. The job scores the agent
(proposed and as loaded) and planner Type 7s against the system forecast (`Total - Type 7`) with bootstrap intervals over items,
bias, service and spoilage proxies, planner approval rates, segments that help or hurt, and rollout-stage readiness
(`config/outcomes.yaml`, thresholds are placeholders). Output: `outputs/outcomes/outcome_brief.md`, `outcome_report.xlsx`,
`outcome_summary.json`, row-level CSVs. The reviewer and briefing agents read the track record through the `get_outcomes` tool.

## Agent layer

```bash
export ANTHROPIC_API_KEY=...                       # optional: without it everything falls back to deterministic output
override-agent agent-cycle --item-file items.xlsx --by-export by.xlsx   # add --offline to skip the LLM
override-agent chat outputs/<week>                 # ask questions, run what-ifs (read-only)
override-agent explain outputs/<week> 1000054      # offline explanation of one item
override-agent agent-review outputs/<week>         # re-run reviewer + notes + briefing on an existing run
```
`agent-cycle` = compute proposals -> data-quality triage (may stop the run) -> reviewer audit -> plain-English notes for the top 25 -> briefing -> annotated workbook (`Agent review` sheet, `Explanation` and `Agent flag` columns).

| Layer | Where | Rule |
|---|---|---|
| Tools | `agent/tools.py` | Read-only; the only write is an advisory note. No tool can change, approve or upload an override |
| Loop | `agent/loop.py` | Only the agent's own tools; caps on steps, tool calls, tokens; one repair round |
| Grounding | `agent/grounding.py` | Every number in an agent's text must appear in a tool result, else `[UNVERIFIED]` |
| Rules | `agent/rules.py` | Code finds suspicious rows (raise on spoilage risk, cut on stock-out risk, event week far from last year...); the reviewer investigates |
| Fallback | `agent/offline.py` | Same output shapes without an LLM; also used if an API call fails |
| Settings | `config/agents.yaml` | Model (`claude-sonnet-5-5`, or env `OVERRIDE_AGENT_MODEL`), budgets, grounding tolerances |

## Running on your real files

**Two inputs every week:** (1) the combined clean item-level file, (2) the Blue Yonder export exactly as exported.

1. **Build the clean item-level file** from your two raw exports (item-level export + forecast accuracy report):
   ```bash
   override-agent prepare-item-file --item-file raw_item_level.xlsx --accuracy-report raw_accuracy.xlsx --out item_level_clean.xlsx
   ```
   It keeps only the columns the maths uses, renames them to lowercase letters only (numbers spelled out, e.g. `salesthreeweeksago`),
   joins the accuracy report on market + item and drops everything else. The inventory column is called **`onhand`**.
   If your raw inventory header is not "On Hand", pass `--on-hand-column "Your Header"`.
2. **Validate** (parses both files and reports problems, writes nothing):
   ```bash
   override-agent validate --item-file item_level_clean.xlsx --by-export by.xlsx
   ```
3. **Backtest the level correction** and see which settings do best on your data:
   ```bash
   override-agent backtest --item-file item_level_clean.xlsx --by-export by.xlsx --sweep
   ```
4. **Shadow mode first**: run `propose` weekly, do NOT upload, and compare against what planners actually did.
   ```bash
   override-agent propose --item-file item_level_clean.xlsx --by-export by.xlsx
   ```
5. Once you trust it: planners approve in the workbook -> `build-upload` -> load the CSV into Blue Yonder.
6. **Archive every week's two files** (done automatically into `data/raw/<week>/`). This is what makes a real backtest possible later.

### The clean item-level file (31 columns, all lowercase letters)
`market item status leadtimedays shelflife ordercalendar abcclass productclass replacementitem birthdate datadate eventone eventtwo eventthree eventfour schoolcode schoolcollegeflag onhand`
`salesfiveweeksago ... salesoneweekago` `forecastfiveweeksago ... forecastoneweekago` `periodforecast periodsales periodabsoluteerror`

Dropped on purpose: product description and vendor (the description comes from Blue Yonder's `DmdUnit`), buyer, customer-mix percentages, slow-mover/low-volume
flags, review day, the five forward forecast columns (the Blue Yonder export has the forecast), and the error/bias/FA columns (recomputed in code).
The three `period...` columns come from the accuracy report and are **not used in the override maths**: they only feed the Period FA / Period Bias
columns in the planner workbook. Empty `prepare.accuracy_keep` in `config/columns.yaml` to drop them.

## What the engine does

| Step | Logic | Config |
|---|---|---|
| Market match | `market` (D3230) = the D + 4 digits code in `Loc` (D3230-KANSAS CITY/6I); rows without a code are flagged and skipped | `util.market_code` |
| Eligibility | active status, not new, no replacement item, minimum volume | `eligibility` |
| Window | the **next 4 weeks** of forecast (offsets 1 to 4); a week starting sooner than the lead time is labelled `INSIDE_LEAD_TIME` | `window` |
| Level correction | `r_raw = sales / forecast` over the **last 5 weeks**, shrunk by credibility `Z = N/(N+K)`; needs the error in the same direction in 3 of 5 weeks and must clear a deadband | `level` |
| Risk from on-hand | cover days -> spoilage risk (vs usable shelf life) and stock-out risk (vs lead time + cycle/2) -> asymmetric gains | `risk` |
| Seasonal shape | **last year's history column** gives each week an index (that week vs last year's normal level for the same weeks as your recent sales). Expected = recent weekly sales x index, blended with the Blue Yonder forecast. Event-coded weeks always count; any other week counts when the index is far from 1 AND stands out from last year's week-to-week noise. See `holiday.py` | `holiday`, `events.yaml` |
| Guardrails | %/absolute caps, planner Type 7 never overwritten, new Total >= 0, minimum size | `guardrails` |
| Learning | scale each market + category's moves by what planners kept and whether past changes beat the forecast | `learning` |

Type 7 is additive: `new_T7 = desired_total - (Total - existing_T7)`, so re-running never double-counts.

## Assumptions to confirm (I inferred these from your sample data)

- **Type 7 is additive, in cases, by Sunday-start week.** Verified on your cheesecake rows: Total = Base + Reconciliation(4) + Type 7. The adapter checks this identity on every item (`DECOMP_MISMATCH` flag).
- **Net error = forecast - sales** (positive = over-forecast); bias = net error / sales; FA = 1 - abs error / sales. Verified on your accuracy report rows (the engine recomputes errors itself).
- **`Order Cal`**: the last integer is read as the order cycle in days (`ORD_FIXED_4_14` -> 14). Confirm with your planners.
- **Event windows and school breaks** in `config/events.yaml` are *my guesses*. Replace with real dates. Event codes without dates (e.g. last year's `THNKS25`) are ignored and flagged `UNMAPPED_EVENT`.
- **`Abc`** in your sample holds `DN`, not A/B/C. `risk.abc_service_weight` falls back to a default; map your real classes there.
- `Base Hist` is cleansed demand, so stock-outs can hide true demand.
- The default parameter values are conservative starting points, **not** validated against your business. Tune with the backtest, then shadow mode.
- If your replenishment already adds safety stock from forecast error, inflating the forecast for service can double count. Confirm before enabling the service-boost behaviour (`risk.service_boost_up`; set to 0 to disable).

## Layout

```
config/       policy.yaml (all knobs) · columns.yaml (header mapping) · events.yaml (event + school calendars)
src/override_agent/
  outcomes.py  simulate.py                                       outcome tracking; multi-week simulation
  adapters/   prepare.py · item_file.py · by_export.py          combine raw files into the clean file; parse + validate the 2 inputs
  level.py  risk.py  holiday.py  engine.py                      the override logic
  review.py                                                    deterministic reviewer (blocks on FAIL)
  outputs.py                                                   planner workbook + Blue Yonder upload CSV
  ledger.py                                                    who authored which Type 7
  db.py                                                        SQL track record (SQLAlchemy) + the weekly learning loop
  export_writer.py                                             the final Blue Yonder file (Type 7 + Total updated)
  webapp/     streamlit_app.py                                    the local web app (app_core.py holds its logic)
  agent/      context · tools · llm · loop · grounding · rules · prompts · agents · offline · annotate · orchestrator · chat
  backtest.py  synthetic.py  pipeline.py  cli.py
skills/       weekly-override-cycle.md                          the workflow the agent layer will follow
tests/        223 tests, fixtures built from your real sample rows
scripts/      scale_test.py: time one run on a 76-market, 125k-item synthetic portfolio
sample_files/ 5-item sample + five_weeks/ (5 consecutive weeks of uploads)
```

## Not built yet

- **Live-model validation**: the LLM path is tested with scripted responses and the real Anthropic SDK against a local fake server, but not against a live model. Read the first few cycles' transcripts.
- **Blue Yonder load mechanism**: the upload CSV mirrors your export layout; confirm the exact load format with your Blue Yonder admin.
- **Direct service/spoilage measures**: outcome tracking uses proxies (cases under/over-forecast). Real fill rate and write-off data per item-week would replace them.
- **Real backtest**: needs several weeks of archived snapshots.
- **ML upgrade**: learn the override policy from approved/rejected outcomes once there is enough history.
#   D e m a n d i n g - P l a n n e r  
 