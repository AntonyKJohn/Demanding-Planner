"""Command line:  override-agent <command>

  demo           generate synthetic input files and run the whole cycle on them
  validate       parse the three files and report data problems (no proposals)
  propose        run the weekly cycle -> planner review workbook
  backtest       mini backtest of the level correction (+ --sweep for a parameter grid)
  build-upload   turn a reviewed planner workbook into the Blue Yonder Type 7 upload file
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import click
import pandas as pd

from .adapters import load_by_export, load_item_file, prepare_item_file, write_clean_file
from .agent.chat import ChatSession
from .agent.context import RunContext
from .agent.llm import make_client
from .agent.orchestrator import run_agent_cycle
from .agent.agents import briefing as _briefing, explain_top, review_run
from .agent.annotate import annotate_workbook
from .agent.tools import ToolBox
from .backtest import backtest_level, sweep
from .config import load_agent_config, load_columns, load_policy
from .ledger import append as ledger_append
from .outputs import finalize_decisions
from .outcomes import track_outcomes
from .pipeline import run_cycle
from .simulate import simulate
from .synthetic import make_demo_files


def _date(ctx, param, value):
    return date.fromisoformat(value) if value else None


common = [
    click.option("--item-file", "item_path", required=True, type=click.Path(exists=True),
                 help="Combined clean item-level file (from prepare-item-file)"),
    click.option("--by-export", "by_path", required=True, type=click.Path(exists=True), help="Blue Yonder export, as exported"),
    click.option("--config-dir", type=click.Path(exists=True), default=None),
    click.option("--run-date", callback=_date, default=None, help="YYYY-MM-DD (default: the 'datadate' column of the item file)"),
    click.option("--on-hand-column", default=None, help="Header of the on-hand column if it is not 'onhand'"),
]


def add_common(fn):
    for opt in reversed(common):
        fn = opt(fn)
    return fn


@click.group()
def main():
    """Agent Demanding Planner: Type 7 overrides for Blue Yonder."""


@main.command("prepare-item-file")
@click.option("--item-file", "item_path", required=True, type=click.Path(exists=True), help="RAW item-level export")
@click.option("--accuracy-report", "acc_path", type=click.Path(exists=True), default=None, help="RAW forecast accuracy/bias report")
@click.option("--out", "out_path", default="item_level_clean.xlsx", show_default=True)
@click.option("--on-hand-column", default=None, help="Exact RAW header of your on-hand quantity column")
@click.option("--config-dir", type=click.Path(exists=True), default=None)
def prepare_cmd(item_path, acc_path, out_path, on_hand_column, config_dir):
    """Combine the raw item-level export and the raw accuracy report into ONE clean file (the first of your 2 weekly inputs)."""
    df, issues, info = prepare_item_file(item_path, acc_path, load_columns(config_dir), on_hand_column)
    for line in issues.as_lines():
        click.echo(line)
    if issues.has_errors:
        raise click.ClickException("fix the errors above and run again")
    write_clean_file(df, out_path)
    click.echo(f"Kept {len(info['kept'])} columns: {', '.join(info['kept'])}")
    click.echo(f"Dropped {len(info['dropped_raw_columns'])} raw columns.\nWrote {out_path}")


@main.command()
@add_common
def validate(item_path, by_path, config_dir, run_date, on_hand_column):
    """Parse both files and report data problems (writes nothing)."""
    cols = load_columns(config_dir)
    _, cw, iss = load_item_file(item_path, cols, run_date, on_hand_column)
    _, iss2 = load_by_export(by_path, cols)
    click.echo("\n".join(iss.as_lines() + iss2.as_lines()))


@main.command()
@add_common
@click.option("--out-dir", default="outputs", show_default=True)
@click.option("--ledger", "ledger_path", default="ledger/overrides_ledger.csv", show_default=True)
@click.option("--db", "db_url", default=None, help="SQL track record: a .sqlite path or a database URL (env OVERRIDE_AGENT_DB_URL). Enables weekly learning")
def propose(item_path, by_path, config_dir, run_date, on_hand_column, out_dir, ledger_path, db_url):
    import os
    db_url = db_url or os.environ.get("OVERRIDE_AGENT_DB_URL")
    ro = run_cycle(item_path, by_path, out_dir, config_dir, None, run_date, on_hand_column, ledger_path, db=db_url)
    _print_run(ro)
    if not ro.blocked:
        res = track_outcomes(out_dir, ledger_path, config_dir=config_dir)
        click.echo("\n" + res.brief)


@main.command()
@add_common
@click.option("--sweep", "do_sweep", is_flag=True, help="Also run a small parameter grid")
def backtest(item_path, by_path, config_dir, run_date, on_hand_column, do_sweep):
    cols = load_columns(config_dir)
    items, cw, _ = load_item_file(item_path, cols, run_date, on_hand_column)
    policy = load_policy(config_dir)
    summ, _ = backtest_level(items, policy, cw)
    click.echo(pd.json_normalize(summ).T.to_string(header=False))
    if do_sweep:
        click.echo("\nTop settings by WAPE improvement (percentage points):")
        click.echo(sweep(items, cw, config_dir).head(10).round(4).to_string(index=False))


@main.command("build-upload")
@click.argument("workbook", type=click.Path(exists=True))
@click.option("--out", "out_path", default=None)
@click.option("--config-dir", type=click.Path(exists=True), default=None)
@click.option("--ledger", "ledger_path", default="ledger/overrides_ledger.csv", show_default=True)
@click.option("--source-export", type=click.Path(exists=True), default=None,
              help="The forecast export you uploaded: also writes a full copy of it with the Type 7 row and the Total updated")
def build_upload_cmd(workbook, out_path, config_dir, ledger_path, source_export):
    policy = load_policy(config_dir)
    allrows, out = finalize_decisions(workbook, ledger_path, out_path, policy.output.upload_format,
                                      policy.output.t7_measure_label)
    if source_export:
        from .app_core import full_export_name
        from .export_writer import write_full_export
        load = allrows[allrows["decision"].isin(["approve", "edit"])]
        rep = write_full_export(source_export, load.rename(columns={}), Path(workbook).with_name(full_export_name(Path(source_export))),
                                policy.output.t7_measure_label, getattr(policy.output, "total_measure_label", "Total History and Forecast"),
                                bool(getattr(policy.output, "recalc_total_in_export", True)))
        click.echo(f"Full copy of your export with Type 7 updated ({rep.updated} cells, {rep.totals_updated} totals recalculated): {rep.path}")
        for m in rep.missing:
            click.echo(f"  could not place: {m}")
    n_load = int(allrows["decision"].isin(["approve", "edit"]).sum()) if len(allrows) else 0
    n_rej = int((allrows["decision"] == "reject").sum()) if len(allrows) else 0
    click.echo(f"{n_load} rows to load, {n_rej} rejected -> {out}")


@main.command()
@click.option("--out-dir", default="demo_run", show_default=True)
@click.option("--items", "n_items", default=6, show_default=True, help="how many random items")
@click.option("--seed", default=7, show_default=True)
def demo(out_dir, n_items, seed):
    """Random items with a random forecast: raw files -> combine -> propose the next 4 weeks -> print the result."""
    paths = make_demo_files(Path(out_dir) / "inputs", n_items, seed)
    ro = run_cycle(paths["item"], paths["by"], Path(out_dir) / "outputs",
                   ledger_path=Path(out_dir) / "ledger" / "overrides_ledger.csv",
                   snapshot_dir=Path(out_dir) / "data" / "raw")
    _print_run(ro)
    _print_items(ro)


def _print_items(ro) -> None:
    """Item-by-item result: what the forecast was, what the engine proposes for each of the next weeks."""
    for r in ro.results:
        head = f"\n{r.item}  {r.desc}  [{r.status}" + (f": {r.skip_reason}" if r.skip_reason else "") + "]"
        click.echo(head)
        if r.risk is not None:
            click.echo(f"   {r.rationale}")
        for w in r.weeks:
            tag = "  (planner Type 7, untouched)" if w.skipped else ""
            click.echo(f"   {w.week:%m/%d}  forecast {w.current_total:7.2f}   existing T7 {w.existing_t7:6.2f}   "
                       f"proposed T7 {w.proposed_t7:6.2f}   new total {w.new_total:7.2f}   {', '.join(w.reasons)}{tag}")


@main.command("demo-five-weeks")
@click.option("--out-dir", default="sample_files/five_weeks", show_default=True)
@click.option("--markets", "n_markets", default=4, show_default=True, help="how many markets (max 8)")
@click.option("--items-per-market", default=30, show_default=True)
@click.option("--seed", default=21, show_default=True)
def demo_five_weeks(out_dir, n_markets, items_per_market, seed):
    """Write 5 consecutive weeks of dummy upload files (item level data + Blue Yonder export) to test the app end to end."""
    from .synthetic import make_five_week_dataset
    sets = make_five_week_dataset(out_dir, n_markets, items_per_market, seed)
    for i, x in enumerate(sets, 1):
        click.echo(f"week {i} ({x['week']}): {x['item']}  +  {x['by']}")
    click.echo(f"See {Path(out_dir) / 'README.md'}")


@main.command("add-user")
@click.argument("username")
@click.option("--workspace", default="app_workspace", show_default=True)
@click.option("--name", default="", help="Display name")
@click.password_option(help="You are asked for it twice; it is never shown or stored in plain text")
def add_user(username, workspace, name, password):
    """Create a sign-in for the web app. Each user gets a private workspace and database."""
    from .auth import UserStore
    ok, msg = UserStore(workspace).create(username, password, name)
    click.echo(msg)
    if not ok:
        raise SystemExit(1)


@main.command("reset-password")
@click.argument("username")
@click.option("--workspace", default="app_workspace", show_default=True)
@click.password_option()
def reset_password(username, workspace, password):
    """Set a new password for a user (also clears a lock-out)."""
    from .auth import UserStore
    ok, msg = UserStore(workspace).set_password(username, password)
    click.echo(msg)
    if not ok:
        raise SystemExit(1)


@main.command("list-users")
@click.option("--workspace", default="app_workspace", show_default=True)
def list_users(workspace):
    """Show the users and where each one's data is kept."""
    from .auth import UserStore
    st = UserStore(workspace)
    for u in st.users():
        click.echo(f"{u:24s} {st.workspace(u)}")


@main.command("db-check")
@click.option("--workspace", default="app_workspace", show_default=True)
@click.option("--user", default=None, help="Check this user's private database")
@click.option("--db", "db_url", default=None, help="Database URL to test (default: OVERRIDE_AGENT_DB_URL, else the workspace SQLite file)")
def db_check(workspace, user, db_url):
    """Check the SQL track record: driver installed, database reachable, tables created, row counts."""
    try:
        import sqlalchemy  # noqa: F401
    except ImportError:
        click.echo("FAIL  sqlalchemy is not installed in this Python environment.\n"
                   "      Fix:  pip install -r requirements.txt   (or: pip install sqlalchemy)")
        raise SystemExit(1)
    from .db import TrackDB, default_url
    if user:
        from .auth import UserStore
        workspace = UserStore(workspace).workspace(user)
    url = db_url or default_url(workspace)
    safe = url.split("@")[-1] if "@" in url else url
    click.echo(f"Database: {safe}")
    try:
        db = TrackDB(url)
        counts = db.counts()
    except ModuleNotFoundError as e:
        click.echo(f"FAIL  the database driver is missing: {e.name}.\n"
                   "      PostgreSQL:  pip install \"psycopg[binary]\"   and use a URL starting postgresql+psycopg://")
        raise SystemExit(1)
    except Exception as e:
        click.echo(f"FAIL  could not open the database: {type(e).__name__}: {e}")
        raise SystemExit(1)
    click.echo("OK    tables ready: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    if counts["runs"] == 0:
        click.echo("      Empty so far: it fills in when you click Run agent in the app (or use propose --db).")


@main.command("app")
@click.option("--workspace", default="app_workspace", show_default=True, help="Folder where uploads, runs and the ledger are kept")
@click.option("--port", default=8501, show_default=True)
def app_cmd(workspace, port):
    """Open the local web app in your browser (needs: pip install streamlit)."""
    import os
    import subprocess
    import sys
    script = Path(__file__).parent / "webapp" / "streamlit_app.py"
    env = {**os.environ, "OVERRIDE_AGENT_WORKSPACE": str(Path(workspace).resolve())}
    click.echo(f"Starting the app on http://localhost:{port}  (workspace: {env['OVERRIDE_AGENT_WORKSPACE']}). Press Ctrl+C to stop.")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port),
                    "--browser.gatherUsageStats", "false"], env=env, check=False)


@main.command("track-outcomes")
@click.option("--outputs-dir", default="outputs", show_default=True, type=click.Path(exists=True))
@click.option("--ledger", "ledger_path", default="ledger/overrides_ledger.csv", show_default=True)
@click.option("--out-dir", default=None, help="default: <outputs-dir>/outcomes")
@click.option("--config-dir", type=click.Path(exists=True), default=None)
def track_outcomes_cmd(outputs_dir, ledger_path, out_dir, config_dir):
    """Score past proposals against what actually sold. Run weekly, after the new exports are processed."""
    res = track_outcomes(outputs_dir, ledger_path, out_dir, config_dir)
    click.echo(res.brief)
    if res.files:
        click.echo("\nFiles: " + ", ".join(str(p) for p in res.files.values()))


@main.command("demo-history")
@click.option("--out-dir", default="demo_history", show_default=True)
@click.option("--mode", type=click.Choice(["shadow", "pilot"]), default="shadow", show_default=True)
@click.option("--items", "n_items", default=120, show_default=True)
@click.option("--seed", default=7, show_default=True)
def demo_history(out_dir, mode, n_items, seed):
    """Simulate 8 weekly cycles on synthetic data (planners approve in pilot mode), then track outcomes."""
    _, res, _ = simulate(out_dir, mode=mode, n_items=n_items, seed=seed)
    click.echo(res.brief)
    click.echo(f"\nReport: {res.files.get('workbook')}")


@main.command("agent-cycle")
@add_common
@click.option("--out-dir", default="outputs", show_default=True)
@click.option("--ledger", "ledger_path", default="ledger/overrides_ledger.csv", show_default=True)
@click.option("--offline", is_flag=True, help="Skip the LLM: deterministic triage, review and notes")
@click.option("--kb-dir", default=None, help="Folder of .md knowledge-base notes the agents can search")
@click.option("--db", "db_url", default=None, help="SQL track record: a .sqlite path or a database URL (env OVERRIDE_AGENT_DB_URL). Enables weekly learning")
def agent_cycle(item_path, by_path, config_dir, run_date, on_hand_column, out_dir, ledger_path, offline, kb_dir, db_url):
    """Full weekly cycle: proposals + data-quality triage + reviewer + explanations + briefing."""
    import os
    from .pipeline import _open_db
    db_url = db_url or os.environ.get("OVERRIDE_AGENT_DB_URL")
    cycle = run_agent_cycle(item_path, by_path, out_dir, config_dir, run_date, on_hand_column,
                            ledger_path, offline=offline, kb_dir=kb_dir, db=_open_db(db_url))
    _print_agent_cycle(cycle)


@main.command("agent-review")
@click.argument("run_dir", type=click.Path(exists=True))
@click.option("--config-dir", type=click.Path(exists=True), default=None)
@click.option("--offline", is_flag=True)
@click.option("--kb-dir", default=None)
def agent_review(run_dir, config_dir, offline, kb_dir):
    """Re-run reviewer + explanations + briefing on an existing outputs/<week> folder."""
    cfg = load_agent_config(config_dir)
    client = make_client(cfg, offline)
    ctx = RunContext.from_run_dir(run_dir, kb_dir)
    tb = ToolBox(ctx)
    dq = {"verdict": "proceed", "reasons": [], "planner_message": "Data-quality triage not re-run.", "source": "n/a"}
    review, _ = review_run(client, tb, cfg)
    expl, _ = explain_top(client, tb, cfg)
    text, _ = _briefing(client, tb, cfg, dq, review)
    wb = next(Path(run_dir).glob("planner_review_*.xlsx"), None)
    if wb:
        annotate_workbook(wb, dq, review, expl, ctx.notes, text)
    (Path(run_dir) / "agent").mkdir(exist_ok=True)
    (Path(run_dir) / "agent" / "briefing.md").write_text(text)
    click.echo(text)
    click.echo(f"\nReviewer verdict: {review['verdict']} ({review.get('source')})")


@main.command()
@click.argument("run_dir", type=click.Path(exists=True))
@click.option("--config-dir", type=click.Path(exists=True), default=None)
@click.option("--kb-dir", default=None)
def chat(run_dir, config_dir, kb_dir):
    """Ask questions about this week's proposals (needs ANTHROPIC_API_KEY). Type 'exit' to quit."""
    cfg = load_agent_config(config_dir)
    client = make_client(cfg)
    if client is None:
        raise click.ClickException(f"Set {cfg.llm.api_key_env} to use chat (or use `explain` for an offline answer).")
    session = ChatSession(client, RunContext.from_run_dir(run_dir, kb_dir), cfg)
    click.echo("Ask about this week's proposals. Examples: 'why +6 on 1000054?', 'which perishables are riskiest?'")
    while True:
        q = click.prompt("you", prompt_suffix=" > ", default="exit", show_default=False)
        if q.strip().lower() in ("exit", "quit", "q"):
            break
        click.echo(session.ask(q) + "\n")


@main.command()
@click.argument("run_dir", type=click.Path(exists=True))
@click.argument("item")
def explain(run_dir, item):
    """Offline explanation of one item's proposal (no LLM)."""
    ctx = RunContext.from_run_dir(run_dir)
    tb = ToolBox(ctx)
    d = tb.call("get_item", {"key": item})
    if "error" in d:
        raise click.ClickException(d["error"])
    click.echo(f"{d['key']}  {d['desc']}  [{d['status']}, confidence {d['confidence']}]")
    click.echo(d["engine_rationale"])
    for w in d["weeks"]:
        mark = "  <- planner Type 7, untouched" if w["skipped"] else ""
        click.echo(f"  {w['week']}: current {w['current_total']}, existing T7 {w['existing_t7']}, "
                   f"proposed {w['proposed_t7']} -> new {w['new_total']}  {w['reasons'] or ''}{mark}")
    if d["flags"]:
        click.echo(f"flags: {d['flags']}")


def _print_agent_cycle(c) -> None:
    for line in c.run.issues.as_lines():
        click.echo(line)
    click.echo(f"\nData quality: {c.dq['verdict']} ({c.dq.get('source')})")
    if c.stopped:
        click.echo("STOPPED. See " + str(c.agent_dir / "briefing.md"))
        return
    click.echo(f"Reviewer:     {c.review['verdict']} ({c.review.get('source')})")
    click.echo(f"Tokens used:  {c.token_usage}")
    click.echo("\n" + c.briefing_md + "\n")
    click.echo(f"Workbook: {c.run.workbook}\nAgent files: {c.agent_dir}")


def _print_run(ro) -> None:
    for line in ro.issues.as_lines():
        click.echo(line)
    for f in ro.findings:
        click.echo(f"[{f.level}] {f.code}: {f.message}")
    if ro.blocked:
        click.echo("BLOCKED: reviewer FAIL findings, no workbook written.")
    elif ro.workbook:
        click.echo(f"Planner workbook: {ro.workbook}")


if __name__ == "__main__":
    main()
