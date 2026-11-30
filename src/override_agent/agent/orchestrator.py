"""Weekly cycle with agents:

  compute proposals (code) -> data-quality triage -> [stop?] -> write outputs (code)
  -> reviewer audit -> explainer notes -> briefing -> annotate workbook -> save verdicts + transcripts

Code produces every number. Agents triage, audit, explain and brief. An LLM failure at any step falls back
to the deterministic version of that step, and the cycle still completes.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from ..config import load_agent_config
from ..outcomes import track_outcomes
from ..pipeline import RunOutput, run_cycle, write_run
from .agents import briefing, dq_triage, explain_top, review_run
from .annotate import annotate_workbook
from .context import RunContext
from .llm import LLMClient, make_client
from .loop import AgentRun
from .tools import ToolBox


@dataclass
class AgentCycle:
    run: RunOutput
    dq: dict
    review: dict = field(default_factory=dict)
    explanations: dict = field(default_factory=dict)
    briefing_md: str = ""
    stopped: bool = False
    agent_dir: Path | None = None
    token_usage: dict = field(default_factory=dict)


def run_agent_cycle(item_path, by_path, out_dir="outputs", config_dir=None, run_date=None,
                    on_hand_column=None, ledger_path=None, snapshot_dir="data/raw",
                    client: LLMClient | str | None = "auto", offline: bool = False,
                    kb_dir=None, progress=None, db=None) -> AgentCycle:
    _p = progress or (lambda msg: None)
    cfg = load_agent_config(config_dir)
    if client == "auto":
        client = make_client(cfg, offline)
    elif offline:
        client = None

    _p("Reading both files and proposing adjustments for the next 4 weeks")
    ro = run_cycle(item_path, by_path, out_dir, config_dir, None, run_date, on_hand_column,
                   ledger_path, snapshot_dir, write=False, db=db)
    counts = ro.items_df["status"].value_counts().to_dict() if len(ro.items_df) else {}
    runs: list[AgentRun] = []

    _p("Checking data quality")
    dq, r = dq_triage(client, ro.issues, counts, ro.blocked, cfg)
    r and runs.append(r)
    agent_dir = ro.out_dir / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)

    if dq["verdict"] == "stop" or ro.blocked or not len(ro.items_df):
        msg = "**STOPPED: do not use this week's output.**\n\n" + dq.get("planner_message", "") + \
              "\n\n" + "\n".join(f"- {x}" for x in dq.get("reasons", []))
        (agent_dir / "briefing.md").write_text(msg)
        _save(agent_dir, dq, {}, {}, runs, [])
        return AgentCycle(ro, dq, briefing_md=msg, stopped=True, agent_dir=agent_dir, token_usage=_tokens(runs))

    _p("Writing the planner Excel file")
    write_run(ro, ledger_path, snapshot_dir)
    _p("Scoring earlier weeks against what actually sold")
    try:                                       # last week's actuals arrive with this week's export
        track_outcomes(out_dir, ledger_path, config_dir=config_dir)
    except Exception as e:                     # tracking must never block the weekly cycle
        ro.issues.add("WARN", "outcomes", f"outcome tracking failed: {type(e).__name__}: {e}")
    kb = kb_dir or getattr(cfg, "knowledge_base_dir", None)
    ctx = RunContext.from_run_dir(ro.out_dir, kb)
    tb = ToolBox(ctx)

    _p("Reviewing the proposals")
    review, r = review_run(client, tb, cfg)
    r and runs.append(r)
    for f in review.get("findings", []):                           # make sure every concern reaches the workbook
        if f["key"] and f["severity"] != "info" and not any(n["key"] == f["key"] for n in ctx.notes):
            ctx.add_note(f["key"], f["severity"], f["issue"], f.get("week"), source="review")

    _p("Writing plain-English explanations")
    explanations, eruns = explain_top(client, tb, cfg)
    runs += eruns

    _p("Writing the briefing")
    brief_md, r = briefing(client, tb, cfg, dq, review)
    r and runs.append(r)

    if ro.workbook:
        annotate_workbook(ro.workbook, dq, review, explanations, ctx.notes, brief_md)
    (agent_dir / "briefing.md").write_text(brief_md)
    _save(agent_dir, dq, review, explanations, runs, ctx.notes)
    return AgentCycle(ro, dq, review, explanations, brief_md, False, agent_dir, _tokens(runs))


def _tokens(runs: list[AgentRun]) -> dict:
    return {"input": sum(x.input_tokens for x in runs), "output": sum(x.output_tokens for x in runs),
            "calls": len(runs)}


def _save(agent_dir: Path, dq: dict, review: dict, explanations: dict, runs: list[AgentRun], notes: list[dict]) -> None:
    (agent_dir / "agent_review.json").write_text(json.dumps(
        {"data_quality": dq, "review": review, "explanations": explanations, "token_usage": _tokens(runs),
         "agents": [{"agent": x.name, "stopped": x.stopped, "steps": x.steps, "tool_calls": x.tool_calls,
                     "revised": x.revised, "unverified": x.unverified, "error": x.error} for x in runs]},
        indent=2, default=str))
    tdir = agent_dir / "transcripts"
    tdir.mkdir(exist_ok=True)
    for i, x in enumerate(runs):
        (tdir / f"{i:02d}_{x.name}.json").write_text(json.dumps(x.transcript(), indent=1, default=str))
    with open(agent_dir / "agent_notes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "week", "severity", "text", "source"])
        w.writeheader()
        w.writerows(notes)
